r"""A published forecaster's answer for every hour of the fault benchmark's excerpts.

Chronos-2 answers each component temperature of an hour as a model of normal behaviour: from the
operating conditions of the hour, known as a turbine measures them, and from the turbine's own
hours before. A forecaster that reads the hours just before follows a fault as it grows, so the
hours it reads of the temperatures can be held back by a delay:

- ``hour``: the temperatures and conditions of the 47 hours before, and the conditions of the
  hour, the fleet's form of normal behaviour;
- ``day``: the 47 hours that end a day before the hour, and the conditions of every hour from
  then on, the hour the last;
- ``week``: the same, a week before.

Each hour is a call of its own, its horizon ending at the hour: the model reads a horizon's known
conditions both ways in time, so a longer horizon would hand an hour the conditions after it.
The hours read are every row's means, whatever its status (``context`` in the hours
``care_normal_behaviour_scores.py`` writes, which refuses the turbines held unread), so a stop
and the cooling through it are seen. An hour is answered where its conditions are whole and a
temperature is scored, a temperature where 24 of its 47 hours are known. A farm's temperatures
are handed in chunks of at most 32 variates, every condition in each; a call holds one chunk's
shape and one delay.

A forecaster handed a stop answers the hours after it worse than the hours long after one: the
turbine it reads is cold. Its answer of an hour whose input, the context and the horizon through
the hour, holds a stop is therefore not scored (``stops_of``, ``holds_stop``); every hour is
still answered here.

The forecaster is not a dependency of this package, so this runs in its own environment:

    UV_OFFLINE=1 HF_HUB_OFFLINE=1 uv run --isolated --no-project --python 3.12 \\
        --with chronos-forecasting==2.3.2 python -I scripts/care_chronos2_answers.py \\
        answer --hourly DIR --out DIR --variant hour|day|week [--event FARM NUMBER]... \\
        [--hours A B] [--trial] [--device mps] [--batch 32]
    ... ramps --hourly DIR --plan DIR --out DIR --variant hour|day|week [--event F N]... [--trial]
    ... time --hourly DIR --event FARM NUMBER --hours A B [--device mps]
    ... count --hourly DIR

``answer`` writes ``chronos2-<variant>-<farm>-<event>.npz`` per excerpt — ``answers``
``[hours, temperatures]``, missing where not answered, each temperature's ``chunk``, its
``seconds`` and what it was answered from (``Provenance``: the hours file's digest, the delay,
the hours answered, the commit and whether the tree had changes) — and refuses a tree with
changes but under ``--trial``. ``ramps``, for the slow rises ``care_known_truth.py`` plans,
writes each planned excerpt's clean answers over its span
(``clean-<variant>-<farm>-<event>.npz``) and each rise's answers of its chunk
(``ramp-<variant>-<farm>-<event>-<temperature>-<days>-<size>.npz``), the rise kept beside them.
Both pass over a file already written only if this very run would write the same from the
same: a file of other hours, another span, plan or source stops the run. ``time`` prints
each variant's seconds over the hours named, how far answers drift with the batch they are handed
in, and the error of the two ways to hold the hours back. ``count``, with no model, prints the
calls each variant makes and how many of them hand the same input as another of the farm.
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import hashlib
import math
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run in the forecaster's own environment: only the sibling scripts are reached from the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_answers import median_index  # noqa: E402
from scripts.chronos2_ladder import CONTEXT, before  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
# Chronos-2's input: a dict of target and covariates.
Input = dict[str, Any]
Predict = Callable[[Sequence[Input], int], list[NDArray[np.float32]]]

# The forecaster's name in the files of its answers and in its detectors' names.
FORECASTER = "chronos2"
VARIANTS = {"hour": 0, "day": 24, "week": 168}
# How many of a temperature's 47 hours must be known for its answer to stand, as the fleet's.
LEAST_KNOWN = 24
# Chronos-2 was pretrained on groups of at most 32 series.
MOST_VARIATES = 32
# A stop: the rotor standing still, or not recorded, for this many hours in a row.
STOP_HOURS = 6
# The rotor stands still, or idles, below this share of the 99th percentile of its fitted hours'
# speed: under the speeds a turbine generates at, which in two farms leave a gap above it.
STILL_SHARE = 0.10
# A start has waited on a lock in the weights' loading for about five minutes; past this every
# thread's stack is printed and the process stops, so the caller can run it again.
STARTUP_SECONDS = 900
# The measured cost of a variate's token on the Mac's accelerator, for the estimates of `count`.
SECONDS_PER_TOKEN = 0.127e-3


@dataclass(frozen=True)
class HourlyInputs:
    """An excerpt's hours as the forecaster reads them.

    Attributes:
        context: ``[hours, temperatures + conditions]``, every row's means whatever its status.
        targets: ``[hours, temperatures]``, the whole hours' of normal operation, scored.
        whole: Per hour, whether every condition reads in the whole hour.
    """

    context: Floats
    targets: Floats
    whole: Bools

    @property
    def temperatures(self) -> int:
        return int(self.targets.shape[1])

    @property
    def conditions(self) -> int:
        return int(self.context.shape[1]) - self.temperatures

    @classmethod
    def read(cls, path: Path) -> HourlyInputs:
        held = np.load(path)
        conditions = len(held["conditions"])
        return cls(
            context=held["context"],
            targets=held["targets"],
            whole=np.isfinite(held["features"][:, :conditions]).all(axis=1),
        )


def reach_of(delay: int) -> int:
    """How many hours before an hour a variant's input reaches: its context and its horizon."""
    return CONTEXT + delay


def stops_of(speed: Floats, fitted: int) -> Bools:
    """Per hour, whether it lies in a stop: the rotor still, or unrecorded, six hours or more.

    The rotor's speed is one of the conditions a forecaster is handed, so a stop is known alike
    in the fitted year and after it, in every farm, with no status read.

    Raises:
        ValueError: If no fitted hour holds a speed.
    """
    known = speed[:fitted][np.isfinite(speed[:fitted])]
    if not len(known):
        raise ValueError("no fitted hour holds the rotor's speed")
    still = ~(speed > STILL_SHARE * float(np.percentile(known, 99)))
    # Each run of still hours, by the places where stillness starts and ends.
    edges = np.flatnonzero(np.diff(np.concatenate([[False], still, [False]]).astype(np.int8)))
    stop = np.zeros(len(speed), dtype=np.bool_)
    for first, end in zip(edges[::2], edges[1::2], strict=True):
        if end - first >= STOP_HOURS:
            stop[first:end] = True
    return stop


def holds_stop(stop: Bools, reach: int) -> Bools:
    """Per hour, whether a stop's hour lies in the hour or among the ``reach`` hours before it."""
    count = np.concatenate([[0], np.cumsum(stop)])
    hours = np.arange(len(stop))
    held: Bools = count[hours + 1] - count[np.maximum(hours - reach, 0)] > 0
    return held


@dataclass(frozen=True)
class Provenance:
    """What a file of answers was answered from, kept beside the answers.

    Attributes:
        hourly_sha256: The digest of the hours file answered.
        delay: How many hours the temperatures were held back.
        commit: The commit the scripts ran at.
        dirty: Whether a tracked file differed from it.
        span: The first and the last hour answered; None for every hour.
        rise: The rise laid in, as its ``Ramp``'s fields; None for the clean hours.
    """

    hourly_sha256: str
    delay: int
    commit: str
    dirty: bool
    span: tuple[int, int] | None = None
    rise: tuple[float, ...] | None = None

    @classmethod
    def of(cls, held: Mapping[str, NDArray[Any]]) -> Provenance:
        """The provenance a file of answers holds; a field it lacks stands as None."""
        span = held["span"] if "span" in held else np.empty(0)
        rise = held["rise"] if "rise" in held else np.empty(0)
        return cls(
            hourly_sha256=str(held["hourly_sha256"]),
            delay=int(held["delay"]),
            commit=str(held["commit"]),
            dirty=bool(held["dirty"]),
            span=(int(span[0]), int(span[1])) if span.size else None,
            rise=tuple(float(value) for value in rise) if rise.size else None,
        )

    def refusal(self, wanted: Provenance) -> str | None:
        """Why answers of this provenance may not stand for those wanted, or None."""
        if self.hourly_sha256 != wanted.hourly_sha256:
            return "the forecaster answered other hours than the trees read"
        if self.delay != wanted.delay:
            return f"the forecaster held its hours back {self.delay} hours, not {wanted.delay}"
        if self.span != wanted.span:
            return f"the forecaster answered the hours {self.span}, not {wanted.span}"
        if self.rise != wanted.rise:
            return f"the forecaster answered the rise {self.rise}, not {wanted.rise}"
        if self.commit != wanted.commit:
            return f"the forecaster ran at {self.commit[:9]}, not {wanted.commit[:9]}"
        if self.dirty != wanted.dirty:
            changed = "with tracked changes" if self.dirty else "on a clean tree, not a trial's"
            return f"the forecaster ran {changed}"
        return None


def saved(path: Path, provenance: Provenance, **arrays: Any) -> None:
    """Answers with their provenance, under another name first: a stopped run leaves no half."""
    partial = path.with_name(f"partial-{path.name}")
    np.savez_compressed(
        partial,
        hourly_sha256=provenance.hourly_sha256,
        delay=provenance.delay,
        commit=provenance.commit,
        dirty=provenance.dirty,
        span=np.asarray(provenance.span or (), dtype=np.int64),
        rise=np.asarray(provenance.rise or (), dtype=np.float64),
        **arrays,
    )
    partial.replace(path)


def kept(path: Path, wanted: Provenance, *, any_source: bool = False) -> Mapping[str, NDArray[Any]]:
    """A file of answers, refused unless it was answered from what is wanted.

    ``any_source`` lets the commit and its changes be any: a trial reads what a trial wrote.

    Raises:
        SystemExit: If it was answered from other hours, another delay, span, rise or source.
    """
    held: Mapping[str, NDArray[Any]] = np.load(path)
    found = Provenance.of(held)
    if any_source:
        wanted = replace(wanted, commit=found.commit, dirty=found.dirty)
    if refusal := found.refusal(wanted):
        raise SystemExit(f"{path.name}: {refusal}")
    return held


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def answers_name(variant: str, label: str) -> str:
    """The file of a variant's answers of an excerpt's every hour."""
    return f"{FORECASTER}-{variant}-{label}.npz"


def clean_name(variant: str, label: str) -> str:
    """The file of a variant's answers over the span an excerpt's rises are read in."""
    return f"clean-{variant}-{label}.npz"


def ramp_name(variant: str, row: Mapping[str, str]) -> str:
    """The file of a variant's answers through one planned rise, a row of ``ramps.csv``."""
    return (
        f"ramp-{variant}-{row['farm']}-{row['event']}-{row['temperature']}-{row['days']}-"
        f"{row['amplitude_sd']}.npz"
    )


def chunks_of(temperatures: int, conditions: int) -> list[Ints]:
    """The temperatures in chunks of even size, each with every condition in 32 variates.

    Raises:
        ValueError: If the conditions leave no room for a temperature.
    """
    room = MOST_VARIATES - conditions
    if room < 1:
        raise ValueError(f"{conditions} conditions leave no room in {MOST_VARIATES} variates")
    count = math.ceil(temperatures / room)
    return [part.astype(np.int64) for part in np.array_split(np.arange(temperatures), count)]


def strict_input(
    context: Floats, temperatures: int, hour: int, delay: int, chunk: Ints
) -> tuple[Input, Bools]:
    """What a chunk is handed for one hour, and which of its temperatures may be answered.

    The temperatures' 47 hours that end ``delay`` hours before ``hour`` are the target; the
    conditions are covariates over the same hours and known from their end through ``hour``,
    the horizon's last step. A temperature is answered where 24 of its 47 hours are known.

    Raises:
        ValueError: If the delay reaches before the excerpt's first hour.
    """
    end = hour - delay
    if end < 0:
        raise ValueError(f"hour {hour} held back {delay} hours starts before the first hour")
    target = before(context[:, chunk], end, CONTEXT)
    held = range(temperatures, context.shape[1])
    handed: Input = {
        "target": target,
        "past_covariates": {f"s{i}": before(context[:, [i]], end, CONTEXT)[0] for i in held},
        "future_covariates": {f"s{i}": context[end : hour + 1, i] for i in held},
    }
    known: Bools = np.isfinite(target).sum(axis=1) >= LEAST_KNOWN
    return handed, known


def hours_to_answer(
    hourly: HourlyInputs, delay: int, chunk: Ints, span: tuple[int, int] | None = None
) -> Ints:
    """The hours a chunk is answered in: conditions whole, a temperature scored, 24 hours known.

    Args:
        hourly: The excerpt's hours.
        delay: How many hours before an hour its temperatures' context ends.
        chunk: The chunk's temperatures.
        span: The first and the last hour to answer; every hour without.
    """
    hours = np.arange(len(hourly.targets))
    scored = np.isfinite(hourly.targets[:, chunk]).any(axis=1)
    kept = hourly.whole & scored & (hours >= delay + LEAST_KNOWN)
    if span is not None:
        kept &= (hours >= span[0]) & (hours <= span[1])
    answered: Ints = hours[kept].astype(np.int64)
    return answered


def inputs_of(
    hourly: HourlyInputs, delay: int, chunk: Ints, span: tuple[int, int] | None = None
) -> Iterator[tuple[int, Input, Bools]]:
    """Each hour a chunk is answered in, what it is handed, and its temperatures answered."""
    for hour in hours_to_answer(hourly, delay, chunk, span):
        yield (
            int(hour),
            *strict_input(hourly.context, hourly.temperatures, int(hour), delay, chunk),
        )


def answers_of(
    hourly: HourlyInputs,
    delay: int,
    predict: Predict,
    median: int,
    *,
    batch: int = 32,
    span: tuple[int, int] | None = None,
    chunks: Sequence[Ints] | None = None,
    answered: dict[str, Floats] | None = None,
) -> Floats:
    """``[hours, temperatures]``: the forecaster's median of every temperature it answers.

    An input handed before, here or in ``answered``, is not handed again: excerpts of one
    turbine overlap, and an hour they share is the same input.

    Args:
        hourly: The excerpt's hours.
        delay: How many hours before an hour its temperatures' context ends.
        predict: The model, handed a batch of inputs and the horizon.
        median: Where the median stands among the model's quantiles.
        batch: How many inputs are handed at once.
        span: The first and the last hour to answer; every hour without.
        chunks: The chunks answered; every one without.
        answered: The chunk's medians by the digest of the input they answer, added to as
            inputs are answered.

    Raises:
        ValueError: If an answer holds another number of variates than its chunk, or is not
            finite.
    """
    answers = np.full(hourly.targets.shape, np.nan)
    known_answers = {} if answered is None else answered
    every = chunks_of(hourly.temperatures, hourly.conditions)
    for chunk in every if chunks is None else chunks:
        handed = {
            hour: (given, known) for hour, given, known in inputs_of(hourly, delay, chunk, span)
        }
        digests = {hour: input_digest(given) for hour, (given, _) in handed.items()}
        unasked = {digest: hour for hour, digest in digests.items() if digest not in known_answers}
        pending = list(unasked.items())
        for first in range(0, len(pending), batch):
            part = pending[first : first + batch]
            outputs = predict([handed[hour][0] for _, hour in part], delay + 1)
            for (digest, hour), output in zip(part, outputs, strict=True):
                if output.shape[0] != len(chunk):
                    raise ValueError(
                        f"hour {hour}: {output.shape[0]} variates answered for {len(chunk)}"
                    )
                values = output[:, median, -1].astype(np.float64)
                if not np.isfinite(values).all():
                    raise ValueError(f"hour {hour}: the answer is not finite")
                known_answers[digest] = values
        for hour, (_, known) in handed.items():
            answers[hour, chunk[known]] = known_answers[digests[hour]][known]
    return answers


@dataclass(frozen=True)
class Ramp:
    """A slow rise laid into one temperature, a fault's lead-up with a known size.

    Attributes:
        temperature: Which temperature rises.
        first: The rise's first hour.
        last: Its last hour, where it reaches ``amplitude``.
        amplitude: How far it rises, in the temperature's unit.
    """

    temperature: int
    first: int
    last: int
    amplitude: float

    @classmethod
    def planned(cls, row: Mapping[str, str]) -> Ramp:
        """The rise a row of ``ramps.csv`` plans."""
        return cls(
            temperature=int(row["temperature"]),
            first=int(row["first"]),
            last=int(row["last"]),
            amplitude=float(row["amplitude"]),
        )

    def over(self, hours: int) -> Floats:
        """``[hours]``: the rise in each hour, nought outside it."""
        rise = np.zeros(hours)
        length = self.last - self.first + 1
        rise[self.first : self.last + 1] = self.amplitude * np.arange(1, length + 1) / length
        return rise

    def laid_into(self, hourly: HourlyInputs) -> HourlyInputs:
        """The excerpt with the rise added to the temperature where it is read, read and scored."""
        rise = self.over(len(hourly.targets))
        context, targets = hourly.context.copy(), hourly.targets.copy()
        context[:, self.temperature] += rise
        targets[:, self.temperature] += rise
        return HourlyInputs(context=context, targets=targets, whole=hourly.whole)


def chunk_holding(temperatures: int, conditions: int, temperature: int) -> Ints:
    """The chunk a temperature is handed in."""
    (chunk,) = [
        part for part in chunks_of(temperatures, conditions) if temperature in part.tolist()
    ]
    return chunk


def ramp_answers(
    hourly: HourlyInputs,
    clean: Floats,
    ramp: Ramp,
    delay: int,
    predict: Predict,
    median: int,
    *,
    batch: int = 32,
) -> Floats:
    """``[rise's hours, chunk]``: the answers of the risen temperature's chunk through the rise.

    An hour whose context ends before the rise begins, ``delay`` hours or fewer into it, is
    handed what the clean excerpt hands, so its clean answer stands; the rest are answered anew.

    Args:
        hourly: The excerpt's clean hours.
        clean: ``[hours, temperatures]``, the clean excerpt's answers over the rise.
        ramp: The rise.
        delay: How many hours before an hour its temperatures' context ends.
        predict: The model.
        median: Where the median stands among the model's quantiles.
        batch: How many hours are handed at once.
    """
    chunk = chunk_holding(hourly.temperatures, hourly.conditions, ramp.temperature)
    answers = clean[ramp.first : ramp.last + 1][:, chunk].copy()
    fresh_from = ramp.first + delay + 1
    if fresh_from <= ramp.last:
        fresh = answers_of(
            ramp.laid_into(hourly),
            delay,
            predict,
            median,
            batch=batch,
            span=(fresh_from, ramp.last),
            chunks=[chunk],
        )
        answers[fresh_from - ramp.first :] = fresh[fresh_from : ramp.last + 1][:, chunk]
    return answers


def answered_from(
    hourly: HourlyInputs, answers: Floats, delay: int, span: tuple[int, int] | None = None
) -> dict[str, Floats]:
    """The medians an excerpt's answers hold, by the digest of the input each answered.

    Only the hours the run answered, those of ``span`` if it had one. A temperature not answered
    for too few known hours stands missing, and an input that meets it again leaves it
    unanswered again.
    """
    answered: dict[str, Floats] = {}
    for chunk in chunks_of(hourly.temperatures, hourly.conditions):
        for hour, given, _ in inputs_of(hourly, delay, chunk, span):
            answered[input_digest(given)] = answers[hour, chunk]
    return answered


def input_digest(handed: Input) -> str:
    """One digest over everything a call hands the model, so equal inputs meet."""
    digest = hashlib.sha256()
    digest.update(str(np.shape(handed["target"])).encode())
    digest.update(np.ascontiguousarray(handed["target"], dtype="<f8").tobytes())
    for kind in ("past_covariates", "future_covariates"):
        for name, series in handed[kind].items():
            digest.update(f"{kind}:{name}".encode())
            digest.update(np.ascontiguousarray(series, dtype="<f8").tobytes())
    return digest.hexdigest()


def gap_input(
    context: Floats, temperatures: int, hour: int, delay: int, chunk: Ints
) -> tuple[Input, Bools]:
    """The same hours held back the other way: unknown at the context's end, one hour ahead.

    Only to compare with ``strict_input``: the temperatures of the ``delay`` hours before
    ``hour`` stand in the context as missing, the conditions over them as past covariates.
    """
    length = CONTEXT + delay
    target = before(context[:, chunk], hour, length)
    target[:, CONTEXT:] = np.nan
    held = range(temperatures, context.shape[1])
    handed: Input = {
        "target": target,
        "past_covariates": {f"s{i}": before(context[:, [i]], hour, length)[0] for i in held},
        "future_covariates": {f"s{i}": context[hour : hour + 1, i] for i in held},
    }
    known: Bools = np.isfinite(target).sum(axis=1) >= LEAST_KNOWN
    return handed, known


def source_state() -> tuple[str, bool]:  # pragma: no cover - asks git
    """The commit the scripts run at, and whether a tracked file differs from it."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))


def predicting(pipeline: Any, cap: int) -> Predict:  # pragma: no cover - needs the model
    """The pipeline's answers for a batch of inputs, ``horizon`` hours ahead."""

    def predict(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        outputs = pipeline.predict(list(batch), prediction_length=horizon, context_length=cap)
        return [t.cpu().numpy() for t in outputs]

    return predict


def loaded(model: str, device: str) -> tuple[Predict, int]:  # pragma: no cover - needs the model
    """The forecaster's predictions and the place of its median."""
    faulthandler.dump_traceback_later(STARTUP_SECONDS, exit=True)
    import chronos  # ty: ignore[unresolved-import]
    import torch  # type: ignore[import-not-found,unused-ignore]

    pipeline = chronos.Chronos2Pipeline.from_pretrained(
        model, device_map=device, dtype=torch.float32
    )
    faulthandler.cancel_dump_traceback_later()
    return predicting(pipeline, int(pipeline.model_context_length)), median_index(
        pipeline.quantiles
    )


def hourly_files(directory: Path, events: Sequence[Sequence[str]]) -> list[Path]:
    """The hours files named, or every one in the directory."""
    if events:
        return [directory / f"hourly-{farm}-{number}.npz" for farm, number in events]
    return sorted(directory.glob("hourly-*.npz"))


def write_answers(
    paths: Sequence[Path],
    out: Path,
    variant: str,
    predict: Predict,
    median: int,
    *,
    source: tuple[str, bool],
    span: tuple[int, int] | None = None,
    batch: int = 32,
) -> None:
    """Each excerpt's answers beside their provenance; an excerpt already written is not asked.

    Excerpts of one farm share hours, so what one answered stands for the others: a file found
    seeds them only if this very run could have written it.

    Raises:
        SystemExit: If a file found was answered from other hours, another span or source.
    """
    delay = VARIANTS[variant]
    by_farm: dict[str, dict[str, Floats]] = {}
    for path in paths:
        label = path.stem.removeprefix("hourly-")
        target = out / answers_name(variant, label)
        farm = by_farm.setdefault(label.split("-")[0], {})
        hourly = HourlyInputs.read(path)
        wanted = Provenance(file_digest(path), delay, *source, span=span)
        if target.exists():
            farm.update(answered_from(hourly, kept(target, wanted)["answers"], delay, span))
            continue
        started = time.monotonic()
        answers = answers_of(hourly, delay, predict, median, batch=batch, span=span, answered=farm)
        seconds = time.monotonic() - started
        chunk = np.zeros(hourly.temperatures, dtype=np.int64)
        for index, part in enumerate(chunks_of(hourly.temperatures, hourly.conditions)):
            chunk[part] = index
        saved(target, wanted, answers=answers, chunk=chunk, seconds=seconds)
        answered = int(np.isfinite(answers).any(axis=1).sum())
        print(f"{label}: {answered} hours in {seconds:.0f} s", flush=True)


def write_rises(
    rows: Sequence[Mapping[str, str]],
    hourly: Path,
    out: Path,
    variant: str,
    predict: Predict,
    median: int,
    *,
    source: tuple[str, bool],
    batch: int = 32,
) -> None:
    """The clean answers over each planned excerpt's span, then each planned rise's.

    Raises:
        SystemExit: If a file found was answered from other hours, another plan or source.
    """
    delay = VARIANTS[variant]
    for farm, event in dict.fromkeys((row["farm"], row["event"]) for row in rows):
        label = f"{farm}-{event}"
        path = hourly / f"hourly-{label}.npz"
        inputs = HourlyInputs.read(path)
        own = [row for row in rows if (row["farm"], row["event"]) == (farm, event)]
        span = (int(own[0]["reference_first"]), int(own[0]["last"]))
        wanted = Provenance(file_digest(path), delay, *source, span=span)
        clean_path = out / clean_name(variant, label)
        started = time.monotonic()
        if clean_path.exists():
            clean = kept(clean_path, wanted)["answers"]
        else:
            clean = answers_of(inputs, delay, predict, median, batch=batch, span=span)
            saved(clean_path, wanted, answers=clean)
        for row in own:
            ramp = Ramp.planned(row)
            risen = replace(wanted, rise=astuple(ramp))
            target = out / ramp_name(variant, row)
            if target.exists():
                kept(target, risen)
                continue
            answers = ramp_answers(inputs, clean, ramp, delay, predict, median, batch=batch)
            chunk = chunk_holding(inputs.temperatures, inputs.conditions, ramp.temperature)
            saved(target, risen, answers=answers, chunk=chunk)
        print(f"{variant}-{label}: {len(own)} rises in {time.monotonic() - started:.0f} s")


def clean_source(trial: bool) -> tuple[str, bool]:  # pragma: no cover - asks git
    """The commit and whether a tracked file differs from it, which only a trial may run with."""
    commit, dirty = source_state()
    if dirty and not trial:
        raise SystemExit("a tracked file differs from the commit: answer under --trial only")
    return commit, dirty


def answer(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    source = clean_source(arguments.trial)
    arguments.out.mkdir(parents=True, exist_ok=True)
    predict, median = loaded(arguments.model, arguments.device)
    write_answers(
        hourly_files(arguments.hourly, arguments.event),
        arguments.out,
        arguments.variant,
        predict,
        median,
        source=source,
        span=tuple(arguments.hours) if arguments.hours else None,
        batch=arguments.batch,
    )


def timed(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    """Each variant's seconds over the hours named, the drift with the batch, the two forms."""
    predict, median = loaded(arguments.model, arguments.device)
    (path,) = hourly_files(arguments.hourly, [arguments.event])
    hourly = HourlyInputs.read(path)
    span = (arguments.hours[0], arguments.hours[1])
    for variant, delay in VARIANTS.items():
        started = time.monotonic()
        answers = answers_of(hourly, delay, predict, median, batch=arguments.batch, span=span)
        hours = int(np.isfinite(answers).any(axis=1).sum())
        print(f"{variant}: {hours} hours in {time.monotonic() - started:.1f} s", flush=True)
    # The same 64 hours answered together and one by one.
    together = answers_of(hourly, 0, predict, median, batch=64, span=(span[0], span[0] + 63))
    alone = answers_of(hourly, 0, predict, median, batch=1, span=(span[0], span[0] + 63))
    print(f"batch drift: {np.nanmax(np.abs(together - alone)):.2e}", flush=True)
    for variant in ("day", "week"):
        delay = VARIANTS[variant]
        horizon = answers_of(hourly, delay, predict, median, batch=arguments.batch, span=span)
        gap = np.full(hourly.targets.shape, np.nan)
        for chunk in chunks_of(hourly.temperatures, hourly.conditions):
            for hour in hours_to_answer(hourly, delay, chunk, span):
                handed, known = gap_input(
                    hourly.context, hourly.temperatures, int(hour), delay, chunk
                )
                (output,) = predict([handed], 1)
                gap[int(hour), chunk[known]] = output[known, median, -1]
        for form, answers in (("horizon", horizon), ("gap", gap)):
            error = np.nanmean(np.abs(hourly.targets - answers))
            print(f"{variant} {form}: mean absolute error {error:.4f}", flush=True)


def counted(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """The calls each variant makes per farm, and the share that hand an input already handed."""
    farms: dict[str, list[Path]] = {}
    for path in hourly_files(arguments.hourly, []):
        farms.setdefault(path.name.split("-")[1], []).append(path)
    for variant, delay in VARIANTS.items():
        tokens = math.ceil(CONTEXT / 16) + 1 + math.ceil((delay + 1) / 16)
        for farm, paths in sorted(farms.items()):
            calls, variates, seen = 0, 0, set()
            for path in paths:
                hourly = HourlyInputs.read(path)
                for chunk in chunks_of(hourly.temperatures, hourly.conditions):
                    for _, handed, _ in inputs_of(hourly, delay, chunk):
                        calls += 1
                        variates += len(chunk) + hourly.conditions
                        seen.add(input_digest(handed))
            print(
                f"{variant} {farm}: {calls} calls, {len(seen)} distinct "
                f"({1 - len(seen) / max(calls, 1):.1%} handed before), about "
                f"{variates * tokens * SECONDS_PER_TOKEN / 3600:.1f} h",
                flush=True,
            )


def risen(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    source = clean_source(arguments.trial)
    with (arguments.plan / "ramps.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if arguments.event:
        named = {(farm, number) for farm, number in arguments.event}
        rows = [row for row in rows if (row["farm"], row["event"]) in named]
    arguments.out.mkdir(parents=True, exist_ok=True)
    predict, median = loaded(arguments.model, arguments.device)
    write_rises(
        rows,
        arguments.hourly,
        arguments.out,
        arguments.variant,
        predict,
        median,
        source=source,
        batch=arguments.batch,
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs the model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("answer", "ramps", "time", "count"):
        command = commands.add_parser(name)
        command.add_argument("--hourly", type=Path, required=True)
        if name == "count":
            continue
        command.add_argument("--model", default="amazon/chronos-2")
        command.add_argument("--device", default="mps")
        command.add_argument("--batch", type=int, default=32, help="hours handed at once")
    for name in ("answer", "ramps"):
        command = commands.choices[name]
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--variant", choices=tuple(VARIANTS), required=True)
        command.add_argument("--event", nargs=2, action="append", default=[])
        command.add_argument("--trial", action="store_true", help="answer with tracked changes")
    commands.choices["answer"].add_argument("--hours", nargs=2, type=int, metavar=("FIRST", "LAST"))
    commands.choices["ramps"].add_argument("--plan", type=Path, required=True, help="ramps.csv's")
    commands.choices["time"].add_argument("--event", nargs=2, required=True)
    commands.choices["time"].add_argument("--hours", nargs=2, type=int, required=True)
    arguments = parser.parse_args(argv)
    commands_by_name = {"answer": answer, "ramps": risen, "time": timed, "count": counted}
    commands_by_name[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
