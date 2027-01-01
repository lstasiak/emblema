r"""A published forecaster's answer for every hour of the fault benchmark's excerpts.

Chronos-2 answers each component temperature of an hour as a model of normal behaviour: from the
operating conditions of the hour, known as a turbine measures them, and from the turbine's own
hours before. Which of the temperature's own hours it reads decides what its residual keeps of a
fault: handed the hours just before, it follows a fault as it grows.

The reference form (``reference-<hours>``) hands it none of them. An excerpt's hours are cut
into segments (``Frame``); an hour reads the temperatures, where they are scored, over a stretch
that ends a week before its segment begins, then 24 hours of them missing, the conditions known
throughout and in the hour. A fault growing since the stretch is in nothing handed, so the
residual keeps it whole, as the trees' does; one grown before the stretch ends is read as normal.

Each hour is a call of its own, its horizon ending at the hour: the model reads a horizon's known
conditions both ways in time, so a longer horizon would hand an hour the conditions after it.
The conditions read are every row's means, whatever its status (``context`` in the hours
``care_normal_behaviour_scores.py`` writes, which refuses the turbines held unread), so a stop
and the cooling through it are seen. An hour is answered where its conditions are whole and a
temperature is scored; a temperature where half a week of its stretch is known.
A farm's temperatures are handed in chunks of at most 32 variates, every condition in each; a
call holds one chunk's shape and one form.

A forecaster handed a stop answers the hours after it worse than the hours long after one: the
turbine it reads is cold. Its answer of an hour whose input holds a stop is therefore not scored
(``stops_of``, ``holds_stop``); every hour is still answered here.

The forecaster is not a dependency of this package, so this runs in its own environment:

    UV_OFFLINE=1 HF_HUB_OFFLINE=1 uv run --isolated --no-project --python 3.12 \\
        --with chronos-forecasting==2.3.2 python -I scripts/care_chronos2_answers.py \\
        years --hourly DIR --plan DIR --out DIR --variant reference-HOURS \\
        [--event FARM NUMBER]... [--trial] [--device mps] [--batch 32]
    ... time --hourly DIR --event FARM NUMBER --hours A B --variant reference-HOURS

``years``, for the years ``care_known_truth_turns.py`` plans, writes a reference form's answers
over each planned year's segments (``answers-<farm>-<event>.npz``: ``answers``
``[hours, temperatures]`` of the first chunk, the ``starts`` of the segments they were answered
for and what they were answered from, ``Provenance``) and refuses a tree with changes but under
``--trial``. An hour holding a row of a fault's lead-up in another excerpt of the turbine is
handed as missing, as no model reads it. It passes over a file already written only if this
very run would write the same from the same. ``time`` prints a form's seconds over the hours
named and how far answers drift with the batch they are handed in.
"""

from __future__ import annotations

import argparse
import csv
import faulthandler
import hashlib
import math
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run in the forecaster's own environment: only the sibling scripts are reached from the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_answers import median_index  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]
# Chronos-2's input: a dict of target and covariates.
Input = dict[str, Any]
Predict = Callable[[Sequence[Input], int], list[NDArray[np.float32]]]

# Chronos-2 was pretrained on groups of at most 32 series.
MOST_VARIATES = 32
# A segment of a planned year: its hours read one stretch.
SEGMENT = 30 * 24
# The reference form: a call's stretch ends this many hours before the segment it answers, and
# the temperatures' last hours before the hour are handed as missing.
GAP = 168
RECENT = 24
DAY = 24
# The hours of its stretch a temperature must be known in for its answer to stand: half a week,
# or half a stretch shorter than a week. A turbine out of normal operation half its time still
# leaves a longer stretch enough.
LEAST_STRETCH = 84
# The hours one of the model's tokens holds.
PATCH = 16
# A stop: the rotor standing still, or not recorded, for this many hours in a row.
STOP_HOURS = 6
# The rotor stands still, or idles, below this share of the 99th percentile of its fitted hours'
# speed: under the speeds a turbine generates at, which in two farms leave a gap above it.
STILL_SHARE = 0.10
# A start has waited on a lock in the weights' loading for about five minutes; past this every
# thread's stack is printed and the process stops, so the caller can run it again.
STARTUP_SECONDS = 900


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


@dataclass(frozen=True)
class Reference:
    """A form of input that withholds a temperature's own recent hours.

    Attributes:
        length: The hours of the stretch the temperatures are handed over.
    """

    length: int

    @property
    def name(self) -> str:
        return f"reference-{self.length}"

    @property
    def tokens(self) -> int:
        """The tokens a variate takes: the hours handed, the hour answered and the model's own."""
        return math.ceil((self.length + RECENT) / PATCH) + 2

    @classmethod
    def named(cls, name: str) -> Reference:
        """The form a name stands for.

        Raises:
            ValueError: If the name is no reference form's.
        """
        match = re.fullmatch(r"reference-(\d+)", name)
        if match is None or int(match[1]) < 1:
            raise ValueError(f"{name} names no reference form")
        return cls(int(match[1]))


@dataclass(frozen=True)
class Frame:
    """An excerpt's hours cut into segments, each reading the stretch before its own start.

    The hours are cut back from ``anchor`` into segments of ``segment`` hours, and the hours
    from the anchor on are one more: an hour lies as far from its stretch in every one.

    Attributes:
        anchor: The hour the last whole segment ends before.
        segment: The hours of a segment.
    """

    anchor: int
    segment: int

    def start_of(self, hour: int) -> int:
        """The first hour of the segment an hour lies in."""
        if hour >= self.anchor:
            return self.anchor
        return self.anchor - math.ceil((self.anchor - hour) / self.segment) * self.segment


def least_known(length: int) -> int:
    """The hours of a stretch of ``length`` a temperature must be known in to be answered."""
    return min(LEAST_STRETCH, math.ceil(length / 2))


def stretch_end(frame: Frame, hour: int) -> int:
    """The hour an hour's stretch ends before.

    The last hour, a week or more before the hour's segment begins, at the hour of the day the
    hour's missing hours begin at: the hours handed run on by the clock.
    """
    end = frame.start_of(hour) - GAP
    return end - (end - (hour - RECENT)) % DAY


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
        hourly_sha256: The digest of what was answered: the hours file and what was handed
            beside it.
        form: The form the temperatures were handed in, or the model that answered.
        commit: The commit the scripts ran at.
        dirty: Whether a tracked file differed from it.
        span: The first and the last hour answered; None for every hour.
        frame: The form's ``Frame``, as its fields.
        runtime: The model, the library and the device; empty where not recorded.
    """

    hourly_sha256: str
    form: str
    commit: str
    dirty: bool
    span: tuple[int, int] | None = None
    frame: tuple[int, int] | None = None
    runtime: str = ""

    @classmethod
    def of(cls, held: Mapping[str, NDArray[Any]]) -> Provenance:
        """The provenance a file of answers holds; a field it lacks stands as None."""

        def pair(name: str) -> tuple[int, int] | None:
            values = held[name] if name in held else np.empty(0)
            return (int(values[0]), int(values[1])) if values.size else None

        return cls(
            hourly_sha256=str(held["hourly_sha256"]),
            form=str(held["form"]),
            commit=str(held["commit"]),
            dirty=bool(held["dirty"]),
            span=pair("span"),
            frame=pair("frame"),
            runtime=str(held["runtime"]) if "runtime" in held else "",
        )

    def refusal(self, wanted: Provenance) -> str | None:
        """Why answers of this provenance may not stand for those wanted, or None.

        The runtime is held to only where the one wanted names it: a reading takes any.
        """
        if self.hourly_sha256 != wanted.hourly_sha256:
            return "the model answered other hours than the trees read"
        if self.form != wanted.form:
            return f"the model was handed the form {self.form}, not {wanted.form}"
        if self.frame != wanted.frame:
            return f"the model cut the hours as {self.frame}, not {wanted.frame}"
        if self.span != wanted.span:
            return f"the model answered the hours {self.span}, not {wanted.span}"
        if self.commit != wanted.commit:
            return f"the model ran at {self.commit[:9]}, not {wanted.commit[:9]}"
        if self.dirty != wanted.dirty:
            changed = "with tracked changes" if self.dirty else "on a clean tree, not a trial's"
            return f"the model ran {changed}"
        if wanted.runtime and self.runtime != wanted.runtime:
            return f"the model ran as {self.runtime}, not {wanted.runtime}"
        return None


def saved(path: Path, provenance: Provenance, **arrays: Any) -> None:
    """Answers with their provenance, under another name first: a stopped run leaves no half."""
    partial = path.with_name(f"partial-{path.name}")
    np.savez_compressed(
        partial,
        hourly_sha256=provenance.hourly_sha256,
        form=provenance.form,
        commit=provenance.commit,
        dirty=provenance.dirty,
        span=np.asarray(provenance.span or (), dtype=np.int64),
        frame=np.asarray(provenance.frame or (), dtype=np.int64),
        runtime=provenance.runtime,
        **arrays,
    )
    partial.replace(path)


def kept(path: Path, wanted: Provenance) -> None:
    """Refuses a file of answers unless it was answered from what is wanted.

    Raises:
        SystemExit: If it was answered from other hours, another form, span or source.
    """
    if refusal := Provenance.of(np.load(path)).refusal(wanted):
        raise SystemExit(f"{path.name}: {refusal}")


def planned_rows(plan: Path, events: Sequence[Sequence[str]] = ()) -> list[dict[str, str]]:
    """The plan's excerpts, or those of them named by farm and number."""
    with (plan / "years.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    named = {f"{farm}-{number}" for farm, number in events}
    return [row for row in rows if not named or row["label"] in named]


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


def reference_input(
    hourly: HourlyInputs, form: Reference, frame: Frame, hour: int, chunk: Ints
) -> tuple[Input, Bools]:
    """What a chunk is handed for one hour in the reference form, and its temperatures answered.

    The temperatures as they are scored over the hour's stretch, then missing for the 24 hours
    before the hour; the conditions over both and known in the hour, the horizon's one step. A
    temperature is answered where half a week of its stretch is known, or half a stretch
    shorter than a week.

    Raises:
        ValueError: If the stretch starts before the excerpt's first hour.
    """
    end = stretch_end(frame, hour)
    first = end - form.length
    if first < 0:
        raise ValueError(f"hour {hour}: its stretch starts before the first hour")
    missing = np.full((len(chunk), RECENT), np.nan)
    target = np.concatenate([hourly.targets[first:end, chunk].T, missing], axis=1)
    held = range(hourly.temperatures, hourly.context.shape[1])
    handed: Input = {
        "target": target,
        "past_covariates": {
            f"s{i}": np.concatenate(
                [hourly.context[first:end, i], hourly.context[hour - RECENT : hour, i]]
            )
            for i in held
        },
        "future_covariates": {f"s{i}": hourly.context[hour : hour + 1, i] for i in held},
    }
    known: Bools = np.isfinite(target).sum(axis=1) >= least_known(form.length)
    return handed, known


def reference_hours(
    hourly: HourlyInputs,
    form: Reference,
    frame: Frame,
    chunk: Ints,
    span: tuple[int, int] | None = None,
) -> Ints:
    """The hours a chunk is answered in: conditions whole, a temperature scored, a whole stretch."""
    hours = np.arange(len(hourly.targets))
    scored = np.isfinite(hourly.targets[:, chunk]).any(axis=1)
    reached = np.asarray(
        [stretch_end(frame, int(hour)) >= form.length for hour in hours], dtype=np.bool_
    )
    kept = hourly.whole & scored & reached
    if span is not None:
        kept &= (hours >= span[0]) & (hours <= span[1])
    answered: Ints = hours[kept].astype(np.int64)
    return answered


def median_of(output: NDArray[np.float32], known: Bools, median: int, hour: int) -> Floats:
    """A call's median of each variate at the horizon's last step.

    Raises:
        ValueError: If the answer holds another number of variates than its chunk, or is not
            finite for a temperature answered.
    """
    if output.shape[0] != len(known):
        raise ValueError(f"hour {hour}: {output.shape[0]} variates answered for {len(known)}")
    values: Floats = output[:, median, -1].astype(np.float64)
    if not np.isfinite(values[known]).all():
        raise ValueError(f"hour {hour}: the answer is not finite")
    return values


def reference_answers(
    hourly: HourlyInputs,
    form: Reference,
    frame: Frame,
    predict: Predict,
    median: int,
    *,
    batch: int = 32,
    span: tuple[int, int] | None = None,
    chunks: Sequence[Ints] | None = None,
) -> Floats:
    """``[hours, temperatures]``: the forecaster's median in the reference form.

    Args:
        hourly: The excerpt's hours.
        form: The reference form.
        frame: The excerpt's segments.
        predict: The model, handed a batch of inputs and the horizon.
        median: Where the median stands among the model's quantiles.
        batch: How many inputs are handed at once.
        span: The first and the last hour to answer; every hour without.
        chunks: The chunks answered; every one without.

    Raises:
        ValueError: If an answer holds another number of variates than its chunk, or is not
            finite.
    """
    answers = np.full(hourly.targets.shape, np.nan)
    every = chunks_of(hourly.temperatures, hourly.conditions)
    for chunk in every if chunks is None else chunks:
        hours = reference_hours(hourly, form, frame, chunk, span)
        for first in range(0, len(hours), batch):
            handed = [
                (hour, *reference_input(hourly, form, frame, hour, chunk))
                for hour in (int(hour) for hour in hours[first : first + batch])
            ]
            # An hour none of whose temperatures is known in its stretch is not handed.
            part = [entry for entry in handed if entry[2].any()]
            if not part:
                continue
            outputs = predict([given for _, given, _ in part], 1)
            for (hour, _, known), output in zip(part, outputs, strict=True):
                answers[hour, chunk[known]] = median_of(output, known, median, hour)[known]
    return answers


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


def runtime_of(model: str, device: str, batch: int) -> str:  # pragma: no cover - asks the library
    """The model, the library's version, the device and the batch answers were made with."""
    from importlib.metadata import version

    return f"{model} chronos-forecasting {version('chronos-forecasting')} {device} batch {batch}"


def write_years(
    rows: Sequence[Mapping[str, str]],
    hourly: Path,
    out: Path,
    form: Reference,
    predict: Predict,
    median: int,
    *,
    source: tuple[str, bool],
    runtime: str = "",
    batch: int = 32,
) -> None:
    """A reference form's answers over the segments of each planned year.

    A segment's hours read the stretch before it, so the answers are those of the plan's
    segments and say which they are. Only the first chunk's temperatures are answered, and an
    hour holding a sibling excerpt's fault is handed as missing.

    Raises:
        SystemExit: If a file found was answered from other hours, other segments or another
            source, or the plan's segments are not cut a segment's hours apart.
    """
    siblings = np.load(hourly / "siblings.npz")
    for row in rows:
        label = row["label"]
        path = hourly / f"hourly-{label}.npz"
        starts = [int(start) for start in row["starts"].split()]
        if not starts or starts != list(range(starts[0], starts[-1] + 1, SEGMENT)):
            raise SystemExit(f"{label}: the plan's segments do not lie {SEGMENT} hours apart")
        read = HourlyInputs.read(path)
        fault = np.asarray(siblings[label], dtype=np.bool_)
        inputs = replace(read, targets=np.where(fault[:, None], np.nan, read.targets))
        frame = Frame(starts[-1] + SEGMENT, SEGMENT)
        span = (starts[0], frame.anchor - 1)
        digest = hashlib.sha256(path.read_bytes() + fault.tobytes()).hexdigest()
        wanted = Provenance(
            digest, form.name, *source, span=span, frame=astuple(frame), runtime=runtime
        )
        target = out / f"answers-{label}.npz"
        if target.exists():
            kept(target, wanted)
            continue
        started = time.monotonic()
        (chunk, *_) = chunks_of(inputs.temperatures, inputs.conditions)
        answers = reference_answers(
            inputs, form, frame, predict, median, batch=batch, span=span, chunks=[chunk]
        )
        saved(target, wanted, answers=answers, starts=np.asarray(starts, dtype=np.int64))
        print(f"{form.name}-{label}: {len(starts)} segments in {time.monotonic() - started:.0f} s")


def clean_source(trial: bool) -> tuple[str, bool]:  # pragma: no cover - asks git
    """The commit and whether a tracked file differs from it, which only a trial may run with."""
    commit, dirty = source_state()
    if dirty and not trial:
        raise SystemExit("a tracked file differs from the commit: answer under --trial only")
    return commit, dirty


def timed(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    """A reference form's seconds over the hours named, and its drift with the batch."""
    predict, median = loaded(arguments.model, arguments.device)
    farm, number = arguments.event
    hourly = HourlyInputs.read(arguments.hourly / f"hourly-{farm}-{number}.npz")
    form: Reference = arguments.variant
    span = (arguments.hours[0], arguments.hours[1])
    frame = Frame(span[0], span[1] - span[0] + 1)
    (chunk, *_) = chunks_of(hourly.temperatures, hourly.conditions)
    started = time.monotonic()
    answers = reference_answers(
        hourly, form, frame, predict, median, batch=arguments.batch, span=span, chunks=[chunk]
    )
    seconds = time.monotonic() - started
    hours = int(np.isfinite(answers).any(axis=1).sum())
    tokens = hours * (len(chunk) + hourly.conditions) * form.tokens
    print(
        f"{form.name}: {hours} hours in {seconds:.1f} s, "
        f"{1e3 * seconds / max(tokens, 1):.3f} ms a variate's token",
        flush=True,
    )
    error = np.nanmean(np.abs(hourly.targets - answers))
    print(f"{form.name}: mean absolute error {error:.4f}", flush=True)
    # The same hours answered together and one by one.
    few = (span[0], min(span[0] + 63, span[1]))
    alone = reference_answers(
        hourly, form, frame, predict, median, batch=1, span=few, chunks=[chunk]
    )
    drift = np.nanmax(np.abs(answers[few[0] : few[1] + 1] - alone[few[0] : few[1] + 1]))
    print(f"batch drift: {drift:.2e}", flush=True)


def planned_years(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    source = clean_source(arguments.trial)
    rows = planned_rows(arguments.plan, arguments.event)
    arguments.out.mkdir(parents=True, exist_ok=True)
    predict, median = loaded(arguments.model, arguments.device)
    write_years(
        rows,
        arguments.hourly,
        arguments.out,
        arguments.variant,
        predict,
        median,
        source=source,
        runtime=runtime_of(arguments.model, arguments.device, arguments.batch),
        batch=arguments.batch,
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs the model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("years", "time"):
        command = commands.add_parser(name)
        command.add_argument("--hourly", type=Path, required=True)
        command.add_argument("--model", default="amazon/chronos-2")
        command.add_argument("--device", default="mps")
        command.add_argument("--batch", type=int, default=32, help="hours handed at once")
        command.add_argument("--variant", type=Reference.named, required=True)
    years = commands.choices["years"]
    years.add_argument("--out", type=Path, required=True)
    years.add_argument("--event", nargs=2, action="append", default=[])
    years.add_argument("--trial", action="store_true", help="answer with tracked changes")
    years.add_argument("--plan", type=Path, required=True, help="years.csv's")
    commands.choices["time"].add_argument("--event", nargs=2, required=True)
    commands.choices["time"].add_argument("--hours", nargs=2, type=int, required=True)
    arguments = parser.parse_args(argv)
    {"years": planned_years, "time": timed}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
