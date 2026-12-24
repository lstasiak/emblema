r"""A published forecaster's answer for every hour of the fault benchmark's excerpts.

Chronos-2 answers each component temperature of an hour as a model of normal behaviour: from the
operating conditions of the hour, known as a turbine measures them, and from the turbine's own
hours before. Which of the temperature's own hours it reads decides what its residual keeps of a
fault. Handed the hours just before, it follows a fault as it grows:

- ``hour``: the temperatures and conditions of the 47 hours before, and the conditions of the
  hour, the fleet's form of normal behaviour;
- ``day``, ``week``: the 47 hours that end a day or a week before the hour, and the conditions
  of every hour from then on, the hour the last.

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
temperature is scored; a temperature where 24 of its 47 hours are known, or half a week of
its stretch.
A farm's temperatures are handed in chunks of at most 32 variates, every condition in each; a
call holds one chunk's shape and one form.

A forecaster handed a stop answers the hours after it worse than the hours long after one: the
turbine it reads is cold. Its answer of an hour whose input holds a stop is therefore not scored
(``stops_of``, ``holds_stop``); every hour is still answered here.

The forecaster is not a dependency of this package, so this runs in its own environment:

    UV_OFFLINE=1 HF_HUB_OFFLINE=1 uv run --isolated --no-project --python 3.12 \\
        --with chronos-forecasting==2.3.2 python -I scripts/care_chronos2_answers.py \\
        answer --hourly DIR --out DIR --variant hour|day|week [--event FARM NUMBER]... \\
        [--hours A B] [--trial] [--device mps] [--batch 32]
    ... ramps --hourly DIR --plan DIR --out DIR --variant reference-HOURS [--event F N]... [--trial]
    ... time --hourly DIR --event FARM NUMBER --hours A B --variant reference-HOURS
    ... count --hourly DIR

``answer`` writes ``chronos2-<variant>-<farm>-<event>.npz`` per excerpt — ``answers``
``[hours, temperatures]``, missing where not answered, each temperature's ``chunk``, its
``seconds`` and what it was answered from (``Provenance``) — and refuses a tree with changes
but under ``--trial``. ``ramps``, for the slow rises ``care_known_truth.py`` plans, writes a
reference form's clean answers of each planned excerpt over its span
(``clean-<form>-<farm>-<event>.npz``, the chunks its rises lie in): a rise that begins where the
year ends is in nothing the form is handed, so the clean answers stand through it. A rise half
grown by then is in the stretch, and its hours after the year are answered anew
(``early-<form>-<farm>-<event>-<temperature>.npz``). Both pass over a file already written only
if this very run would write the same from the same. ``time`` prints a form's seconds over the
hours named and how far answers drift with the batch they are handed in. ``count``, with no
model, prints the calls each delayed variant makes and how many hand the same input as another
of the farm.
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


@dataclass(frozen=True)
class Reference:
    """A form of input that withholds a temperature's own recent hours.

    Attributes:
        length: The hours of the stretch the temperatures are handed over.
        aligned: Whether the stretch ends at the hour of the day the missing hours begin at, so
            the hours handed run on by the clock.
    """

    length: int
    aligned: bool = True

    @property
    def name(self) -> str:
        return f"reference-{self.length}" + ("" if self.aligned else "-unaligned")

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
        match = re.fullmatch(r"reference-(\d+)(-unaligned)?", name)
        if match is None or int(match[1]) < 1:
            raise ValueError(f"{name} names no reference form")
        return cls(int(match[1]), aligned=match[2] is None)


@dataclass(frozen=True)
class Frame:
    """An excerpt's hours cut into segments, each reading the stretch before its own start.

    The hours from ``anchor`` on are one segment, the hours read after the year. The year is cut
    back from the anchor into segments of ``segment`` hours, so an hour of the year lies as far
    from its stretch as an hour after the year does from its own.

    Attributes:
        anchor: The first hour after the year.
        segment: The hours of a segment of the year.
    """

    anchor: int
    segment: int

    @classmethod
    def planned(cls, row: Mapping[str, str]) -> Frame:
        """The frame of a planned excerpt: its year ends where its longest rise begins."""
        anchor = int(row["reference_last"]) + 1
        return cls(anchor, int(row["last"]) - anchor + 1)

    def start_of(self, hour: int) -> int:
        """The first hour of the segment an hour lies in."""
        if hour >= self.anchor:
            return self.anchor
        return self.anchor - math.ceil((self.anchor - hour) / self.segment) * self.segment


def least_known(length: int) -> int:
    """The hours of a stretch of ``length`` a temperature must be known in to be answered."""
    return min(LEAST_STRETCH, math.ceil(length / 2))


def stretch_end(form: Reference, frame: Frame, hour: int) -> int:
    """The hour an hour's stretch ends before.

    A week before the hour's segment begins; aligned, the last hour before that at the hour of
    the day the hour's missing hours begin at.
    """
    end = frame.start_of(hour) - GAP
    if form.aligned:
        end -= (end - (hour - RECENT)) % DAY
    return end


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
        form: The variant or the reference form the temperatures were handed in.
        commit: The commit the scripts ran at.
        dirty: Whether a tracked file differed from it.
        span: The first and the last hour answered; None for every hour.
        rise: The rise laid in, as its ``Ramp``'s fields; None for the clean hours.
        frame: A reference form's ``Frame``, as its fields; None for a delayed variant.
        runtime: The model, the library, the device and the batch; empty where not recorded.
    """

    hourly_sha256: str
    form: str
    commit: str
    dirty: bool
    span: tuple[int, int] | None = None
    rise: tuple[float, ...] | None = None
    frame: tuple[int, int] | None = None
    runtime: str = ""

    @classmethod
    def of(cls, held: Mapping[str, NDArray[Any]]) -> Provenance:
        """The provenance a file of answers holds; a field it lacks stands as None.

        A file written before the forms had names holds its variant's delay.
        """

        def pair(name: str) -> tuple[int, int] | None:
            values = held[name] if name in held else np.empty(0)
            return (int(values[0]), int(values[1])) if values.size else None

        rise = held["rise"] if "rise" in held else np.empty(0)
        by_delay = {delay: variant for variant, delay in VARIANTS.items()}
        return cls(
            hourly_sha256=str(held["hourly_sha256"]),
            form=str(held["form"]) if "form" in held else by_delay[int(held["delay"])],
            commit=str(held["commit"]),
            dirty=bool(held["dirty"]),
            span=pair("span"),
            rise=tuple(float(value) for value in rise) if rise.size else None,
            frame=pair("frame"),
            runtime=str(held["runtime"]) if "runtime" in held else "",
        )

    def refusal(self, wanted: Provenance) -> str | None:
        """Why answers of this provenance may not stand for those wanted, or None.

        The runtime is held to only where the one wanted names it: a reading takes any.
        """
        if self.hourly_sha256 != wanted.hourly_sha256:
            return "the forecaster answered other hours than the trees read"
        if self.form != wanted.form:
            return f"the forecaster was handed the form {self.form}, not {wanted.form}"
        if self.frame != wanted.frame:
            return f"the forecaster cut the hours as {self.frame}, not {wanted.frame}"
        if self.span != wanted.span:
            return f"the forecaster answered the hours {self.span}, not {wanted.span}"
        if self.rise != wanted.rise:
            return f"the forecaster answered the rise {self.rise}, not {wanted.rise}"
        if self.commit != wanted.commit:
            return f"the forecaster ran at {self.commit[:9]}, not {wanted.commit[:9]}"
        if self.dirty != wanted.dirty:
            changed = "with tracked changes" if self.dirty else "on a clean tree, not a trial's"
            return f"the forecaster ran {changed}"
        if wanted.runtime and self.runtime != wanted.runtime:
            return f"the forecaster ran as {self.runtime}, not {wanted.runtime}"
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
        rise=np.asarray(provenance.rise or (), dtype=np.float64),
        frame=np.asarray(provenance.frame or (), dtype=np.int64),
        runtime=provenance.runtime,
        **arrays,
    )
    partial.replace(path)


def kept(path: Path, wanted: Provenance, *, any_source: bool = False) -> Mapping[str, NDArray[Any]]:
    """A file of answers, refused unless it was answered from what is wanted.

    ``any_source`` lets the commit and its changes be any: a trial reads what a trial wrote.

    Raises:
        SystemExit: If it was answered from other hours, another form, span, rise or source.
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


def clean_name(form: str, label: str) -> str:
    """The file of a form's answers over the span an excerpt's rises are read in."""
    return f"clean-{form}-{label}.npz"


def early_name(form: str, row: Mapping[str, str]) -> str:
    """The file of a form's answers after the year through a rise half grown by its end."""
    return f"early-{form}-{row['farm']}-{row['event']}-{row['temperature']}.npz"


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
    end = stretch_end(form, frame, hour)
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
        [stretch_end(form, frame, int(hour)) >= form.length for hour in hours], dtype=np.bool_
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
                known_answers[digest] = median_of(output, handed[hour][1], median, hour)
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


def early_rows(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """Of an excerpt's planned rises, each temperature's longest of the middle size."""
    longest = max(int(row["days"]) for row in rows)
    sizes = sorted({float(row["amplitude_sd"]) for row in rows})
    return [
        row
        for row in rows
        if int(row["days"]) == longest and float(row["amplitude_sd"]) == sizes[len(sizes) // 2]
    ]


def early_rise(row: Mapping[str, str]) -> Ramp:
    """A planned row's rise moved back so that it is half grown where the year ends.

    The fault a reference form cannot keep whole: the part grown before the stretch ends is
    read as the temperature's normal level.
    """
    anchor = int(row["reference_last"]) + 1
    half = (int(row["last"]) - int(row["reference_last"])) // 2
    return Ramp(
        temperature=int(row["temperature"]),
        first=anchor - half,
        last=anchor + half - 1,
        amplitude=float(row["amplitude"]),
    )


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
    runtime: str = "",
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
        wanted = Provenance(file_digest(path), variant, *source, span=span, runtime=runtime)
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
    form: Reference,
    predict: Predict,
    median: int,
    *,
    source: tuple[str, bool],
    runtime: str = "",
    batch: int = 32,
) -> None:
    """A reference form's clean answers over each planned excerpt's span, then its early rises'.

    The year ends where the excerpt's longest rise begins, and the hours after it are one
    segment. Only the chunks the rises lie in are answered.

    Raises:
        SystemExit: If a file found was answered from other hours, another plan or source.
    """
    for farm, event in dict.fromkeys((row["farm"], row["event"]) for row in rows):
        label = f"{farm}-{event}"
        path = hourly / f"hourly-{label}.npz"
        inputs = HourlyInputs.read(path)
        own = [row for row in rows if (row["farm"], row["event"]) == (farm, event)]
        span = (int(own[0]["reference_first"]), int(own[0]["last"]))
        frame = Frame.planned(own[0])
        anchor = frame.anchor
        chunks = {
            int(chunk[0]): chunk
            for chunk in (
                chunk_holding(inputs.temperatures, inputs.conditions, int(row["temperature"]))
                for row in own
            )
        }
        wanted = Provenance(
            file_digest(path), form.name, *source, span=span, frame=astuple(frame), runtime=runtime
        )
        clean_path = out / clean_name(form.name, label)
        started = time.monotonic()
        if clean_path.exists():
            kept(clean_path, wanted)
        else:
            clean = reference_answers(
                inputs,
                form,
                frame,
                predict,
                median,
                batch=batch,
                span=span,
                chunks=list(chunks.values()),
            )
            saved(clean_path, wanted, answers=clean)
        early = early_rows(own)
        for row in early:
            ramp = early_rise(row)
            after = (anchor, ramp.last)
            risen = replace(wanted, span=after, rise=astuple(ramp))
            target = out / early_name(form.name, row)
            if target.exists():
                kept(target, risen)
                continue
            chunk = chunk_holding(inputs.temperatures, inputs.conditions, ramp.temperature)
            answers = reference_answers(
                ramp.laid_into(inputs),
                form,
                frame,
                predict,
                median,
                batch=batch,
                span=after,
                chunks=[chunk],
            )
            saved(target, risen, answers=answers[anchor : ramp.last + 1][:, chunk], chunk=chunk)
        seconds = time.monotonic() - started
        print(f"{form.name}-{label}: clean and {len(early)} early rises in {seconds:.0f} s")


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
        runtime=runtime_of(arguments.model, arguments.device, arguments.batch),
        span=tuple(arguments.hours) if arguments.hours else None,
        batch=arguments.batch,
    )


def timed(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    """A reference form's seconds over the hours named, and its drift with the batch."""
    predict, median = loaded(arguments.model, arguments.device)
    (path,) = hourly_files(arguments.hourly, [arguments.event])
    hourly = HourlyInputs.read(path)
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
        runtime=runtime_of(arguments.model, arguments.device, arguments.batch),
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
        command.add_argument("--event", nargs=2, action="append", default=[])
        command.add_argument("--trial", action="store_true", help="answer with tracked changes")
    commands.choices["answer"].add_argument("--variant", choices=tuple(VARIANTS), required=True)
    for name in ("ramps", "time"):
        commands.choices[name].add_argument("--variant", type=Reference.named, required=True)
    commands.choices["answer"].add_argument("--hours", nargs=2, type=int, metavar=("FIRST", "LAST"))
    commands.choices["ramps"].add_argument("--plan", type=Path, required=True, help="ramps.csv's")
    commands.choices["time"].add_argument("--event", nargs=2, required=True)
    commands.choices["time"].add_argument("--hours", nargs=2, type=int, required=True)
    arguments = parser.parse_args(argv)
    commands_by_name = {"answer": answer, "ramps": risen, "time": timed, "count": counted}
    commands_by_name[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
