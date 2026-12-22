r"""A known truth for a model of normal behaviour: slow rises laid into a year that holds no fault.

A fault's lead-up lifts a component's temperature above what the conditions explain, over days
to weeks. Here a linear rise of 7, 15 or 30 days is added to one temperature of a turbine's
fitted year, in excerpts labelled without a fault whose year holds no hour of a sibling excerpt's
fault; the labels choose the excerpts and nothing else. A rise ends at least 30 days before the
year does, where the most of its hours are read: a turbine's stops leave hours unread, and a
rise laid over them would be read by a sliver.

Each model's residual of the risen temperature is scored as the reading scores the trees' — how
far it lies from its answer, in the deviations of the year before the rise — and the rise is read
by the reading's own statistic against the blocks of the year before it; the reading's forms over
every temperature, the largest and the mean, stand beside, where one temperature's rise fades. A
model whose answers follow the temperatures it is handed takes up part of the rise; the farm's
trees, which never read a temperature, take up none. A forecaster's hour whose input holds a stop
is not scored, in the test as in a reading, and the variants are chosen between on the cells,
hour by temperature, and the rises every detector reads.

    uv run scripts/care_known_truth.py siblings --root data/raw/care/CARE_To_Compare --trees DIR
    uv run scripts/care_known_truth.py plan --root ... --trees DIR --out DIR [--seed 1]
    uv run scripts/care_known_truth.py read --trees DIR --chronos DIR --plan DIR --out DIR \\
        (--commit SHA | --trial)

``siblings`` writes ``siblings.npz`` beside the trees' hours: per excerpt, the hours of its
fitted year holding a row of a fault's lead-up in another excerpt of its turbine. ``plan``
chooses six excerpts and two temperatures of each, writes ``coverage.csv``, what each variant
would read of the trees' fitted hours (one that would read under half is not answered), places
and calibrates the rises on the trees and writes ``ramps.csv`` and ``calibration.csv``. ``read``
writes ``checks.csv`` and, where the test's own checks hold, ``known-truth.csv`` (each detector
and rise, and each span without one), ``errors.csv``, ``lifts.csv``, ``settled.csv`` and
``chosen.csv``, the variant the declared rule chooses; with ``--trial`` it writes the checks
alone. It refuses a forecaster's file answered from other hours, another plan or commit.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import astuple, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.shared.kernel.ordering import seeded_rank  # noqa: E402
from scripts.care_chronos2_answers import (  # noqa: E402
    FORECASTER,
    LEAST_KNOWN,
    VARIANTS,
    Provenance,
    Ramp,
    chunk_holding,
    clean_name,
    file_digest,
    holds_stop,
    kept,
    ramp_name,
    reach_of,
    stops_of,
)
from scripts.care_detection_reading import (  # noqa: E402
    SETTLING,
    Reading,
    settled,
    unusualness,
    written,
)
from scripts.care_excerpts import ROTOR_SPEED, Event, Excerpt, Hours, read_events  # noqa: E402
from scripts.care_normal_behaviour_scores import reduced, scale_of  # noqa: E402

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]

DAYS = (7, 15, 30)
HOURS_PER_DAY = 24
HOURS_PER_WEEK = 7 * HOURS_PER_DAY
# A rise ends at least this many hours before the fitted year does, away from the excerpt's event.
CLEARANCE = 30 * HOURS_PER_DAY
# The first hour every variant may answer, so every detector reads the same reference.
REFERENCE_FIRST = max(VARIANTS.values()) + LEAST_KNOWN
# The fewest hours of reference a rise is read beside.
LEAST_REFERENCE = 180 * HOURS_PER_DAY
EXCERPTS_PER_FARM = 2
TEMPERATURES_PER_EXCERPT = 2
# The share of the turbine's scored hours a temperature's residual must hold to carry a rise.
LEAST_HELD = 0.9
# The rise's sizes tried, in robust deviations of the trees' residual, smallest first.
GRID = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
# How far the middle size must lift the trees' statistic of the risen temperature.
CALIBRATED = 0.25
# The risen temperature read alone on a detector's own hours; the reading's forms over every
# temperature, the largest and the mean, beside: a rise in one temperature fades in them.
TEMPERATURE = "temperature"
VIEWS = (TEMPERATURE, "max", "mean")
# The risen temperature on the hours every variant left in reads: what chooses between them.
COMMON = "common"
TREES = "trees_fleet"
# How far a costlier variant's mean lift must lead a cheaper one's for it to be chosen.
MARGIN = 0.05
# The least share of the trees' read hours a variant must read, and of the rises it must give
# a statistic for, to stand in the choice: a detector blind most of the time is none.
LEAST_READ = 0.5
LEAST_RISES = 0.5
# How far a variant's echo of a stop may stand above the trees' before the note says so.
ECHO_BEYOND_TREES = 0.1


def detector_of(variant: str) -> str:
    """A variant of the forecaster as a detector is named."""
    return f"{FORECASTER}_{variant}"


def sibling_hours(own: Excerpt, hours: Hours, faults: Sequence[Excerpt]) -> Bools:
    """Per hour, whether the fitted year holds a row of a fault's lead-up in another excerpt.

    A row is the same row when every average it holds is, whatever its stamp: the benchmark's
    excerpts of one turbine overlap, shifted by whole years.
    """
    inside = {
        row.tobytes()
        for fault in faults
        for row in fault.values[
            (fault.ids >= fault.event.first_row) & (fault.ids <= fault.event.last_row)
        ]
    }
    matched = np.asarray([row.tobytes() in inside for row in own.values], dtype=np.bool_)
    matched &= own.fitted & ~np.isnan(own.values).all(axis=1)
    held: Bools = np.bincount(hours.of_row, weights=matched, minlength=hours.count) > 0
    return held


def faults_beside(event: Event, every: Sequence[Event]) -> list[Event]:
    """The excerpts of the same turbine whose event is a fault's lead-up."""
    return [
        other
        for other in every
        if other.farm == event.farm
        and other.turbine == event.turbine
        and other.event != event.event
        and other.anomaly
    ]


def chosen_excerpts(
    events: Sequence[Event], siblings: Mapping[str, Bools], seed: int
) -> list[Event]:
    """Two excerpts a farm in the seed's order, labelled without a fault, none with a sibling's.

    A farm with too few such excerpts takes the next labelled without a fault, its sibling hours
    left out of the reference.
    """
    picked: list[Event] = []
    for farm in sorted({event.farm for event in events}):
        quiet = [e for e in events if e.farm == farm and e.ranked and not e.anomaly]
        quiet.sort(key=lambda e: seeded_rank(seed, "known-truth", e.farm, e.event))
        clean = [e for e in quiet if not siblings[f"{e.farm}-{e.event}"].any()]
        rest = [e for e in quiet if e not in clean]
        picked += (clean + rest)[:EXCERPTS_PER_FARM]
    return picked


@dataclass(frozen=True)
class Span:
    """Where a rise ends in an excerpt and the reference before the longest.

    Attributes:
        last: The rise's last hour.
        reference_first: The reference's first hour.
    """

    last: int
    reference_first: int = REFERENCE_FIRST

    @classmethod
    def of(cls, fitted: int, weeks_back: int = 0) -> Span:
        """The span whose rises end the clearance, and so many weeks, before the fitted year."""
        return cls(last=fitted - 1 - CLEARANCE - weeks_back * HOURS_PER_WEEK)

    def first_of(self, days: int) -> int:
        return self.last - days * HOURS_PER_DAY + 1

    @property
    def reference_last(self) -> int:
        """The reference ends where the longest rise begins."""
        return self.first_of(max(DAYS)) - 1

    @property
    def reference_hours(self) -> int:
        return self.reference_last + 1 - self.reference_first


def chosen_temperatures(
    residuals: Floats, span: Span, conditions: int, label: str, seed: int
) -> list[int]:
    """Two temperatures in the seed's order whose residual holds most of the turbine's hours.

    A temperature's share is of the reference's hours in which any temperature is scored, so a
    turbine's stops do not count against its sensors. Both from the chunk of the first, so a
    forecaster's rise answers one chunk.
    """
    reference = np.isfinite(residuals[span.reference_first : span.reference_last + 1])
    scored = reference.any(axis=1)
    held = reference[scored].mean(axis=0) >= LEAST_HELD
    ranked = sorted(
        (int(t) for t in np.flatnonzero(held)),
        key=lambda t: seeded_rank(seed, "temperature", label, t),
    )
    if not ranked:
        raise ValueError(f"{label}: no temperature holds {LEAST_HELD:.0%} of its reference")
    chunk = chunk_holding(residuals.shape[1], conditions, ranked[0])
    return [t for t in ranked if t in chunk.tolist()][:TEMPERATURES_PER_EXCERPT]


def unread(residuals: Floats, held: Bools) -> Floats:
    """The residuals with the hours a stop holds left missing."""
    cleared: Floats = np.where(held[:, None], np.nan, residuals)
    return cleared


def common_cells(residuals: Mapping[str, Floats], held: Bools) -> Bools:
    """``[hours, temperatures]``: where every detector holds a residual, off the hours held.

    A forecaster leaves a temperature unanswered where too few of its hours are known, the
    trees where a load before the hour is: on these cells the detectors differ in their
    residuals alone.
    """
    cells: Bools = np.repeat(~held[:, None], next(iter(residuals.values())).shape[1], axis=1)
    for own in residuals.values():
        cells &= np.isfinite(own)
    return cells


def missed(residuals: Floats) -> float:
    """A model's mean absolute error about its residuals' median, as a score is centred."""
    return float(np.abs(residuals - np.median(residuals)).mean())


def stops_in(hourly: Mapping[str, NDArray[Any]]) -> Bools:
    """Per hour of an hours file, whether the turbine stands in a stop, by its rotor's speed."""
    speed = hourly["context"][:, hourly["targets"].shape[1] + ROTOR_SPEED]
    return stops_of(speed, int(hourly["fitted"]))


def view_series(residuals: Floats, span: Span, view: str, temperature: int) -> Floats:
    """The settled hourly score of a view over the span, each temperature in its reference's scale.

    ``temperature`` is how far the risen temperature lies; ``max`` and ``mean`` the reading's
    forms over every temperature.
    """
    window = residuals[span.reference_first : span.last + 1]
    reference = slice(0, span.reference_hours)
    far = np.full(window.shape, np.nan)
    for t in [temperature] if view == TEMPERATURE else range(window.shape[1]):
        scale = scale_of(window[reference, t], len(window[reference, t]))
        if scale is not None:
            far[:, t] = np.abs(window[:, t] - scale[0]) / scale[1]
    series = far[:, temperature] if view == TEMPERATURE else reduced(far)[view]
    return settled(series, SETTLING)


def rise_statistic(
    residuals: Floats, span: Span, days: int, view: str, reading: Reading, temperature: int
) -> float | None:
    """The reading's statistic of the rise's hours against the blocks of the reference."""
    series = view_series(residuals, span, view, temperature)
    begins = span.first_of(days) - span.reference_first
    # The year's blocks are the hours before the rise, as they are the hours before an event.
    return unusualness(
        series, fitted=begins, first=begins, last=span.last - span.reference_first, reading=reading
    )


def settled_share(residuals: Floats, span: Span, days: int, temperature: int) -> float:
    """The share of the rise's hours whose score of the risen temperature stands settled."""
    series = view_series(residuals, span, TEMPERATURE, temperature)
    return float(np.isfinite(series[span.first_of(days) - span.reference_first :]).mean())


def retention(clean: Floats, risen: Floats, rise: Floats) -> float:
    """The share of the rise the residuals keep over the hours both hold."""
    held = np.isfinite(clean) & np.isfinite(risen)
    return float((risen[held] - clean[held]).sum() / rise[held].sum())


def chosen_variant(
    lifts: Mapping[str, Mapping[str, float]], cost: Sequence[str], admitted: Sequence[str]
) -> str | None:
    """The variant chosen from each admitted one's mean lift by excerpt; None if none is admitted.

    From the cheapest admitted, a costlier one takes its place where its mean lift over the
    excerpts both give one is ahead by the margin and it is ahead in all excerpts but one: the
    choice does not turn on one excerpt. An excerpt where either gives no lift counts as not
    ahead.
    """
    order = [v for v in cost if v in admitted and v in lifts]
    if not order:
        return None
    chosen = order[0]
    for variant in order[1:]:
        excerpts = sorted(set(lifts[variant]) | set(lifts[chosen]))
        gaps = np.asarray(
            [lifts[variant].get(e, np.nan) - lifts[chosen].get(e, np.nan) for e in excerpts]
        )
        known = gaps[np.isfinite(gaps)]
        if len(known) and known.mean() >= MARGIN and (known > 0).sum() >= len(excerpts) - 1:
            chosen = variant
    return chosen


def stop_echo(series: Floats, stop: Bools) -> float:
    """How a score stands 25 to 215 hours after a stop's last hour, beside later hours.

    The ratio of the medians. An hour in the span's first 216 with no stop before it in the
    span is set aside: a stop before the span could still reach it.
    """
    since = np.full(len(series), np.nan)
    last: int | None = None
    for hour in range(len(series)):
        if stop[hour]:
            last = hour
        elif last is not None:
            since[hour] = hour - last
        elif hour >= 216:
            since[hour] = np.inf
    echoing = (since >= 25) & (since <= 215)
    # A span with no stop, or no hour read soon after one, holds no echo: missing.
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmedian(series[echoing]) / np.nanmedian(series[since >= 216]))


@dataclass(frozen=True)
class Laid:
    """An excerpt as the test reads it.

    Attributes:
        label: The excerpt's name.
        targets: ``[hours, temperatures]``, the whole hours of normal operation, no sibling's.
        trees: The farm's trees' residuals of them.
        conditions: How many conditions the farm's forecaster is handed.
        fitted: How many hours, from the first, are the fitted year.
        span: Where the excerpt's rises end.
        stop: Per hour, whether the turbine stands in a stop.
    """

    label: str
    targets: Floats
    trees: Floats
    conditions: int
    fitted: int
    span: Span
    stop: Bools

    @classmethod
    def read(cls, trees: Path, label: str, siblings: Bools) -> Laid:
        hourly = np.load(trees / f"hourly-{label}.npz")
        targets = np.where(siblings[:, None], np.nan, hourly["targets"])
        fleet = np.load(trees / f"answers-{label}.npz")["fleet"]
        fitted = int(hourly["fitted"])
        return cls(
            label=label,
            targets=targets,
            trees=targets - fleet,
            conditions=len(hourly["conditions"]),
            fitted=fitted,
            span=Span.of(fitted),
            stop=stops_in(hourly),
        )

    def held(self, variant: str) -> Bools:
        """Per hour, whether a variant's input holds a stop."""
        return holds_stop(self.stop, reach_of(VARIANTS[variant]))

    def spread_of(self, temperature: int) -> float:
        """The trees' residual's robust deviation over the reference: the rise's yardstick."""
        reference = self.trees[self.span.reference_first : self.span.reference_last + 1]
        scale = scale_of(reference[:, temperature], len(reference))
        if scale is None:
            raise ValueError(f"{self.label}: temperature {temperature} holds no reference")
        return scale[1]

    def read_share(self, variant: str) -> float:
        """The share of the trees' read hours of the fitted year a variant reads, by its stops."""
        year = Span(last=self.fitted - 1)
        trees = np.isfinite(view_series(self.trees, year, "mean", 0))
        own = np.isfinite(view_series(unread(self.trees, self.held(variant)), year, "mean", 0))
        return float(own.sum() / trees.sum())

    def placed(self, held: Bools) -> Laid:
        """The excerpt with its rises ending where the most of the longest one's hours are read.

        Among ends a week apart, from the clearance before the fitted year's end back while the
        reference keeps its least length; the latest of equals. ``held`` are the hours the
        widest variant left in does not read.
        """
        cleared = unread(self.trees, held)
        best, most = self.span, -1.0
        for weeks in range(self.fitted // HOURS_PER_WEEK):
            span = Span.of(self.fitted, weeks)
            if span.reference_hours < LEAST_REFERENCE:
                break
            rise = view_series(cleared, span, "mean", 0)[
                span.first_of(max(DAYS)) - span.reference_first :
            ]
            share = float(np.isfinite(rise).mean())
            if share > most:
                best, most = span, share
        return replace(self, span=best)


def admitted_variants(directory: Path) -> list[str]:
    """The variants ``coverage.csv`` leaves in the test, the cheapest first."""
    with (directory / "coverage.csv").open(newline="") as handle:
        return [row["variant"] for row in csv.DictReader(handle) if row["admitted"] == "True"]


def risen_trees(laid: Laid, ramp: Ramp) -> Floats:
    """The trees' residuals with a rise: the trees never read the temperature it lifts."""
    risen = laid.trees.copy()
    risen[:, ramp.temperature] += ramp.over(len(risen))
    return risen


def sibling_masks(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Each read excerpt's fitted hours that hold a sibling's fault rows, turbine by turbine."""
    from scripts.care_excerpts import read_excerpt

    events = read_events(arguments.root)
    masks: dict[str, Bools] = {}
    for turbine in sorted({(e.farm, e.turbine) for e in events}):
        own = [e for e in events if (e.farm, e.turbine) == turbine]
        read = {e.event: read_excerpt(arguments.root, e) for e in own}
        for event in own:
            faults = [read[other.event] for other in faults_beside(event, own)]
            excerpt = read[event.event]
            masks[f"{event.farm}-{event.event}"] = sibling_hours(excerpt, Hours.of(excerpt), faults)
    by_excerpt: dict[str, Any] = dict(masks)
    np.savez_compressed(arguments.trees / "siblings.npz", **by_excerpt)
    held = sum(bool(mask.any()) for mask in masks.values())
    print(f"{held} of {len(masks)} excerpts hold a sibling's fault hours", flush=True)


def planned(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads the benchmark
    """The excerpts chosen by their labels, then their plan."""
    siblings = dict(np.load(arguments.trees / "siblings.npz"))
    picked = chosen_excerpts(read_events(arguments.root), siblings, arguments.seed)
    labels = [f"{e.farm}-{e.event}" for e in picked]
    write_plan(arguments.trees, labels, siblings, arguments.seed, arguments.out)


def write_plan(
    trees: Path, labels: Sequence[str], siblings: Mapping[str, Bools], seed: int, out: Path
) -> None:
    """What each variant would read of the excerpts, and the rises placed and calibrated.

    Raises:
        SystemExit: If no variant reads enough, or the trees are lifted at no size tried.
    """
    laids = [Laid.read(trees, label, siblings[label]) for label in labels]
    out.mkdir(parents=True, exist_ok=True)
    coverage = []
    for variant in VARIANTS:
        shares = [laid.read_share(variant) for laid in laids]
        mean = float(np.mean(shares))
        coverage.append(
            {"variant": variant, "read": round(mean, 4), "admitted": mean >= LEAST_READ}
            | {laid.label: round(share, 4) for laid, share in zip(laids, shares, strict=True)}
        )
        print(f"{variant}: reads {mean:.2f} of the trees' hours", flush=True)
    written(out / "coverage.csv", coverage)
    admitted = admitted_variants(out)
    if not admitted:
        raise SystemExit("no variant reads half the trees' hours: no plan")
    laids = [laid.placed(laid.held(admitted[-1])) for laid in laids]
    chosen = [
        (laid, t, laid.spread_of(t))
        for laid in laids
        for t in chosen_temperatures(laid.trees, laid.span, laid.conditions, laid.label, seed)
    ]
    calibration: list[dict[str, object]] = []
    size = None
    for step in GRID:
        lifts = []
        for laid, t, spread in chosen:
            for days in DAYS:
                ramp = Ramp(t, laid.span.first_of(days), laid.span.last, step * spread)
                null = rise_statistic(laid.trees, laid.span, days, TEMPERATURE, Reading.LEVEL, t)
                value = rise_statistic(
                    risen_trees(laid, ramp), laid.span, days, TEMPERATURE, Reading.LEVEL, t
                )
                if null is not None and value is not None:
                    lifts.append(value - null)
        lift = float(np.mean(lifts))
        calibration.append({"size": step, "lift": round(lift, 4), "rises": len(lifts)})
        if size is None and lift >= CALIBRATED:
            size = step
    written(out / "calibration.csv", calibration)
    if size is None:
        raise SystemExit(f"the trees are lifted {CALIBRATED} at no size up to {GRID[-1]}: no plan")
    rows = [
        {
            "farm": laid.label.split("-")[0],
            "event": laid.label.split("-")[1],
            "temperature": t,
            "days": days,
            "amplitude_sd": size * factor,
            "amplitude": size * factor * spread,
            "first": laid.span.first_of(days),
            "last": laid.span.last,
            "reference_first": laid.span.reference_first,
            "reference_last": laid.span.reference_last,
        }
        for laid, t, spread in chosen
        for days in DAYS
        for factor in (0.5, 1.0, 2.0)
    ]
    written(out / "ramps.csv", rows)
    print(f"{len(laids)} excerpts, {len(chosen)} temperatures, size {size}: {len(rows)} rises")
    for laid in laids:
        ends = (laid.fitted - 1 - laid.span.last) // HOURS_PER_DAY
        print(f"{laid.label}: rises end {ends} days before the fitted year does", flush=True)


def truth_row(
    detector: str,
    label: str,
    temperature: int,
    days: int,
    size: float,
    view: str,
    residuals: Floats,
    span: Span,
) -> dict[str, object]:
    """A detector's statistic of one span, with a rise of ``size`` or none.

    The view ``common`` is the risen temperature's on residuals handed with only the hours every
    variant reads.
    """
    scored = TEMPERATURE if view == COMMON else view
    return {
        "detector": detector,
        "excerpt": label,
        "temperature": temperature,
        "days": days,
        "amplitude_sd": size,
        "view": view,
        "statistic": rise_statistic(residuals, span, days, scored, Reading.LEVEL, temperature),
    }


@dataclass(frozen=True)
class Gathered:
    """What the detectors read of a plan's rises.

    Attributes:
        variant_of: The variant each forecaster's detector stands for, the cheapest first.
        truth: Each detector's statistic of every rise and of each span without one.
        errors: Each detector's error by temperature on the cells every detector answers.
        coverage: Each detector's share of the trees' hours read, by excerpt.
        echo: Its stop's echo beyond the trees', by excerpt.
    """

    variant_of: Mapping[str, str]
    truth: Sequence[Mapping[str, object]]
    errors: Sequence[Mapping[str, object]]
    coverage: Mapping[str, Sequence[float]]
    echo: Mapping[str, Sequence[float]]


def gathered(trees: Path, planned_in: Path, chronos: Path, commit: str, trial: bool) -> Gathered:
    """Every detector's statistic of every planned rise and of each span without one.

    Raises:
        SystemExit: If a forecaster's file was answered from other hours, another plan or,
            but in a trial, another commit or a tree with changes.
    """
    siblings = dict(np.load(trees / "siblings.npz"))
    with (planned_in / "ramps.csv").open(newline="") as handle:
        plan = list(csv.DictReader(handle))
    variants = admitted_variants(planned_in)
    variant_of = {detector_of(v): v for v in variants}
    detectors = [TREES, *variant_of]
    truth: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    coverage: dict[str, list[float]] = {d: [] for d in detectors}
    echo: dict[str, list[float]] = {d: [] for d in detectors}
    for label in dict.fromkeys(f"{row['farm']}-{row['event']}" for row in plan):
        own = [r for r in plan if f"{r['farm']}-{r['event']}" == label]
        laid = Laid.read(trees, label, siblings[label])
        span = Span(last=int(own[0]["last"]), reference_first=int(own[0]["reference_first"]))
        hours = len(laid.targets)
        digest = file_digest(trees / f"hourly-{label}.npz")

        def answered(
            name: str,
            variant: str,
            rise: Ramp | None = None,
            digest: str = digest,
            span: Span = span,
        ) -> Mapping[str, NDArray[Any]]:
            wanted = Provenance(
                digest,
                VARIANTS[variant],
                commit,
                dirty=False,
                span=(span.reference_first, span.last),
                rise=None if rise is None else astuple(rise),
            )
            return kept(chronos / name, wanted, any_source=trial)

        answers: dict[str, Floats] = {
            d: answered(clean_name(v, label), v)["answers"] for d, v in variant_of.items()
        }
        # A detector's own hours: the trees' every one, a variant's but those a stop holds; and
        # the cells every detector answers off the stops of the widest variant.
        mask = {TREES: np.zeros(hours, dtype=np.bool_)} | {
            d: laid.held(v) for d, v in variant_of.items()
        }
        every = {TREES: laid.trees} | {d: laid.targets - a for d, a in answers.items()}
        cells = common_cells(every, laid.held(variants[-1]))
        clean = {d: unread(every[d], mask[d]) for d in detectors}
        window = slice(span.reference_first, span.last + 1)
        reference = slice(0, span.reference_hours)
        risen_temperatures = sorted({int(r["temperature"]) for r in own})
        read = {d: view_series(clean[d], span, "mean", 0) for d in detectors}
        for detector in detectors:
            both = np.isfinite(read[detector]) & np.isfinite(read[TREES])
            coverage[detector].append(
                float(np.isfinite(read[detector]).sum() / np.isfinite(read[TREES]).sum())
            )
            # A stop's echo in the hours both read, the forecaster's beyond the trees'.
            echo[detector].append(
                stop_echo(np.where(both, read[detector], np.nan), laid.stop[window])
                - stop_echo(np.where(both, read[TREES], np.nan), laid.stop[window])
            )
            on_common = np.where(cells, every[detector], np.nan)
            for t in risen_temperatures:
                for days in DAYS:
                    truth += [
                        truth_row(detector, label, t, days, 0.0, view, clean[detector], span)
                        for view in VIEWS
                    ]
                    truth.append(truth_row(detector, label, t, days, 0.0, COMMON, on_common, span))
            for t in range(laid.targets.shape[1]):
                held = cells[window][reference][:, t]
                if not held.any():
                    continue
                mae = missed(every[detector][window][reference][held, t])
                tree_error = missed(laid.trees[window][reference][held, t])
                errors.append(
                    {
                        "detector": detector,
                        "excerpt": label,
                        "temperature": t,
                        "hours": int(held.sum()),
                        "mae": mae,
                        "trees_mae": tree_error,
                        "ratio": mae / tree_error if tree_error > 0 else np.nan,
                    }
                )
        for row in own:
            ramp = Ramp.planned(row)
            days, size = int(row["days"]), float(row["amplitude_sd"])
            rise = ramp.over(hours)
            over = slice(ramp.first, ramp.last + 1)
            for detector in detectors:
                if detector == TREES:
                    lifted = risen_trees(laid, ramp)
                else:
                    variant = variant_of[detector]
                    through = answered(ramp_name(variant, row), variant, ramp)
                    moved = answers[detector].copy()
                    moved[over, through["chunk"]] = through["answers"]
                    targets = laid.targets.copy()
                    targets[:, ramp.temperature] += rise
                    lifted = targets - moved
                risen = unread(lifted, mask[detector])
                beside = {
                    "retention": retention(
                        clean[detector][over, ramp.temperature],
                        risen[over, ramp.temperature],
                        rise[over],
                    ),
                    "settled": settled_share(risen, span, days, ramp.temperature),
                }
                truth += [
                    truth_row(detector, label, ramp.temperature, days, size, view, risen, span)
                    | beside
                    for view in VIEWS
                ]
                on_common = np.where(cells, lifted, np.nan)
                truth.append(
                    truth_row(
                        detector, label, ramp.temperature, days, size, COMMON, on_common, span
                    )
                )
    return Gathered(variant_of, truth, errors, coverage, echo)


def concluded(read: Gathered, out: Path, trial: bool) -> str | None:
    """The checks written and, where the test holds and this is no trial, what chooses.

    Returns:
        The variant chosen; None in a trial, which sees the checks alone.

    Raises:
        SystemExit: If a check of the test fails, or no variant is left in.
    """
    variant_of, truth = read.variant_of, read.truth
    detectors = [TREES, *variant_of]
    out.mkdir(parents=True, exist_ok=True)
    checks, lifts, by_excerpt = judged(truth, read.errors, read.coverage, read.echo, detectors)
    settled_by = [
        {
            "detector": d,
            "settled": round(
                float(
                    np.mean(
                        [
                            float(str(r["settled"]))
                            for r in truth
                            if r["detector"] == d and "settled" in r
                        ]
                    )
                ),
                4,
            ),
        }
        for d in detectors
    ]
    for check in checks:
        print(" | ".join(str(value) for value in check.values()), flush=True)
    if trial:
        # A trial before the rule is committed sees the checks alone, nothing that chooses.
        written(out / "trial-checks.csv", checks)
        written(out / "trial-settled.csv", settled_by)
        return None
    written(out / "checks.csv", checks)
    failed = [c for c in checks if c["kind"] == "test" and not c["passed"]]
    if failed:
        # Nothing that chooses is written, so the test can be mended and run again blind.
        raise SystemExit(f"the test does not hold: {failed[0]['check']}; nothing is chosen")
    written(out / "known-truth.csv", truth)
    written(out / "errors.csv", read.errors)
    written(out / "settled.csv", settled_by)
    written(
        out / "lifts.csv",
        [{"detector": d, "view": v, "lift": round(lift, 4)} for (d, v), lift in lifts.items()]
        + [
            {"detector": d, "view": f"{COMMON}:{e}", "lift": round(lift, 4)}
            for d, excerpts in by_excerpt.items()
            for e, lift in excerpts.items()
        ],
    )
    left_in = [
        v
        for d, v in variant_of.items()
        if all(c["passed"] for c in checks if c["kind"] == "variant" and c["detector"] == d)
    ]
    winner = chosen_variant(
        {v: by_excerpt[detector_of(v)] for v in left_in}, list(VARIANTS), left_in
    )
    written(out / "chosen.csv", [{"chosen": winner or "", "left_in": " ".join(left_in)}])
    if winner is None:
        raise SystemExit("no variant is left in: nothing is chosen")
    print(f"chosen: {winner}", flush=True)
    return winner


def read_truth(arguments: argparse.Namespace) -> None:
    read = gathered(
        arguments.trees, arguments.plan, arguments.chronos, arguments.commit, arguments.trial
    )
    concluded(read, arguments.out, arguments.trial)


def statistic_of(row: Mapping[str, object]) -> float:
    value = row["statistic"]
    return np.nan if value is None or value == "" else float(str(value))


def judged(
    truth: Sequence[Mapping[str, object]],
    errors: Sequence[Mapping[str, object]],
    coverage: Mapping[str, Sequence[float]],
    echo: Mapping[str, Sequence[float]],
    detectors: Sequence[str],
) -> tuple[list[dict[str, object]], dict[tuple[str, str], float], dict[str, dict[str, float]]]:
    """The checks, each detector's lift by view, and its lift on the common hours by excerpt.

    A lift is a rise's statistic less the statistic of the same temperature and hours without
    the rise, the mean over the rises. By excerpt it is taken on the common view, over the
    rises every detector gives a lift there, so the variants are set beside one another on the
    same hours and rises. A check of the test that fails voids it; a variant's that fails leaves
    the variant out of the choice; a note gates nothing. The checks read the risen temperature
    on a detector's own hours. ``coverage`` is each excerpt's hours read over the trees',
    ``echo`` its stop's echo beyond the trees' in the hours both read.
    """

    def key(r: Mapping[str, object]) -> tuple[object, ...]:
        return (r["detector"], r["excerpt"], r["temperature"], r["days"], r["view"])

    def rise_of(r: Mapping[str, object]) -> tuple[object, ...]:
        return (r["excerpt"], r["temperature"], r["days"], r["amplitude_sd"])

    nulls = {key(r): statistic_of(r) for r in truth if float(str(r["amplitude_sd"])) == 0.0}
    risen = [r for r in truth if float(str(r["amplitude_sd"])) > 0.0]

    def lift_of(r: Mapping[str, object]) -> float:
        return statistic_of(r) - nulls[key(r)]

    def mean_lift(rows: Sequence[Mapping[str, object]]) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmean([lift_of(r) for r in rows])) if rows else float("nan")

    views = sorted({str(r["view"]) for r in risen})
    lifts = {
        (d, view): mean_lift([r for r in risen if r["detector"] == d and r["view"] == view])
        for d in detectors
        for view in views
    }
    # The rises every detector gives a lift on the common hours.
    given: dict[tuple[object, ...], list[float]] = {}
    for r in risen:
        if r["view"] == COMMON:
            given.setdefault(rise_of(r), []).append(lift_of(r))
    by_all = {
        rise
        for rise, values in given.items()
        if len(values) == len(detectors) and np.isfinite(values).all()
    }
    shared = [r for r in risen if r["view"] == COMMON and rise_of(r) in by_all]
    # Every planned excerpt stands by name: one with no rise every detector reads gives no
    # lift, which counts against a costlier variant.
    by_excerpt = {
        d: {
            e: mean_lift([r for r in shared if r["detector"] == d and r["excerpt"] == e])
            for e in sorted({str(r["excerpt"]) for r in risen})
        }
        for d in detectors
    }
    checks: list[dict[str, object]] = []

    def check(name: str, kind: str, detector: str, value: float, passed: bool) -> None:
        checks.append(
            {
                "check": name,
                "kind": kind,
                "detector": detector,
                "value": round(value, 4),
                "passed": bool(passed),
            }
        )

    alone = [r for r in risen if r["view"] == TEMPERATURE]
    kept = [abs(float(str(r["retention"])) - 1.0) for r in alone if r["detector"] == TREES]
    check("P1 trees keep the whole rise", "test", TREES, max(kept), max(kept) <= 1e-12)
    for d in detectors:
        kind = "test" if d == TREES else "variant"
        values = np.asarray(
            [v for k, v in nulls.items() if k[0] == d and k[4] == TEMPERATURE and np.isfinite(v)]
        )
        mean = float(values.mean())
        check("P3 the spans without a rise read as chance", kind, d, mean, 0.25 <= mean <= 0.75)
        whole = float((values == 1.0).mean())
        check("P3 few spans without a rise read beyond every block", kind, d, whole, whole <= 0.2)
    sizes = sorted({float(str(r["amplitude_sd"])) for r in alone})
    by_size = [
        mean_lift(
            [r for r in alone if r["detector"] == TREES and float(str(r["amplitude_sd"])) == size]
        )
        for size in sizes
    ]
    rising = all(a < b for a, b in pairwise(by_size))
    check("P4 the trees read a larger rise higher", "test", TREES, by_size[-1] - by_size[0], rising)
    middle = by_size[len(by_size) // 2]
    check("P4 the trees read the middle rise above chance", "test", TREES, middle, middle >= 0.2)
    finite = float(np.mean([np.isfinite(float(str(e["ratio"]))) for e in errors]))
    check("P6 the errors are finite", "test", TREES, finite, finite >= 0.95)
    for d in detectors[1:]:
        share = float(np.mean(coverage[d]) / np.mean(coverage[TREES]))
        check("P2 the hours read beside the trees'", "variant", d, share, share >= LEAST_READ)
        read = float(np.mean([np.isfinite(lift_of(r)) for r in alone if r["detector"] == d]))
        check("P2 the rises given a statistic", "variant", d, read, read >= LEAST_RISES)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kept_share = float(
                np.nanmean([float(str(r["retention"])) for r in alone if r["detector"] == d])
            )
            after = float(np.nanmedian(echo[d]))
        check("P5 the share of the rise kept", "variant", d, kept_share, -0.2 <= kept_share <= 1.2)
        # No gate: the hours whose input holds a stop are not read; this says what is left.
        check(
            "P7a a stop's echo beyond the trees'", "note", d, after, not after > ECHO_BEYOND_TREES
        )
    return checks, lifts, by_excerpt


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("siblings", "plan", "read"):
        command = commands.add_parser(name)
        command.add_argument("--trees", type=Path, required=True)
        if name != "read":
            command.add_argument("--root", type=Path, required=True)
    commands.choices["plan"].add_argument("--out", type=Path, required=True)
    commands.choices["plan"].add_argument("--seed", type=int, default=1)
    commands.choices["read"].add_argument("--chronos", type=Path, required=True)
    commands.choices["read"].add_argument("--plan", type=Path, required=True)
    commands.choices["read"].add_argument("--out", type=Path, required=True)
    commands.choices["read"].add_argument("--commit", default="", help="the declaration's")
    commands.choices["read"].add_argument(
        "--trial", action="store_true", help="the checks alone, before the rule is committed"
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "read" and not arguments.trial and not arguments.commit:
        parser.error("a reading that chooses needs the declaration's --commit")
    {"siblings": sibling_masks, "plan": planned, "read": read_truth}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
