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
every temperature, the largest and the mean, stand beside, where one temperature's rise fades.
The farm's trees never read a temperature and keep a rise whole. A forecaster handed the
temperature's own last hours follows the rise and keeps a hundredth of it; in its reference
form (``care_chronos2_answers.py``) it is handed none of them since a stretch before the year's
end, and is read here. A form stands only if it reads the rises as the trees must to be a
yardstick — a larger rise higher, the middle size lifted by 0.2 — and leads a ridge fitted on
the same stretch, the cheapest model that reads what it reads. Beside stand a copy of the
hour before, which follows a rise, and the stretch's median, which reads no condition.

    uv run scripts/care_known_truth.py siblings --root data/raw/care/CARE_To_Compare --trees DIR
    uv run scripts/care_known_truth.py plan --root ... --trees DIR --out DIR --forms FORM... \\
        [--seed 1] [--skip N] [--per-farm N] [--reference-days N]
    uv run scripts/care_known_truth.py read --trees DIR --chronos DIR --plan DIR --out DIR \\
        --forms FORM... (--commit SHA | --trial) [--screen]

``siblings`` writes ``siblings.npz`` beside the trees' hours: per excerpt, the hours of its
fitted year holding a row of a fault's lead-up in another excerpt of its turbine. ``plan``
chooses excerpts and two temperatures of each, writes ``coverage.csv``, what each form would
read of the trees' fitted hours by its stops (one that would read under half is not answered),
places and calibrates the rises on the trees and writes ``ramps.csv`` and ``calibration.csv``.
``read`` writes ``checks.csv`` and, where the test's own checks and each form's layout hold,
``known-truth.csv`` (each detector and rise, and each span without one), ``errors.csv``,
``lifts.csv``, ``settled.csv``, ``early.csv`` (a rise half grown where the year ends: what each
keeps of it) and ``chosen.csv``, the form the declared rule chooses or ``none``; with
``--trial`` it writes the checks and the settled shares alone. With ``--screen``, on a few
excerpts that only choose which forms go on, a form's layout stops nothing and ``screen.csv``
stands in place of a choice. It refuses a forecaster's file answered from other hours, another
plan or commit.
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
    GAP,
    LEAST_KNOWN,
    RECENT,
    VARIANTS,
    Frame,
    Provenance,
    Ramp,
    Reference,
    chunk_holding,
    clean_name,
    early_name,
    early_rise,
    early_rows,
    file_digest,
    holds_stop,
    kept,
    least_known,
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
from scripts.care_normal_behaviour_scores import reduced, ridge_fit, scale_of  # noqa: E402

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
# How far a form's statistic of the spans without a rise may lie from the trees' on the cells both
# answer, over the root of the excerpts read: further, and the year's hours and the hours after
# it are not answered alike. Twice what a form that answers them alike shows on one excerpt.
NULL_APART = 0.5
# What the middle size must lift a form's statistic by, as it must the trees' to be a yardstick.
LEAST_LIFT = 0.2
# Beside the forms, on their cells: the hour before copied, the stretch's median, a ridge on it.
COPY = "copy_1h"


def detector_of(variant: str) -> str:
    """A variant of the forecaster as a detector is named."""
    return f"{FORECASTER}_{variant}"


def reach_named(form: str) -> int:
    """How many hours before an hour a form's input can hold a stop.

    Raises:
        ValueError: If the name is neither a delayed variant's nor a reference form's.
    """
    if form in VARIANTS:
        return reach_of(VARIANTS[form])
    Reference.named(form)
    return RECENT


def ridge_named(form: Reference) -> str:
    """The ridge fitted on a form's stretch, as a detector is named."""
    return f"ridge_{form.length}"


def median_named(form: Reference) -> str:
    """The median of a form's stretch, as a detector is named."""
    return f"median_{form.length}"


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
    events: Sequence[Event],
    siblings: Mapping[str, Bools],
    seed: int,
    skip: int = 0,
    count: int = EXCERPTS_PER_FARM,
) -> list[Event]:
    """Excerpts of each farm in the seed's order, labelled without a fault, none with a sibling's.

    ``count`` a farm after the first ``skip``: a later draw takes none of an earlier one's. A
    farm with too few such excerpts takes the next labelled without a fault, its sibling hours
    left out of the reference.
    """
    picked: list[Event] = []
    for farm in sorted({event.farm for event in events}):
        quiet = [e for e in events if e.farm == farm and e.ranked and not e.anomaly]
        quiet.sort(key=lambda e: seeded_rank(seed, "known-truth", e.farm, e.event))
        clean = [e for e in quiet if not siblings[f"{e.farm}-{e.event}"].any()]
        rest = [e for e in quiet if e not in clean]
        picked += (clean + rest)[skip : skip + count]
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
    def of(cls, fitted: int, weeks_back: int = 0, reference_days: int | None = None) -> Span:
        """The span whose rises end the clearance, and so many weeks, before the fitted year.

        Its reference is every hour a variant may answer, or the ``reference_days`` before the
        longest rise.
        """
        last = fitted - 1 - CLEARANCE - weeks_back * HOURS_PER_WEEK
        if reference_days is None:
            return cls(last=last)
        first = last - (max(DAYS) + reference_days) * HOURS_PER_DAY + 1
        return cls(last=last, reference_first=max(first, REFERENCE_FIRST))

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


def chosen_variant(lifts: Mapping[str, Mapping[str, float]], cost: Sequence[str]) -> str | None:
    """The form chosen from each one's mean lift by excerpt; None if it is handed none.

    From the cheapest, a costlier one takes its place where its mean lift over the
    excerpts both give one is ahead by the margin and it is ahead in all excerpts but one: the
    choice does not turn on one excerpt. An excerpt where either gives no lift counts as not
    ahead.
    """
    order = [v for v in cost if v in lifts]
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
        reference_days: The days of reference before its longest rise; every hour a variant
            may answer without.
    """

    label: str
    targets: Floats
    trees: Floats
    conditions: int
    fitted: int
    span: Span
    stop: Bools
    reference_days: int | None = None

    @classmethod
    def read(
        cls, trees: Path, label: str, siblings: Bools, reference_days: int | None = None
    ) -> Laid:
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
            span=Span.of(fitted, reference_days=reference_days),
            stop=stops_in(hourly),
            reference_days=reference_days,
        )

    def held(self, reach: int) -> Bools:
        """Per hour, whether an input that reaches so many hours back holds a stop."""
        return holds_stop(self.stop, reach)

    def spread_of(self, temperature: int) -> float:
        """The trees' residual's robust deviation over the reference: the rise's yardstick."""
        reference = self.trees[self.span.reference_first : self.span.reference_last + 1]
        scale = scale_of(reference[:, temperature], len(reference))
        if scale is None:
            raise ValueError(f"{self.label}: temperature {temperature} holds no reference")
        return scale[1]

    def read_share(self, reach: int) -> float:
        """The share of the trees' read hours of the fitted year left by the stops in reach."""
        year = Span(last=self.fitted - 1)
        trees = np.isfinite(view_series(self.trees, year, "mean", 0))
        own = np.isfinite(view_series(unread(self.trees, self.held(reach)), year, "mean", 0))
        return float(own.sum() / trees.sum())

    def placed(self, held: Bools) -> Laid:
        """The excerpt with its rises ending where the most of the longest one's hours are read.

        Among ends a week apart, from the clearance before the fitted year's end back while the
        reference keeps its least length; the latest of equals. ``held`` are the hours the
        widest form left in does not read.
        """
        cleared = unread(self.trees, held)
        least = (
            LEAST_REFERENCE if self.reference_days is None else self.reference_days * HOURS_PER_DAY
        )
        best, most = self.span, -1.0
        for weeks in range(self.fitted // HOURS_PER_WEEK):
            span = Span.of(self.fitted, weeks, self.reference_days)
            if span.reference_hours < least:
                break
            rise = view_series(cleared, span, "mean", 0)[
                span.first_of(max(DAYS)) - span.reference_first :
            ]
            share = float(np.isfinite(rise).mean())
            if share > most:
                best, most = span, share
        return replace(self, span=best)


def with_rise(residuals: Floats, ramp: Ramp, copied: bool = False) -> Floats:
    """A model's residuals through a rise it is handed nothing of: the rise is added whole.

    The trees never read a temperature; a reference form, its stretch's median and a ridge on
    it read none since before the rise began. ``copied`` is the answer that copies the hour
    before: it is handed the rise's last hour, and keeps what the rise grew by since.
    """
    risen = residuals.copy()
    rise = ramp.over(len(risen))
    risen[:, ramp.temperature] += rise
    if copied:
        risen[1:, ramp.temperature] -= rise[:-1]
    return risen


def stretch_answers(
    features: Floats, targets: Floats, frame: Frame, length: int, span: Span
) -> tuple[Floats, Floats]:
    """What a stretch alone says of the hours a segment holds: its median, and a ridge on it.

    Both ``[hours, temperatures]`` over the span. Each segment's stretch is the ``length`` hours
    that end a week before it, as a reference form's is, and a temperature is answered where
    the form answers it. The ridge reads what the trees read, the conditions and the loads
    before the hour: the cheapest model of the stretch a forecaster handed it must lead.
    """
    median = np.full(targets.shape, np.nan)
    ridge = np.full(targets.shape, np.nan)
    whole = np.isfinite(features).all(axis=1)
    start = frame.start_of(span.reference_first)
    while start <= span.last:
        beyond = span.last + 1 if start >= frame.anchor else start + frame.segment
        end = start - GAP
        if end - length >= 0:
            stretch = slice(end - length, end)
            answered = np.arange(start, beyond)
            for t in np.flatnonzero(np.isfinite(targets[stretch]).any(axis=0)):
                known = np.isfinite(targets[stretch, t])
                if known.sum() < least_known(length):
                    continue
                median[start:beyond, t] = np.median(targets[stretch, t][known])
                rows = known & whole[stretch]
                if rows.any():
                    fit = ridge_fit(features[stretch][rows], targets[stretch, t][rows], 0)
                    read = answered[whole[start:beyond]]
                    ridge[read, t] = fit(features[read])
        if start >= frame.anchor:
            break
        start += frame.segment
    return median, ridge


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
    picked = chosen_excerpts(
        read_events(arguments.root), siblings, arguments.seed, arguments.skip, arguments.per_farm
    )
    labels = [f"{e.farm}-{e.event}" for e in picked]
    write_plan(
        arguments.trees,
        labels,
        siblings,
        arguments.seed,
        arguments.out,
        arguments.forms,
        arguments.reference_days,
    )


def write_plan(
    trees: Path,
    labels: Sequence[str],
    siblings: Mapping[str, Bools],
    seed: int,
    out: Path,
    forms: Sequence[str],
    reference_days: int | None = None,
) -> None:
    """What each form would read of the excerpts, and the rises placed and calibrated.

    Raises:
        SystemExit: If no form reads enough, or the trees are lifted at no size tried.
    """
    laids = [Laid.read(trees, label, siblings[label], reference_days) for label in labels]
    out.mkdir(parents=True, exist_ok=True)
    coverage = []
    for form in forms:
        shares = [laid.read_share(reach_named(form)) for laid in laids]
        mean = float(np.mean(shares))
        coverage.append(
            {"variant": form, "read": round(mean, 4), "admitted": mean >= LEAST_READ}
            | {laid.label: round(share, 4) for laid, share in zip(laids, shares, strict=True)}
        )
        print(f"{form}: reads {mean:.2f} of the trees' hours", flush=True)
    written(out / "coverage.csv", coverage)
    admitted = [str(row["variant"]) for row in coverage if row["admitted"]]
    if not admitted:
        raise SystemExit("no form reads half the trees' hours: no plan")
    widest = max(reach_named(form) for form in admitted)
    laids = [laid.placed(laid.held(widest)) for laid in laids]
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
                    with_rise(laid.trees, ramp), laid.span, days, TEMPERATURE, Reading.LEVEL, t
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
        forms: The reference form each forecaster's detector stands for.
        controls: The detectors set beside on the forms' cells, which choose nothing.
        truth: Each detector's statistic of every rise and of each span without one.
        errors: Each detector's error by temperature on the cells every form and the trees answer.
        early: What the trees, each form and its stretch's median and ridge keep and read of a
            rise half grown at the year's end.
        coverage: Each detector's share of the trees' hours read, by excerpt.
        echo: Its stop's echo beyond the trees', by excerpt.
    """

    forms: Mapping[str, Reference]
    controls: Sequence[str]
    truth: Sequence[Mapping[str, object]]
    errors: Sequence[Mapping[str, object]]
    early: Sequence[Mapping[str, object]]
    coverage: Mapping[str, Sequence[float]]
    echo: Mapping[str, Sequence[float]]


def gathered(
    trees: Path, planned_in: Path, chronos: Path, commit: str, trial: bool, forms: Sequence[str]
) -> Gathered:
    """Every detector's statistic of every planned rise and of each span without one.

    The year ends where an excerpt's longest rise begins: a reference form reads nothing of a
    rise from there on, so its residual with one is its clean residual and the rise, as the
    trees' is. Only the temperatures every form answered are read, of every detector.

    Raises:
        SystemExit: If a forecaster's file was answered from other hours, another plan or,
            but in a trial, another commit or a tree with changes.
        ValueError: If a planned rise begins before the year ends.
    """
    siblings = dict(np.load(trees / "siblings.npz"))
    with (planned_in / "ramps.csv").open(newline="") as handle:
        plan = list(csv.DictReader(handle))
    form_of = {detector_of(form.name): form for form in map(Reference.named, forms)}
    detectors = [TREES, *form_of]
    lengths = sorted({form.length for form in form_of.values()})
    controls = [
        COPY,
        *(name(Reference(length)) for length in lengths for name in (median_named, ridge_named)),
    ]
    truth: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    early: list[dict[str, object]] = []
    coverage: dict[str, list[float]] = {d: [] for d in detectors}
    echo: dict[str, list[float]] = {d: [] for d in detectors}
    for label in dict.fromkeys(f"{row['farm']}-{row['event']}" for row in plan):
        own = [r for r in plan if f"{r['farm']}-{r['event']}" == label]
        laid = Laid.read(trees, label, siblings[label])
        span = Span(last=int(own[0]["last"]), reference_first=int(own[0]["reference_first"]))
        frame = Frame.planned(own[0])
        hours = len(laid.targets)
        hourly = np.load(trees / f"hourly-{label}.npz")
        digest = file_digest(trees / f"hourly-{label}.npz")

        def answered(
            name: str,
            form: Reference,
            after: tuple[int, int] | None = None,
            rise: Ramp | None = None,
            digest: str = digest,
            span: Span = span,
            frame: Frame = frame,
        ) -> Mapping[str, NDArray[Any]]:
            wanted = Provenance(
                digest,
                form.name,
                commit,
                dirty=False,
                span=after or (span.reference_first, span.last),
                rise=None if rise is None else astuple(rise),
                frame=astuple(frame),
            )
            return kept(chronos / name, wanted, any_source=trial)

        answers: dict[str, Floats] = {
            d: answered(clean_name(form.name, label), form)["answers"]
            for d, form in form_of.items()
        }
        inside = np.all([np.isfinite(a).any(axis=0) for a in answers.values()], axis=0)
        targets = np.where(inside, laid.targets, np.nan)
        # A form's own hours are those no stop reaches; the trees' every one.
        held = laid.held(RECENT)
        mask = {TREES: np.zeros(hours, dtype=np.bool_)} | dict.fromkeys(form_of, held)
        every = {TREES: np.where(inside, laid.trees, np.nan)} | {
            d: targets - a for d, a in answers.items()
        }
        cells = common_cells(every, held)
        clean = {d: unread(every[d], mask[d]) for d in detectors}
        lagged = np.full(targets.shape, np.nan)
        lagged[1:] = hourly["context"][:-1, : targets.shape[1]]
        beside = {COPY: targets - lagged}
        for length in lengths:
            median, ridge = stretch_answers(hourly["features"], targets, frame, length, span)
            beside[median_named(Reference(length))] = targets - median
            beside[ridge_named(Reference(length))] = targets - ridge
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
        for detector in [*detectors, *controls]:
            residuals = (every | beside)[detector]
            on_common = np.where(cells, residuals, np.nan)
            for t in risen_temperatures:
                for days in DAYS:
                    if detector in clean:
                        truth += [
                            truth_row(detector, label, t, days, 0.0, view, clean[detector], span)
                            for view in VIEWS
                        ]
                    truth.append(truth_row(detector, label, t, days, 0.0, COMMON, on_common, span))
            for column in (int(c) for c in np.flatnonzero(inside)):
                read_cells = cells[window][reference][:, column]
                known = read_cells & np.isfinite(residuals[window][reference][:, column])
                if not known.any():
                    continue
                mae = missed(residuals[window][reference][known, column])
                tree_error = missed(every[TREES][window][reference][known, column])
                errors.append(
                    {
                        "detector": detector,
                        "excerpt": label,
                        "temperature": column,
                        "hours": int(known.sum()),
                        "mae": mae,
                        "trees_mae": tree_error,
                        "ratio": mae / tree_error if tree_error > 0 else np.nan,
                    }
                )
        for row in own:
            ramp = Ramp.planned(row)
            if ramp.first < frame.anchor:
                raise ValueError(f"{label}: a rise begins at {ramp.first}, before the year ends")
            days, size = int(row["days"]), float(row["amplitude_sd"])
            rise = ramp.over(hours)
            over = slice(ramp.first, ramp.last + 1)
            for detector in [*detectors, *controls]:
                lifted = with_rise((every | beside)[detector], ramp, copied=detector == COPY)
                on_common = np.where(cells, lifted, np.nan)
                if detector in clean:
                    risen = unread(lifted, mask[detector])
                    kept_and_settled = {
                        "settled": settled_share(risen, span, days, ramp.temperature)
                    }
                    if detector == TREES:
                        kept_and_settled["retention"] = retention(
                            clean[detector][over, ramp.temperature],
                            risen[over, ramp.temperature],
                            rise[over],
                        )
                    truth += [
                        truth_row(detector, label, ramp.temperature, days, size, view, risen, span)
                        | kept_and_settled
                        for view in VIEWS
                    ]
                truth.append(
                    truth_row(
                        detector, label, ramp.temperature, days, size, COMMON, on_common, span
                    )
                )
        for moved_back in early_rows(own):
            ramp = early_rise(moved_back)
            rise = ramp.over(hours)
            after = slice(frame.anchor, ramp.last + 1)
            # The hours after the year read against it, the scale from before the rise began.
            read_in = Span(last=ramp.last, reference_first=span.reference_first)
            days = (ramp.last - frame.anchor + 1) // HOURS_PER_DAY
            # How far each detector's answers move with the rise. The trees' do not; the rise lies
            # in the stretch the hours after the year read, so a form's answers of them are
            # answered anew and the stretch's median and ridge fitted anew on it.
            risen = np.full(targets.shape, np.nan)
            risen[:, ramp.temperature] = targets[:, ramp.temperature] + rise
            anew = {TREES: np.zeros(targets.shape)}
            for detector, form in form_of.items():
                through = answered(
                    early_name(form.name, moved_back), form, (frame.anchor, ramp.last), ramp
                )
                moved = answers[detector].copy()
                moved[after, through["chunk"]] = through["answers"]
                anew[detector] = moved - answers[detector]
            for length in lengths:
                fitted = stretch_answers(
                    hourly["features"], risen, frame, length, Span(ramp.last, frame.anchor)
                )
                for name, refit in zip((median_named, ridge_named), fitted, strict=True):
                    control = name(Reference(length))
                    moved = np.zeros(targets.shape)
                    moved[after] = (refit - (targets - beside[control]))[after]
                    anew[control] = moved
            for detector, moved in anew.items():
                clean_here = (every | beside)[detector]
                lifted = with_rise(clean_here, ramp)
                lifted[:, ramp.temperature] -= moved[:, ramp.temperature]
                statistic = [
                    rise_statistic(
                        np.where(cells, residuals, np.nan),
                        read_in,
                        days,
                        TEMPERATURE,
                        Reading.LEVEL,
                        ramp.temperature,
                    )
                    for residuals in (clean_here, lifted)
                ]
                early.append(
                    {
                        "detector": detector,
                        "excerpt": label,
                        "temperature": ramp.temperature,
                        "retention": retention(
                            np.where(cells, clean_here, np.nan)[after, ramp.temperature],
                            np.where(cells, lifted, np.nan)[after, ramp.temperature],
                            rise[after],
                        ),
                        "without": statistic[0],
                        "statistic": statistic[1],
                    }
                )
    return Gathered(form_of, controls, truth, errors, early, coverage, echo)


def concluded(read: Gathered, out: Path, trial: bool, screen: bool = False) -> str | None:
    """The checks written and, where the test holds and this is no trial, what chooses.

    A screen reads a few excerpts to choose which forms go on to the test: a form's layout
    check is reported there and stops nothing, and in place of a choice ``screen.csv`` sets each
    form's mean lift by excerpt beside its ridge's and its median's.

    Returns:
        The form chosen; None in a trial, which sees the checks alone, in a screen, and where
        no form passes the floor, which ``chosen.csv`` then says.

    Raises:
        SystemExit: If a check of the test fails or, but in a screen, one of a form's layout.
    """
    truth = read.truth
    detectors = [TREES, *read.forms]
    out.mkdir(parents=True, exist_ok=True)
    checks, lifts, by_excerpt = judged(
        truth, read.errors, read.coverage, read.echo, read.forms, read.controls
    )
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
    gates = [c for c in checks if c["kind"] != "floor"]
    for check in gates:
        print(" | ".join(str(value) for value in check.values()), flush=True)
    if trial:
        # A trial before the rule is committed sees the checks alone, nothing that chooses.
        written(out / "trial-checks.csv", gates)
        written(out / "trial-settled.csv", settled_by)
        return None
    for kind, said in (
        ("test", "the test does not hold"),
        ("layout", "a form is not laid soundly"),
    ):
        failed = [c for c in checks if c["kind"] == kind and not c["passed"]]
        if failed and not (screen and kind == "layout"):
            # Nothing that chooses is written, the floor's checks neither, so it can be mended
            # and run again blind.
            written(out / "checks.csv", gates)
            raise SystemExit(
                f"{said}: {failed[0]['check']} ({failed[0]['detector']}); nothing is chosen"
            )
    for check in checks:
        if check["kind"] == "floor":
            print(" | ".join(str(value) for value in check.values()), flush=True)
    written(out / "checks.csv", checks)
    written(out / "known-truth.csv", truth)
    written(out / "errors.csv", read.errors)
    written(out / "early.csv", read.early)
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
    if screen:
        mean = {d: float(np.nanmean(list(lifts.values()))) for d, lifts in by_excerpt.items()}
        written(
            out / "screen.csv",
            [
                {
                    "form": form.name,
                    "tokens": form.tokens,
                    "lift": round(mean[d], 4),
                    "ridge": round(mean[ridge_named(form)], 4),
                    "median": round(mean[median_named(form)], 4),
                    "trees": round(mean[TREES], 4),
                }
                for d, form in read.forms.items()
            ],
        )
        return None
    left_in = [
        form.name
        for d, form in read.forms.items()
        if all(c["passed"] for c in checks if c["kind"] == "floor" and c["detector"] == d)
    ]
    cost = sorted((form for form in read.forms.values()), key=lambda form: form.tokens)
    winner = chosen_variant(
        {name: by_excerpt[detector_of(name)] for name in left_in}, [form.name for form in cost]
    )
    written(out / "chosen.csv", [{"chosen": winner or "none", "left_in": " ".join(left_in)}])
    print(f"chosen: {winner or 'none: no form passes the floor'}", flush=True)
    return winner


def read_truth(arguments: argparse.Namespace) -> None:
    read = gathered(
        arguments.trees,
        arguments.plan,
        arguments.chronos,
        arguments.commit,
        arguments.trial,
        arguments.forms,
    )
    concluded(read, arguments.out, arguments.trial, arguments.screen)


def statistic_of(row: Mapping[str, object]) -> float:
    value = row["statistic"]
    return np.nan if value is None or value == "" else float(str(value))


def judged(
    truth: Sequence[Mapping[str, object]],
    errors: Sequence[Mapping[str, object]],
    coverage: Mapping[str, Sequence[float]],
    echo: Mapping[str, Sequence[float]],
    forms: Mapping[str, Reference],
    controls: Sequence[str] = (),
) -> tuple[list[dict[str, object]], dict[tuple[str, str], float], dict[str, dict[str, float]]]:
    """The checks, each detector's lift by view, and its lift on the common cells by excerpt.

    A lift is a rise's statistic less the statistic of the same temperature and hours without
    the rise, the mean over the rises. By excerpt and by size it is taken on the common view,
    over the rises the trees and every form give a lift there; the controls are read on those
    cells and rises and choose nothing. A check of the test that fails voids it. One of a
    form's layout says the form is not laid soundly — it reads too little, or its spans without
    a rise do not read as the trees' — and nothing is chosen until it is mended. The floor is
    what a form must pass to be chosen: the rises read as the trees must read them to be a
    yardstick, and a lead over the ridge fitted on its stretch. A note gates nothing. The
    checks but the floor read the risen temperature on a detector's own hours. ``coverage`` is
    each excerpt's hours read over the trees', ``echo`` its stop's echo beyond the trees' in
    the hours both read.
    """
    detectors = [TREES, *forms]

    def key(r: Mapping[str, object]) -> tuple[object, ...]:
        return (r["detector"], r["excerpt"], r["temperature"], r["days"], r["view"])

    def rise_of(r: Mapping[str, object]) -> tuple[object, ...]:
        return (r["excerpt"], r["temperature"], r["days"], r["amplitude_sd"])

    def size_of(r: Mapping[str, object]) -> float:
        return float(str(r["amplitude_sd"]))

    nulls = {key(r): statistic_of(r) for r in truth if size_of(r) == 0.0}
    risen = [r for r in truth if size_of(r) > 0.0]

    def lift_of(r: Mapping[str, object]) -> float:
        return statistic_of(r) - nulls[key(r)]

    def mean_lift(rows: Sequence[Mapping[str, object]]) -> float:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmean([lift_of(r) for r in rows])) if rows else float("nan")

    views = sorted({str(r["view"]) for r in risen})
    lifts = {
        (d, view): mean_lift([r for r in risen if r["detector"] == d and r["view"] == view])
        for d in [*detectors, *controls]
        for view in views
        if any(r["detector"] == d and r["view"] == view for r in risen)
    }
    # The rises the trees and every form give a lift on the common cells.
    given: dict[tuple[object, ...], list[float]] = {}
    for r in risen:
        if r["view"] == COMMON and r["detector"] in detectors:
            given.setdefault(rise_of(r), []).append(lift_of(r))
    by_all = {
        rise
        for rise, values in given.items()
        if len(values) == len(detectors) and np.isfinite(values).all()
    }
    shared = [r for r in risen if r["view"] == COMMON and rise_of(r) in by_all]
    # Every planned excerpt stands by name: one with no rise every detector reads gives no
    # lift, which counts against a form.
    excerpts = sorted({str(r["excerpt"]) for r in risen})
    by_excerpt = {
        d: {
            e: mean_lift([r for r in shared if r["detector"] == d and r["excerpt"] == e])
            for e in excerpts
        }
        for d in [*detectors, *controls]
    }
    sizes = sorted({size_of(r) for r in risen})

    def by_size(detector: str, rows: Sequence[Mapping[str, object]]) -> list[float]:
        return [
            mean_lift([r for r in rows if r["detector"] == detector and size_of(r) == size])
            for size in sizes
        ]

    for d in [*detectors, *controls]:
        for size, lift in zip(sizes, by_size(d, shared), strict=True):
            lifts[(d, f"{COMMON}:size {size:g}")] = lift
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

    def null_of(detector: str, view: str) -> NDArray[np.float64]:
        return np.asarray(
            [v for k, v in nulls.items() if k[0] == detector and k[4] == view and np.isfinite(v)]
        )

    alone = [r for r in risen if r["view"] == TEMPERATURE]
    kept = [abs(float(str(r["retention"])) - 1.0) for r in alone if r["detector"] == TREES]
    check("P1 trees keep the whole rise", "test", TREES, max(kept), max(kept) <= 1e-12)
    for d in detectors:
        kind = "test" if d == TREES else "layout"
        values = null_of(d, TEMPERATURE)
        mean = float(values.mean())
        check("P3 the spans without a rise read as chance", kind, d, mean, 0.25 <= mean <= 0.75)
        whole = float((values == 1.0).mean())
        check("P3 few spans without a rise read beyond every block", kind, d, whole, whole <= 0.2)
    trees_by_size = by_size(TREES, alone)
    rising = all(a < b for a, b in pairwise(trees_by_size))
    check(
        "P4 the trees read a larger rise higher",
        "test",
        TREES,
        trees_by_size[-1] - trees_by_size[0],
        rising,
    )
    middle = trees_by_size[len(trees_by_size) // 2]
    check(
        "P4 the trees read the middle rise above chance",
        "test",
        TREES,
        middle,
        middle >= LEAST_LIFT,
    )
    finite = float(np.mean([np.isfinite(float(str(e["ratio"]))) for e in errors]))
    check("P6 the errors are finite", "test", TREES, finite, finite >= 0.95)
    for d, form in forms.items():
        share = float(np.mean(coverage[d]) / np.mean(coverage[TREES]))
        check("P2 the hours read beside the trees'", "layout", d, share, share >= LEAST_READ)
        read = float(np.mean([np.isfinite(lift_of(r)) for r in alone if r["detector"] == d]))
        check("P2 the rises given a statistic", "layout", d, read, read >= LEAST_RISES)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            after = float(np.nanmedian(echo[d]))
        apart = float(null_of(d, COMMON).mean() - null_of(TREES, COMMON).mean())
        check(
            "P8 the spans without a rise read as the trees' do",
            "layout",
            d,
            apart,
            abs(apart) <= NULL_APART / np.sqrt(len(excerpts)),
        )
        # No gate: the hours whose input holds a stop are not read; this says what is left.
        check(
            "P7a a stop's echo beyond the trees'", "note", d, after, not after > ECHO_BEYOND_TREES
        )
        own = by_size(d, shared)
        # No size read lower than a smaller one, the largest above the smallest: a form that
        # reads two sizes beyond every block of the year reads them alike.
        check(
            "F1 a larger rise reads higher",
            "floor",
            d,
            own[-1] - own[0],
            all(a <= b for a, b in pairwise(own)) and own[-1] > own[0],
        )
        check(
            "F1 the middle rise is lifted",
            "floor",
            d,
            own[len(own) // 2],
            own[len(own) // 2] >= LEAST_LIFT,
        )
        ridge = by_excerpt.get(ridge_named(form), {})
        leads = np.asarray([by_excerpt[d][e] - ridge.get(e, np.nan) for e in excerpts])
        known = leads[np.isfinite(leads)]
        lead = float(known.mean()) if len(known) else float("nan")
        check("F2 the lead over the ridge on its stretch", "floor", d, lead, lead >= MARGIN)
        ahead = int((known > 0).sum())
        check(
            "F2 the excerpts it leads the ridge in",
            "floor",
            d,
            ahead,
            ahead >= len(excerpts) - 1,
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
    commands.choices["plan"].add_argument("--skip", type=int, default=0, help="excerpts a farm")
    commands.choices["plan"].add_argument("--per-farm", type=int, default=EXCERPTS_PER_FARM)
    commands.choices["plan"].add_argument("--reference-days", type=int)
    for name in ("plan", "read"):
        commands.choices[name].add_argument("--forms", nargs="+", required=True)
    commands.choices["read"].add_argument("--chronos", type=Path, required=True)
    commands.choices["read"].add_argument("--plan", type=Path, required=True)
    commands.choices["read"].add_argument("--out", type=Path, required=True)
    commands.choices["read"].add_argument("--commit", default="", help="the declaration's")
    commands.choices["read"].add_argument(
        "--trial", action="store_true", help="the checks alone, before the rule is committed"
    )
    commands.choices["read"].add_argument(
        "--screen", action="store_true", help="which forms go on: no layout gate, no choice"
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "read" and not arguments.trial and not arguments.commit:
        parser.error("a reading that chooses needs the declaration's --commit")
    {"siblings": sibling_masks, "plan": planned, "read": read_truth}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
