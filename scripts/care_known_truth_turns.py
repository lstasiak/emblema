r"""A known truth read with every month of a fitted year in its turn.

A slow rise added to one temperature is read by the reading's own statistic, the level of the
rise's hours beside the blocks of the year. Read once, after the year, the statistic rests on one
block's level: on six excerpts it could not tell two models apart. Here every 30-day segment of
the year stands in its turn as the hours after it: a rise is laid inside the segment, the rest
of the year is what it is read beside, and the lift is the mean over the segments. That is sound
for a model that learns nothing from the excerpt's own year in the order of its hours: the
farm's trees are fitted on other turbines, and a model that reads a stretch reads the one that
ends a week before the segment.

The turbines of a farm share their weather, so a month lifts them together, and so do the
turbines of two farms that stand in the same weather. The segments are therefore cut on one
clock for every farm that shares it: the excerpts of a farm are placed on calendars by the wind
they measure (``calendar_offsets``; an excerpt's own dates may be moved by whole years), the
farms' calendars on clocks the same way (``clocks_of``), and a lead is read over the turbines
and the months they share.

    uv run scripts/care_known_truth_turns.py siblings --root data/raw/care/CARE_To_Compare \\
        --trees DIR
    uv run scripts/care_known_truth_turns.py plan --root data/raw/care/CARE_To_Compare \\
        --trees DIR --out DIR
    uv run scripts/care_known_truth_turns.py tables --root data/raw/care/CARE_To_Compare \\
        --trees DIR --plan DIR --out DIR [--rows 10000] [--seed 1]
    uv run scripts/care_known_truth_turns.py stretches --trees DIR --plan DIR --out DIR \\
        --length HOURS
    uv run scripts/care_known_truth_turns.py read --trees DIR --plan DIR --out DIR \\
        --compare MODEL:CONTROL... [--answers NAME=DIR[:KEY]...] (--commit SHA | --trial) \\
        [--tables DIR] [--power DRAWS] [--resamples 10000] [--error MODEL=LOW:HIGH]...

``siblings`` writes ``siblings.npz`` beside the trees' hours: per excerpt, the hours of its
fitted year holding a row of a fault's lead-up in another excerpt of its turbine, which no model
is read at. ``plan`` places the excerpts labelled without a fault on their clocks and
writes ``years.csv``; the labels choose the excerpts and nothing else. ``read`` reads each model
named beside its control and the farm's trees and writes ``turns.csv`` (each segment),
``readings.csv`` (each lead with its interval over turbines and months, and without each farm
in turn; the two claims of the floor also with half-years for occasions) and ``floor.csv``
(which models detect as the trees do and lead their controls, the family held to the level
together, and whether they do by half-years too); with ``--power`` also ``power.csv``, how
often a lead of a known size is confirmed on turbines and months laid out and spread as these,
and how often a lead of nought is where a month's level carries into the next. ``checks.csv``
holds what must hold of every model's turns first, and each model's error beside the trees',
held to the band ``--error`` names for it: where a check fails, the checks and the
turns without their lifts are written and nothing is judged, which is all a reading does under
``--trial``. A reading begins by clearing what an earlier one wrote, and ``inputs.csv`` says
what it read and at which commit.

``tables`` writes, per planned excerpt, the hours of the farm's other turbines a model in the
trees' seat is handed (``table-<farm>-<event>.npz``: at most so many rows of ``features`` and the
temperatures' ``values`` in them, with the most rows asked and the seed that drew them).
``stretches`` writes the table of a model in the seat of the turbine's own first hours: per
segment, the hours of the stretch before it that the stretch's ridge is fitted on and the
segment's hours it answers (``stretch_rows``), so a model from outside reads the same rows.

A model is the trees (``trees_fleet``), a stretch's ridge or median (``ridge_<hours>``,
``median_<hours>``), the trees measured from their level over a stretch
(``trees_stretch_<hours>``), or answers in a directory named with ``--answers``,
``answers-<farm>-<event>.npz``, held to what they say they were answered from (``Answers``); a
name given with ``--answers`` that ends in a stretch's hours must say its segments.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import re
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.evaluation.domain.identifiers import UnitKey  # noqa: E402
from emblema.evaluation.domain.statistics.crossed_unit_bootstrap import (  # noqa: E402
    CrossedUnitBootstrap,
)
from emblema.evaluation.domain.statistics.crossed_unit_reading import (  # noqa: E402
    CrossedUnitReading,
)
from emblema.evaluation.domain.statistics.crossed_unit_rules import CrossedUnitRules  # noqa: E402
from emblema.evaluation.domain.statistics.crossed_units import (  # noqa: E402
    CrossedCell,
    CrossedUnits,
)
from emblema.shared.kernel.ordering import seeded_rank  # noqa: E402
from scripts.care_chronos2_answers import (  # noqa: E402
    DAY,
    GAP,
    RECENT,
    SEGMENT,
    Reference,
    chunks_of,
    clean_source,
    holds_stop,
    least_known,
    planned_rows,
    stops_of,
)
from scripts.care_detection_reading import (  # noqa: E402
    SETTLING,
    SPAN,
    Reading,
    running_medians,
    settled,
    written,
)
from scripts.care_excerpts import (  # noqa: E402
    ROTOR_SPEED,
    Event,
    Excerpt,
    Hours,
    read_events,
    read_excerpt,
)
from scripts.care_normal_behaviour_scores import others_of, ridge_fit, scale_of  # noqa: E402
from scripts.cold_start_cells import ROWS_PER_FEATURE  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Bools = NDArray[np.bool_]

DAYS = (7, 15, 30)
# Each rise as it is laid: its days, and how many of its lengths before the segment's end it ends.
PLACES = tuple((days, back) for days in DAYS for back in range(SEGMENT // (days * DAY)))
# A rise's sizes, in robust deviations of the trees' residual.
SIZES = (1.0, 2.0, 4.0)
# The year's blocks are read every so many hours: a block an hour on shares all but one of its
# running medians, each over twelve hours.
STRIDE = 12
# The blocks a rise is read beside must cover this many times its own length.
LEAST_BESIDE = 1.0
# Two excerpts lie on one calendar where their winds agree this well over this many hours.
LEAST_AGREEMENT = 0.8
LEAST_SHARED = 1000
# The hours two farms' excerpts may place their calendars apart by and still be one clock: a
# lag between farms is found to the hour, and the excerpts of two farms differ by one.
CLOCK_TOLERANCE = 1
# A series varies over the hours shared at a lag where its spread there exceeds this share of
# its whole sum of squares: the round-off of the sums over the lags is of that sum's size.
LEAST_SPREAD = 1e-9
# The farm's trees, the yardstick every model is read beside.
TREES = "trees_fleet"
ERROR_BESIDE = "error beside the trees"
# A model must lift the statistic by this share of the trees' lift to count as a detector.
FLOOR_SHARE = 0.5
# A span without a rise reads at the ceiling from here: a rise can lift it no further.
CEILING = 0.95
# The one-sided level a model's lead is held to, and the draws of the months it is read by.
ALPHA = 0.025
RESAMPLES = 10_000
# A model must be read on this share of the segments the trees are read on alone.
LEAST_READ = 0.5
# How far a model's statistic without a rise, and its share at the ceiling, may lie from its
# control's and the trees' on a farm's turbines, at each length of rise: a lift is capped by
# what the span reads before the rise.
NULL_APART = 0.1
# The earliest hour a segment begins at: the longest stretch and the week before it lie before,
# and the hours a forecaster's stretch is moved back by to end at an hour of the day.
STRETCH_FIRST = SEGMENT + GAP + DAY - 1
# The share of the turbine's scored hours a temperature's residual must hold to carry a rise.
LEAST_HELD = 0.9
# The most of the other turbines' hours a model in the trees' seat is handed.
TABLE_ROWS = 10_000
# The leads planted where a claim's power is simulated, and how much of a month's level the next
# month is given where a lead of nought is simulated with months that carry over.
PLANTED = (0.0, 0.03, 0.05, 0.1)
CARRIES = (0.6, 0.8)
# The months an occasion spans where a claim is read a second time. Months drawn one by one
# are taken to be apart from each other; where a month's level carries into the next, the
# interval they give is too narrow, and one drawn by half-years is as wide as the cells say.
HALF_YEAR = 6


def agreement(first: Floats, second: Floats, lag: int) -> tuple[float, int]:
    """How two series agree with the second begun ``lag`` hours after the first, and on how many.

    The correlation over the hours both hold; nought with fewer than two.
    """
    start, shift = max(lag, 0), max(-lag, 0)
    overlap = min(len(first) - start, len(second) - shift)
    if overlap < 2:
        return 0.0, 0
    one, other = first[start : start + overlap], second[shift : shift + overlap]
    both = np.isfinite(one) & np.isfinite(other)
    if both.sum() < 2 or one[both].std() == 0.0 or other[both].std() == 0.0:
        return 0.0, int(both.sum())
    return float(np.corrcoef(one[both], other[both])[0, 1]), int(both.sum())


def lag_between(first: Floats, second: Floats) -> tuple[int, float] | None:
    """The hours the second series begins after the first on the clock they share, or None.

    The lag at which they agree most over the hours both hold, where those are at least
    ``LEAST_SHARED`` and the agreement at least ``LEAST_AGREEMENT``. Every lag is ranked by sums
    over the shared hours, but for those at which a series does not vary: there the sums are
    round-off, whose size is set by the whole series and not by the hours shared. The highest
    is then measured on the hours themselves.
    """
    size = len(first) + len(second) - 1

    def summed(one: Floats, other: Floats) -> Floats:
        """Per lag, the sum over the shared hours of the products of two series."""
        product = np.fft.irfft(np.fft.rfft(one, size) * np.conj(np.fft.rfft(other, size)), size)
        return np.asarray(product, dtype=np.float64)

    held, kept = np.isfinite(first), np.isfinite(second)
    one, other = np.where(held, first, 0.0), np.where(kept, second, 0.0)
    ones, others = held.astype(np.float64), kept.astype(np.float64)
    hours = np.rint(summed(ones, others))
    count = np.maximum(hours, 1.0)
    of_one, of_other = summed(one, others), summed(ones, other)
    square, other_square = summed(one * one, others), summed(ones, other * other)
    spread, other_spread = square - of_one**2 / count, other_square - of_other**2 / count
    varies = (
        (hours >= LEAST_SHARED)
        & (spread > LEAST_SPREAD * float(one @ one))
        & (other_spread > LEAST_SPREAD * float(other @ other))
    )
    if not varies.any():
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        agreed = (summed(one, other) - of_one * of_other / count) / np.sqrt(spread * other_spread)
    place = int(np.argmax(np.where(varies, agreed, -np.inf)))
    # A sum's place k is the lag k, and the places from the end are the lags below nought.
    lag = place if place < len(first) else place - size
    measured, _ = agreement(first, second, lag)
    return (lag, measured) if measured >= LEAST_AGREEMENT else None


def walked[Node](
    roots: Sequence[Node],
    links: Mapping[tuple[Node, Node], int],
    refused: Callable[[Node, Node, int, int], str],
    *,
    apart: int = 0,
) -> dict[Node, tuple[Node, int]]:
    """Each node's root and the hours it begins after it, by the links between the nodes.

    A link holds the hours its second node begins after its first. The roots are tried in
    their order, a node reached from an earlier one is no root, and a node two paths reach
    keeps the hours of the first.

    Raises:
        ValueError: If a link's hours lie further than ``apart`` from those the nodes were
            placed by; ``refused`` words it from the two nodes, the link's hours and those.
    """
    begins: dict[Node, tuple[Node, int]] = {}
    for root in roots:
        if root in begins:
            continue
        begins[root] = (root, 0)
        reached = [root]
        while reached:
            at = reached.pop()
            for (one, other), hours in links.items():
                if at not in (one, other):
                    continue
                here = begins[at][1]
                beside, hour = (other, here + hours) if at == one else (one, here - hours)
                if beside not in begins:
                    begins[beside] = (root, hour)
                    reached.append(beside)
                elif abs(begins[beside][1] - hour) > apart:
                    between = begins[other][1] - begins[one][1]
                    raise ValueError(refused(one, other, hours, between))
    return begins


def calendar_offsets(winds: Mapping[str, Floats]) -> dict[str, tuple[int, int]]:
    """Each excerpt's calendar and the hour of it the excerpt begins at.

    Excerpts whose winds agree lie on one calendar, numbered from nought in the order of the
    names; an excerpt agreeing with none has its own. The offsets are counted from the calendar's
    first excerpt by name, so the months are those of the excerpts handed and move with them.

    Raises:
        ValueError: If two paths between excerpts of a calendar give different offsets.
    """
    names = sorted(winds)
    lags = {
        (a, b): found
        for i, a in enumerate(names)
        for b in names[i + 1 :]
        if (found := lag_between(winds[a], winds[b])) is not None
    }
    begins = walked(
        names,
        {pair: lag for pair, (lag, _) in lags.items()},
        lambda a, b, lag, between: (
            f"{a} and {b}: {lag} hours apart by their winds, {between} by the excerpts between them"
        ),
    )
    roots = [name for name in names if begins[name][0] == name]
    return {name: (roots.index(root), offset) for name, (root, offset) in begins.items()}


def calendars_of(
    winds: Mapping[str, Floats], farms: Mapping[str, str]
) -> dict[str, tuple[str, int, int]]:
    """Each excerpt's farm, its calendar among the farm's and the hour of it the excerpt begins at.

    ``farms`` names each excerpt's farm: a farm's excerpts are placed among themselves.
    """
    placed: dict[str, tuple[str, int, int]] = {}
    for farm in sorted(set(farms.values())):
        of_farm = {label: wind for label, wind in winds.items() if farms[label] == farm}
        for label, (calendar, offset) in calendar_offsets(of_farm).items():
            placed[label] = (farm, calendar, offset)
    return placed


def shift_between(shifts: Sequence[int]) -> int:
    """The hours one calendar begins after another, from the lags of the excerpts between them.

    The commonest lag, and of the commonest the one nearest nought.

    Raises:
        ValueError: If a lag lies further than ``CLOCK_TOLERANCE`` from it: the excerpts then
            do not place the two calendars on one clock.
    """
    counted = {shift: sum(other == shift for other in shifts) for shift in shifts}
    chosen = min(counted, key=lambda shift: (-counted[shift], abs(shift), shift))
    if apart := [shift for shift in shifts if abs(shift - chosen) > CLOCK_TOLERANCE]:
        raise ValueError(
            f"two calendars lie {chosen} hours apart by most of their excerpts and "
            f"{apart[0]} by another"
        )
    return chosen


def clocks_of(
    placed: Mapping[str, tuple[str, int, int]], winds: Mapping[str, Floats]
) -> dict[str, tuple[str, int]]:
    """Each excerpt's clock and the hour of it the excerpt begins at.

    ``placed`` holds each excerpt's farm, its calendar among the farm's and its hour on it.
    Calendars of different farms whose excerpts' winds agree lie on one clock, counted from the
    first of them by farm and number, so that farm's excerpts keep their hours. A clock is
    named by the farms on it and its number among the clocks of those farms.

    Raises:
        ValueError: If the excerpts between two calendars, or two paths between calendars, give
            hours further apart than ``CLOCK_TOLERANCE``.
    """
    # In the farms' order, so a pair of calendars is always named from the earlier farm's.
    names = sorted(placed, key=lambda name: (placed[name][0], name))
    found: dict[tuple[tuple[str, int], tuple[str, int]], list[int]] = {}
    for at, a in enumerate(names):
        for b in names[at + 1 :]:
            (farm_a, calendar_a, offset_a), (farm_b, calendar_b, offset_b) = placed[a], placed[b]
            if farm_a == farm_b or (lag := lag_between(winds[a], winds[b])) is None:
                continue
            # The hour of the first's calendar at which the second's begins.
            found.setdefault(((farm_a, calendar_a), (farm_b, calendar_b)), []).append(
                offset_a + lag[0] - offset_b
            )
    links = {pair: shift_between(shifts) for pair, shifts in found.items()}
    begins = walked(
        sorted({(farm, calendar) for farm, calendar, _ in placed.values()}),
        links,
        lambda one, other, shift, between: (
            f"calendar {other[1]} of farm {other[0]} begins {shift} hours after calendar "
            f"{one[1]} of farm {one[0]} by their excerpts, {between} by the farms between them"
        ),
        apart=CLOCK_TOLERANCE,
    )
    farms: dict[tuple[str, int], str] = {}
    for calendar, (root, _) in sorted(begins.items()):
        farms[root] = "+".join(sorted({*farms.get(root, "").split("+"), calendar[0]} - {""}))
    numbered: dict[tuple[str, int], str] = {}
    for root in sorted(farms):
        number = sum(farms[other] == farms[root] for other in numbered)
        numbered[root] = f"{farms[root]}/{number}"
    return {
        name: (numbered[begins[farm, calendar][0]], begins[farm, calendar][1] + offset)
        for name, (farm, calendar, offset) in placed.items()
    }


def segment_starts(offset: int, fitted: int, first: int = 0) -> list[int]:
    """The first hours of the clock's segments that lie whole in the hours read of a year.

    ``first`` is the earliest hour a segment may begin at, so a model's stretch lies before it.
    """
    start = (-offset) % SEGMENT
    while start < first:
        start += SEGMENT
    return list(range(start, fitted - SEGMENT + 1, SEGMENT))


def shared(residuals: Sequence[Floats]) -> list[Floats]:
    """Each model's residuals, missing wherever any of them is.

    Raises:
        ValueError: If no residuals are handed, or they differ in shape.
    """
    if not residuals or len({residual.shape for residual in residuals}) != 1:
        raise ValueError("models are compared on residuals of one shape")
    held = np.all([np.isfinite(residual) for residual in residuals], axis=0)
    return [np.where(held, residual, np.nan) for residual in residuals]


def block_levels(medians: Floats, reach: int, held: Ints, stride: int = STRIDE) -> Floats:
    """The level of each of a year's blocks read as an event is: at the hours it holds a median.

    A block is left out where it holds one at fewer than half of them, as the reading leaves it.
    """
    if len(medians) < reach or not len(held):
        return np.empty(0)
    blocks = sliding_window_view(medians, reach)[::stride][:, held]
    alike = blocks[(~np.isnan(blocks)).sum(axis=1) * 2 >= len(held)]
    return Reading.LEVEL.of(alike) if len(alike) else np.empty(0)


def turn_statistics(
    residual: Floats,
    starts: Sequence[int],
    spread: float,
    *,
    stride: int = STRIDE,
    least_beside: float = LEAST_BESIDE,
) -> tuple[Floats, Floats]:
    """The reading's statistic of each segment in its turn, without a rise and with each one.

    Args:
        residual: A model's residual of one temperature over a fitted year, missing where an
            hour is not read.
        starts: The first hour of each segment.
        spread: What a rise of size one comes to in the temperature's unit.
        stride: The hours between the year's blocks read.
        least_beside: How many times a rise's length the blocks it is read beside must cover.

    Returns:
        ``[segments, places]`` without a rise and ``[segments, places, sizes]`` with one, in the
        order of ``PLACES`` and ``SIZES``; missing where the rise's hours hold no settled span
        or the rest of the year too few blocks alike.

    Raises:
        ValueError: If a segment does not lie in the residual's hours.
    """
    hours = len(residual)
    if any(not 0 <= start <= hours - SEGMENT for start in starts):
        raise ValueError(f"a segment of {SEGMENT} hours does not lie in {hours}")
    nulls = np.full((len(starts), len(PLACES)), np.nan)
    risen = np.full((len(starts), len(PLACES), len(SIZES)), np.nan)
    for at, start in enumerate(starts):
        end = start + SEGMENT
        outside = np.ones(hours, dtype=np.bool_)
        outside[start:end] = False
        scale = scale_of(np.where(outside, residual, np.nan), hours)
        if scale is None:
            continue
        centre, deviation = scale
        far = settled(np.abs(residual - centre) / deviation, SETTLING)
        # The year without the segment. No block spans the gap: the medians are missing over
        # more hours than a block holds.
        rest = np.concatenate([far[:start], np.full(SEGMENT, np.nan), far[end:]])
        beside = running_medians(rest)[SPAN - 1 :]
        for place, (days, back) in enumerate(PLACES):
            length = days * DAY
            last = end - back * length
            first = last - length
            event = running_medians(far[first:last])[SPAN - 1 :]
            held = np.flatnonzero(~np.isnan(event))
            if not len(held):
                continue
            levels = block_levels(beside, length - SPAN + 1, held, stride)
            if not len(levels) or len(levels) * stride < least_beside * length:
                continue
            level = Reading.LEVEL.of(event[None, held])[0]
            nulls[at, place] = 1.0 - float((levels >= level).mean())
            grown = np.arange(1, length + 1) / length
            for z, size in enumerate(SIZES):
                lifted = np.abs(residual[first:last] + size * spread * grown - centre) / deviation
                # A rise moves no hour in or out of the hours read: the settled hours stand.
                within = np.where(np.isnan(far[first:last]), np.nan, lifted)
                level = Reading.LEVEL.of(running_medians(within)[SPAN - 1 :][None, held])[0]
                risen[at, place, z] = 1.0 - float((levels >= level).mean())
    return nulls, risen


def lift_of(nulls: Floats, risen: Floats) -> Floats:
    """Per segment, the mean lift over the lengths read, each the mean over its places and sizes.

    Missing where no place of the segment is read.
    """

    def mean_of_read(values: Floats) -> Floats:
        read = np.isfinite(values)
        total = np.where(read, values, 0.0).sum(axis=1)
        return np.where(read.any(axis=1), total / np.maximum(read.sum(axis=1), 1), np.nan)

    lifts = risen - nulls[:, :, None]
    by_length = [
        mean_of_read(
            lifts[:, [place for place, (of, _) in enumerate(PLACES) if of == days]].reshape(
                len(lifts), -1
            )
        )
        for days in DAYS
    ]
    return mean_of_read(np.stack(by_length, axis=1))


def stretch_rows(
    features: Floats, targets: Floats, starts: Sequence[int], length: int, held: Bools
) -> tuple[Bools, Bools, Bools]:
    """What a model of a stretch is handed for each segment, and the hours it answers.

    A segment's stretch is the ``length`` hours that end a week before it. A temperature is
    answered where enough of them are known, as a forecaster handed the stretch answers it,
    from the stretch's hours no stop holds: those are the hours a model is read at, and every
    model is handed the rotor's speed that says which they are. A model of the conditions is
    fitted on those of them whose conditions are whole, and only where they are as many as
    the ridge needs, so every such model answers the same temperatures from the same rows.

    Returns:
        ``level`` and ``rows``, both ``[segments, length, temperatures]``: the stretch's hours
        a temperature's level is taken over, and those a model of the conditions is fitted on;
        and ``read``, ``[segments, SEGMENT]``, the segment's hours such a model answers.
    """
    whole = np.isfinite(features).all(axis=1)
    level = np.zeros((len(starts), length, targets.shape[1]), dtype=np.bool_)
    rows = np.zeros(level.shape, dtype=np.bool_)
    read = np.zeros((len(starts), SEGMENT), dtype=np.bool_)
    for at, start in enumerate(starts):
        end = start - GAP
        if end - length < 0:
            continue
        stretch = slice(end - length, end)
        known = np.isfinite(targets[stretch])
        enough = known.sum(axis=0) >= least_known(length)
        level[at] = known & ~held[stretch, None] & enough
        fitted = level[at] & whole[stretch, None]
        rows[at] = fitted & (fitted.sum(axis=0) >= ROWS_PER_FEATURE * features.shape[1])
        read[at] = whole[start : start + SEGMENT]
    return level, rows, read


def stretch_models(
    features: Floats, targets: Floats, starts: Sequence[int], length: int, held: Bools
) -> tuple[Floats, Floats]:
    """What a stretch alone says of each segment's hours: its median, and a ridge fitted on it.

    Both ``[hours, temperatures]``, missing outside the segments, on the hours ``stretch_rows``
    names. The ridge reads what the trees read, the conditions and the loads before the hour:
    the cheapest model of a stretch. A forecaster's stretch ends up to 23 hours earlier, at the
    hour of the day of the hour it answers, so these read hours a little nearer the segment
    than it does.
    """
    median = np.full(targets.shape, np.nan)
    ridge = np.full(targets.shape, np.nan)
    level, rows, read = stretch_rows(features, targets, starts, length, held)
    for at, start in enumerate(starts):
        hours = np.arange(start - GAP - length, start - GAP)
        answered = np.arange(start, start + SEGMENT)[read[at]]
        for t in range(targets.shape[1]):
            if level[at, :, t].any():
                median[start : start + SEGMENT, t] = np.median(targets[hours[level[at, :, t]], t])
            if rows[at, :, t].any():
                handed = hours[rows[at, :, t]]
                ridge[answered, t] = ridge_fit(features[handed], targets[handed, t], 0)(
                    features[answered]
                )
    return median, ridge


def recentred(residuals: Floats, starts: Sequence[int], length: int) -> Floats:
    """A model's residuals with each segment's measured from the median of its stretch.

    What a turbine's own earlier hours can add to a model that never read it: the level its
    residual stood at over the ``length`` hours that end a week before the segment. Missing
    outside the segments and where the stretch holds too few residuals.
    """
    moved = np.full(residuals.shape, np.nan)
    for start in starts:
        end = start - GAP
        if end - length < 0:
            continue
        stretch = residuals[end - length : end]
        known = np.isfinite(stretch)
        level = np.full(residuals.shape[1], np.nan)
        for t in np.flatnonzero(known.sum(axis=0) >= least_known(length)):
            level[t] = np.median(stretch[known[:, t], t])
        moved[start : start + SEGMENT] = residuals[start : start + SEGMENT] - level
    return moved


@dataclass(frozen=True)
class Year:
    """An excerpt's fitted year as the test reads it.

    Attributes:
        label: The excerpt's name.
        farm: Its farm.
        turbine: Its turbine, the unit a lead is read over.
        clock: The clock it lies on, shared with every excerpt in its weather.
        offset: The hour of that clock it begins at.
        starts: The first hour of each segment read.
        temperatures: The temperatures a rise is laid into.
        spreads: Per such temperature, what a rise of size one comes to.
        residuals: Per model, ``[hours, temperatures]`` over the year, missing where an hour
            is not read.
    """

    label: str
    farm: str
    turbine: int
    clock: str
    offset: int
    starts: tuple[int, ...]
    temperatures: tuple[int, ...]
    spreads: tuple[float, ...]
    residuals: Mapping[str, Floats]

    @property
    def unit(self) -> str:
        return f"{self.farm}-{self.turbine}"

    def occasion(self, start: int) -> str:
        """The clock's month a segment lies in, by its middle hour."""
        month = (self.offset + start + SEGMENT // 2) // SEGMENT
        return f"{self.clock}/{month}"


@dataclass(frozen=True)
class Turn:
    """One temperature's segment in its turn, read by several models on the hours they share.

    Attributes:
        label: The excerpt.
        unit: Its turbine.
        farm: Its farm.
        occasion: The clock's month, which every turbine on the clock shares.
        temperature: The temperature the rises are laid into.
        start: The segment's first hour.
        lifts: Per model, the segment's mean lift.
        nulls: Per model and length of rise, its mean statistic without a rise; missing where
            the length is not read.
        ceilings: Per model and length, the share of its places read at the ceiling without
            a rise.
    """

    label: str
    unit: str
    farm: str
    occasion: str
    temperature: int
    start: int
    lifts: Mapping[str, float]
    nulls: Mapping[str, tuple[float, ...]]
    ceilings: Mapping[str, tuple[float, ...]]


def by_length(values: Floats) -> tuple[float, ...]:
    """The mean over each length's places read; missing where a length has none."""
    means = []
    for days in DAYS:
        of = values[[place for place, (length, _) in enumerate(PLACES) if length == days]]
        read = of[np.isfinite(of)]
        means.append(float(read.mean()) if len(read) else float("nan"))
    return tuple(means)


def turns_of(year: Year, models: Sequence[str]) -> list[Turn]:
    """Every segment of a year read by the models named, each temperature on their shared hours.

    A segment none of whose places is read is left out: sharing their hours, the models are
    read at the same places or not at all.
    """
    turns: list[Turn] = []
    for temperature, spread in zip(year.temperatures, year.spreads, strict=True):
        masked = shared([year.residuals[model][:, temperature] for model in models])
        read = {
            model: turn_statistics(residual, year.starts, spread)
            for model, residual in zip(models, masked, strict=True)
        }
        lifts = {model: lift_of(*statistics) for model, statistics in read.items()}
        for at, start in enumerate(year.starts):
            if not np.isfinite(lifts[models[0]][at]):
                continue
            nulls = {model: read[model][0][at] for model in models}
            at_ceiling = {
                model: np.where(np.isfinite(null), null >= CEILING, np.nan)
                for model, null in nulls.items()
            }
            turns.append(
                Turn(
                    label=year.label,
                    unit=year.unit,
                    farm=year.farm,
                    occasion=year.occasion(start),
                    temperature=temperature,
                    start=start,
                    lifts={model: float(lifts[model][at]) for model in models},
                    nulls={model: by_length(null) for model, null in nulls.items()},
                    ceilings={model: by_length(share) for model, share in at_ceiling.items()},
                )
            )
    return turns


def over_turbines(values: Sequence[tuple[str, str, float]]) -> float:
    """The mean over turbines of each turbine's mean over its months, a month the mean of its turns.

    Each value comes with its turbine and month; missing ones are left out, and the mean is
    missing where none is left. The weights are those a lead is read with.
    """
    cells: dict[tuple[str, str], list[float]] = {}
    for unit, occasion, value in values:
        if np.isfinite(value):
            cells.setdefault((unit, occasion), []).append(value)
    units: dict[str, list[float]] = {}
    for (unit, _), of_cell in cells.items():
        units.setdefault(unit, []).append(float(np.mean(of_cell)))
    return float(np.mean([np.mean(of_unit) for of_unit in units.values()])) if units else np.nan


def spanning(occasion: str, months: int) -> str:
    """The occasion of so many of a clock's months that a month lies in."""
    clock, _, month = occasion.rpartition("/")
    return f"{clock}/{int(month) // months}"


def crossed(
    turns: Sequence[Turn], model: str, beside: str, share: float = 1.0, months: int = 1
) -> list[CrossedUnits]:
    """A model's lift over ``share`` of another's, as cells of a turbine on an occasion.

    A group is a farm, and an occasion ``months`` of its clock's months, which the turbines
    of another farm on that clock share. A cell is the mean
    over the turns of its turbine and occasion, each excerpt and temperature weighing alike, of
    the other's lift less the model's: a lead lies below nought, as a reading on crossed units
    takes it.
    """
    cells: dict[str, dict[tuple[str, str], list[float]]] = {}
    for turn in turns:
        behind = share * turn.lifts[beside] - turn.lifts[model]
        cell = (turn.unit, spanning(turn.occasion, months))
        cells.setdefault(turn.farm, {}).setdefault(cell, []).append(behind)
    return [
        CrossedUnits(
            group=farm,
            members=(beside,),
            cells=tuple(
                CrossedCell(
                    unit=UnitKey(unit), occasion=occasion, windows=1, sums=(float(np.mean(values)),)
                )
                for (unit, occasion), values in sorted(of_farm.items())
            ),
        )
        for farm, of_farm in sorted(cells.items())
    ]


@dataclass(frozen=True)
class Compared:
    """A model's lift beside another's over the turbines and the occasions they share.

    Attributes:
        model: The model read.
        beside: The model it is read beside.
        share: The share of the other's lift it is held to.
        reading: The lead as a reading on crossed units takes it, below nought.
        units: How many turbines it is read on.
        occasions: How many occasions.
        months: How many months an occasion spans.
    """

    model: str
    beside: str
    share: float
    reading: CrossedUnitReading
    units: int
    occasions: int
    months: int = 1

    @property
    def lead(self) -> float:
        """The model's mean lift less the share of the other's, over the turbines."""
        return -self.reading.log_ratio

    def edges(self) -> tuple[float, float]:
        """Where the lead lies, each tail the level a claim is held to."""
        low, high = self.reading.edges(1.0 - 2.0 * ALPHA)
        return -high, -low

    def row(self) -> dict[str, object]:
        low, high = self.edges()
        return {
            "model": self.model,
            "beside": self.beside,
            "share": self.share,
            "lead": round(self.lead, 4),
            "error": round(self.reading.standard_error, 4),
            "low": round(low, 4),
            "high": round(high, 4),
            "chance": round(self.reading.p_value(), 5),
            "degrees": self.reading.degrees,
            "units": self.units,
            "occasions": self.occasions,
            "occasion_months": self.months,
        }


def compared(
    turns: Sequence[Turn],
    model: str,
    beside: str,
    share: float = 1.0,
    *,
    months: int = 1,
    resamples: int = RESAMPLES,
) -> Compared:
    """A model's lift beside ``share`` of another's, read over the turbines and their occasions.

    Raises:
        ValueError: If the turns hold no segment.
    """
    if not turns:
        raise ValueError(f"{model} beside {beside}: no segment is read")
    groups = crossed(turns, model, beside, share, months)
    return Compared(
        model=model,
        beside=beside,
        share=share,
        reading=CrossedUnitBootstrap(resamples=resamples).read(groups),
        units=sum(len(group.units) for group in groups),
        occasions=len({occasion for group in groups for occasion in group.occasions}),
        months=months,
    )


@dataclass(frozen=True)
class Candidate:
    """A model held to the floor: a detector as the trees are one, and ahead of its control.

    Attributes:
        model: The model.
        control: The cheapest model of what it reads.
        detects: Its lift beside ``FLOOR_SHARE`` of the trees'.
        leads: Its lift beside its control's.
        trees: Its lift beside the trees'.
        detects_by_half_years: ``detects``, its occasions half-years.
        leads_by_half_years: ``leads``, its occasions half-years.
    """

    model: str
    control: str
    detects: Compared
    leads: Compared
    trees: Compared
    detects_by_half_years: Compared
    leads_by_half_years: Compared

    @classmethod
    def read(
        cls, turns: Sequence[Turn], model: str, control: str, *, resamples: int = RESAMPLES
    ) -> Candidate:
        """A model read on the turns it shares with its control and the trees."""
        return cls(
            model=model,
            control=control,
            detects=compared(turns, model, TREES, FLOOR_SHARE, resamples=resamples),
            leads=compared(turns, model, control, resamples=resamples),
            trees=compared(turns, model, TREES, resamples=resamples),
            detects_by_half_years=compared(
                turns, model, TREES, FLOOR_SHARE, months=HALF_YEAR, resamples=resamples
            ),
            leads_by_half_years=compared(
                turns, model, control, months=HALF_YEAR, resamples=resamples
            ),
        )

    @property
    def may_lead_the_trees(self) -> bool:
        """Whether its lift beside the trees' does not lie wholly below theirs.

        Each model is held to the level on its own here, not the family together: this denies
        a claim, and denies it a little too readily where several models are read.
        """
        return self.trees.edges()[1] >= 0.0


def floor_passed(candidates: Sequence[Candidate], *, half_years: bool = False) -> tuple[bool, ...]:
    """Per candidate, whether it passes the floor, the family held to the level together.

    A candidate enters by the larger chance of its two claims, to detect and to lead its
    control, and the candidates are held under Holm's correction. With ``half_years`` the
    claims are those read by half-years: whether the floor holds where months are not apart.
    """
    rows = [
        (c.detects_by_half_years.reading, c.leads_by_half_years.reading)
        if half_years
        else (c.detects.reading, c.leads.reading)
        for c in candidates
    ]
    return CrossedUnitRules(alpha=ALPHA).leads(rows)


def gates(
    turns: Sequence[Turn], model: str, control: str, alone: Mapping[str, int]
) -> list[dict[str, object]]:
    """What must hold of a model's turns before its lead is judged.

    ``alone`` is, per farm, how many segments the trees are read on by themselves. A model read
    on few of a farm's, on one turbine or in one month, or whose spans without a rise read
    apart from its control's or the trees', is not laid out as they are: its lift is no measure
    of what it detects. The spans are compared farm by farm and length by length, over the
    turbines as a lead is; a length that under half a farm's turns read is reported and holds
    nothing back, as it weighs little in a lift and its spans are few.
    """
    checks: list[dict[str, object]] = []

    def check(name: str, value: float, bound: float, passed: bool, **where: object) -> None:
        checks.append(
            {"model": model, "check": name, "farm": "", "days": "", "read": ""}
            | where
            | {"value": round(value, 4), "bound": bound, "passed": bool(passed)}
        )

    units, months = {t.unit for t in turns}, {t.occasion for t in turns}
    check("turbines read", len(units), 2, len(units) >= 2)
    check("months read", len(months), 2, len(months) >= 2)
    for farm, segments in sorted(alone.items()):
        own = [turn for turn in turns if turn.farm == farm]
        share = len(own) / max(segments, 1)
        check(
            "segments read beside the trees' own", share, LEAST_READ, share >= LEAST_READ, farm=farm
        )
        for at, days in enumerate(DAYS):
            read = float(np.mean([np.isfinite(t.nulls[model][at]) for t in own])) if own else 0.0
            for beside in (control, TREES):
                for name, of in (
                    ("statistic without a rise", "nulls"),
                    ("share at the ceiling", "ceilings"),
                ):
                    apart = over_turbines(
                        [
                            (
                                t.unit,
                                t.occasion,
                                getattr(t, of)[model][at] - getattr(t, of)[beside][at],
                            )
                            for t in own
                        ]
                    )
                    check(
                        f"{name} beside {beside}",
                        apart,
                        NULL_APART,
                        read < LEAST_READ or abs(apart) <= NULL_APART,
                        farm=farm,
                        days=days,
                        read=round(read, 4),
                    )
    return checks


def error_checks(
    years: Sequence[Year], model: str, control: str, band: tuple[float, float] | None
) -> list[dict[str, object]]:
    """Per farm, a model's error over its years beside the trees', held to a band if one is named.

    The error is the summed distance of a residual from its temperature's median, over the
    hours the model, its control and the trees all answer and the temperatures a rise is laid
    into, so a model's constant offset does not count against it. It says whether the answers
    are those of the model declared, before anything is judged: a model far outside the band
    it was declared in is answered wrongly, whatever its lift.
    """
    summed: dict[str, list[float]] = {}
    for year in years:
        held = shared([year.residuals[name] for name in (model, control, TREES)])
        columns = list(year.temperatures)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            errors = [
                float(np.nansum(np.abs(part[:, columns] - np.nanmedian(part[:, columns], axis=0))))
                for part in (held[0], held[2])
            ]
        of_farm = summed.setdefault(year.farm, [0.0, 0.0])
        of_farm[0] += errors[0]
        of_farm[1] += errors[1]
    checks: list[dict[str, object]] = []
    for farm, (own, trees) in sorted(summed.items()):
        ratio = own / trees if trees > 0.0 else float("nan")
        checks.append(
            {
                "model": model,
                "check": ERROR_BESIDE,
                "farm": farm,
                "days": "",
                "read": "",
                "value": round(ratio, 4),
                "bound": "" if band is None else f"{band[0]:g} to {band[1]:g}",
                "passed": bool(band is None or band[0] <= ratio <= band[1]),
            }
        )
    return checks


def spreads_of(groups: Sequence[CrossedUnits]) -> tuple[float, float, float]:
    """How far a lead's cells spread between turbines, between a clock's months and beyond both.

    The months held by two turbines or more are fitted as a turbine's level and a month's; what
    is left over is the cells' own spread. A month's spread is its levels' within a clock less
    what the cells' own puts into them, and a turbine's is its means' over every month it is
    read in less what the months and the cells put into those.
    """
    cells = [
        (str(cell.unit), cell.occasion, -cell.sums[0]) for group in groups for cell in group.cells
    ]
    held = {occasion: sum(o == occasion for _, o, _ in cells) for _, occasion, _ in cells}
    paired = [cell for cell in cells if held[cell[1]] >= 2]
    units = sorted({unit for unit, _, _ in paired})
    months = sorted({occasion for _, occasion, _ in paired})
    design = np.zeros((len(paired), len(units) + len(months)))
    for row, (unit, occasion, _) in enumerate(paired):
        design[row, units.index(unit)] = 1.0
        design[row, len(units) + months.index(occasion)] = 1.0
    values = np.asarray([value for *_, value in paired])
    fitted, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    left = values - design @ fitted
    freedom = len(paired) - int(rank)
    own = float(left @ left / freedom) if freedom > 0 else 0.0
    levels: dict[str, list[tuple[float, int]]] = {}
    for at, occasion in enumerate(months):
        levels.setdefault(occasion.rpartition("/")[0], []).append(
            (float(fitted[len(units) + at]), held[occasion])
        )
    between, noise, count = 0.0, 0.0, 0
    for of_clock in levels.values():
        if len(of_clock) < 2:
            continue
        between += float(np.var([level for level, _ in of_clock], ddof=1)) * len(of_clock)
        noise += sum(own / turbines for _, turbines in of_clock)
        count += len(of_clock)
    month = max(between / count - noise / count, 0.0) if count else 0.0
    every = sorted({unit for unit, _, _ in cells})
    read = {unit: [value for u, _, value in cells if u == unit] for unit in every}
    means = [float(np.mean(of_unit)) for of_unit in read.values()]
    within = float(np.mean([(month + own) / len(of_unit) for of_unit in read.values()]))
    turbine = max(float(np.var(means, ddof=1)) - within, 0.0) if len(means) > 1 else 0.0
    return float(np.sqrt(turbine)), float(np.sqrt(month)), float(np.sqrt(own))


def month_before(occasion: str) -> str:
    """The clock's month before a month, as the months are named."""
    clock, _, month = occasion.rpartition("/")
    return f"{clock}/{int(month) - 1}"


def confirmed_share(
    groups: Sequence[CrossedUnits],
    spreads: tuple[float, float, float],
    lead: float,
    *,
    carry: float = 0.0,
    months: int = 1,
    alpha: float = ALPHA,
    draws: int = 1000,
    resamples: int = 500,
    seed: int = 1,
) -> float:
    """How often a lead of a known size is confirmed on turbines and months laid out as these.

    Each simulated reading draws a level for every turbine, one for every month of a clock and
    one for every cell, about the lead planted, with the spreads given, and is read as a real
    one is, by occasions of ``months`` months. A month's level takes ``carry`` of the level of
    the month before it, where the clock holds one, and keeps its spread. A lead of nought
    shows how often the level is exceeded where nothing is there.
    """
    unit_spread, month_spread, cell_spread = spreads
    layout = [
        (group.group, str(cell.unit), cell.occasion) for group in groups for cell in group.cells
    ]
    units = sorted({unit for _, unit, _ in layout})
    # In the clock's order, so the month before a month is drawn before it.
    in_order = sorted(
        {occasion for _, _, occasion in layout},
        key=lambda name: (name.rpartition("/")[0], int(name.rpartition("/")[2])),
    )
    random = np.random.default_rng(seed)
    confirmed = 0
    for draw in range(draws):
        of_unit = dict(zip(units, random.normal(scale=unit_spread, size=len(units)), strict=True))
        of_month: dict[str, float] = {}
        for month in in_order:
            fresh = float(random.normal(scale=month_spread))
            before = of_month.get(month_before(month))
            of_month[month] = (
                fresh if before is None else carry * before + np.sqrt(1.0 - carry**2) * fresh
            )
        own = random.normal(scale=cell_spread, size=len(layout))
        by_farm: dict[str, dict[tuple[str, str], list[float]]] = {}
        for (farm, unit, occasion), extra in zip(layout, own, strict=True):
            value = lead + of_unit[unit] + of_month[occasion] + extra
            cell = (unit, spanning(occasion, months))
            by_farm.setdefault(farm, {}).setdefault(cell, []).append(value)
        reading = CrossedUnitBootstrap(resamples=resamples, seed=seed + draw).read(
            [
                CrossedUnits(
                    group=farm,
                    members=("beside",),
                    cells=tuple(
                        CrossedCell(
                            unit=UnitKey(unit),
                            occasion=occasion,
                            windows=1,
                            sums=(-float(np.mean(values)),),
                        )
                        for (unit, occasion), values in sorted(of_farm.items())
                    ),
                )
                for farm, of_farm in sorted(by_farm.items())
            ]
        )
        confirmed += reading.p_value() < alpha
    return confirmed / draws


def carrying(trees: Floats, conditions: int) -> list[int]:
    """The temperatures a rise is laid into: of the first chunk, those the trees answer enough.

    A temperature's share is of the hours in which any temperature is scored, so a turbine's
    stops do not count against its sensors. The first chunk is what a forecaster answers in one
    call, so every model is read on the same temperatures.
    """
    scored = np.isfinite(trees)
    known = scored[scored.any(axis=1)].mean(axis=0) >= LEAST_HELD
    return [int(t) for t in chunks_of(trees.shape[1], conditions)[0] if known[t]]


def named_stretch(model: str, kind: str) -> int | None:
    """The hours of the stretch a model's name ends in, if it is of the kind.

    Raises:
        ValueError: If the name is of the kind and ends in no number of hours above nought,
            or in more than a segment's: the first segment begins where such a stretch ends.
    """
    prefix = f"{kind}_"
    if not model.startswith(prefix):
        return None
    hours = model.removeprefix(prefix)
    if not hours.isdigit() or not 1 <= int(hours) <= SEGMENT:
        raise ValueError(f"{model} names no stretch of a segment's hours or fewer")
    return int(hours)


@dataclass(frozen=True)
class Answers:
    """Where a model's answers lie.

    Attributes:
        directory: The directory of its ``answers-<farm>-<event>.npz``.
        key: The array of answers in each file, ``[hours, temperatures]``.
        name: The model's name, which a file that says the form it was answered in must say.
        commit: The commit every file must say it was answered at, on a clean tree, with what
            it was answered from; empty in a trial, which takes a file that says neither.
    """

    directory: Path
    key: str
    name: str = ""
    commit: str = ""

    @classmethod
    def named(cls, spec: str, commit: str = "") -> tuple[str, Answers]:
        """A model's name and its answers, from ``NAME=DIR`` or ``NAME=DIR:KEY``.

        The key is what follows the last colon after the directory's last separator.

        Raises:
            ValueError: If the spec names no model or no directory.
        """
        name, _, where = spec.partition("=")
        directory, colon, key = where.rpartition(":")
        if not colon or "/" in key:
            directory, key = where, "answers"
        if not name or not directory or not key:
            raise ValueError(f"{spec} names no model and directory of answers")
        return name, cls(Path(directory), key, name, commit)

    def of(self, label: str, starts: Sequence[int], digests: Sequence[str] = ()) -> Floats:
        """An excerpt's answers.

        ``digests`` are those of what the excerpt's answers may have been answered from.

        Raises:
            ValueError: If the file says it was answered from something else, for other
                segments than the plan's or in another form than the model's name; if a
                forecaster's form, or a model named by a stretch's hours, says no segments; or,
                where a commit is held to, if the file does not say that commit on a clean
                tree, its form and what it was answered from.
        """
        held = np.load(self.directory / f"answers-{label}.npz")
        here = f"{label}: the answers in {self.directory}"
        if self.commit:
            if any(said not in held for said in ("commit", "hourly_sha256", "form")):
                raise ValueError(f"{here} do not say what they were answered from and at")
            if str(held["commit"]) != self.commit or bool(held["dirty"]):
                raise ValueError(f"{here} are of another commit")
        if "hourly_sha256" in held and str(held["hourly_sha256"]) not in digests:
            raise ValueError(f"{here} are of other hours or another table")
        if self.name and "form" in held and str(held["form"]) != self.name:
            raise ValueError(f"{here} are {held['form']}'s, not {self.name}'s")
        # A name that ends in a stretch's hours is of a model that answers segment by segment.
        of_stretch = re.fullmatch(r".+_\d+", self.name) is not None
        framed = self.name.startswith("reference-") or of_stretch or "starts" in held
        if framed and (
            "starts" not in held or [int(start) for start in held["starts"]] != list(starts)
        ):
            raise ValueError(f"{here} are of other segments")
        return np.asarray(held[self.key], dtype=np.float64)


def names_these_rows(
    table: Mapping[str, Any], features: Floats, targets: Floats, held: Bools
) -> bool:
    """Whether a table names the rows a model of the excerpt's stretches is handed here.

    A table of the farm's other turbines names none and is taken; one of the excerpt's own
    stretches must be what ``stretch_rows`` says of its segments and length now, since the
    reading knows the table only by its digest.
    """
    if "rows" not in table:
        return True
    starts = [int(start) for start in table["starts"]]
    _, rows, read = stretch_rows(features, targets, starts, int(table["length"]), held)
    return np.array_equal(table["rows"], rows) and np.array_equal(table["read"], read)


def stopped(hourly: Mapping[str, Any]) -> Bools:
    """Per hour of an excerpt's hours file, whether a stop holds it or the day before it."""
    speed = hourly["context"][:, hourly["targets"].shape[1] + ROTOR_SPEED]
    return holds_stop(stops_of(speed, int(hourly["fitted"])), RECENT)


def year_of(
    trees: Path,
    row: Mapping[str, str],
    siblings: Bools,
    models: Sequence[str],
    answers: Mapping[str, Answers],
    tables: Path | None = None,
) -> Year:
    """A planned excerpt's year with the residuals of the models named.

    Answers that say what they were answered from are held to the hours read here: with the
    excerpt's mask of a sibling's fault hours, as a forecaster's are, or with its table in
    ``tables``, as a tabular model's.

    Every model is read off the hours held by a stop within a day and off a sibling excerpt's
    fault hours alike, and the rises are sized and the temperatures chosen on the hours read.

    Raises:
        ValueError: If a model is neither built here nor named with its answers, or a table
            of the excerpt's own stretches does not name the rows this reading does.
    """
    label = row["label"]
    hours = (trees / f"hourly-{label}.npz").read_bytes()
    beside = [np.asarray(siblings, dtype=np.bool_).tobytes()]
    table = None if tables is None else (tables / f"table-{label}.npz").read_bytes()
    if table is not None:
        beside.append(table)
    digests = [hashlib.sha256(hours + extra).hexdigest() for extra in beside]
    hourly = np.load(io.BytesIO(hours))
    fitted = int(hourly["fitted"])
    targets = np.where(siblings[:, None], np.nan, hourly["targets"])
    held = stopped(hourly)
    if table is not None and not names_these_rows(
        np.load(io.BytesIO(table)), hourly["features"], targets, held
    ):
        raise ValueError(f"{label}: the table in {tables} does not name the rows of its stretches")
    fleet = np.where(
        held[:, None], np.nan, targets - np.load(trees / f"answers-{label}.npz")["fleet"]
    )
    starts = [int(start) for start in row["starts"].split()]
    of_stretch: dict[int, tuple[Floats, Floats]] = {}
    residuals: dict[str, Floats] = {}
    for model in dict.fromkeys([TREES, *models]):
        if model == TREES:
            residual = fleet
        elif model in answers:
            residual = targets - answers[model].of(label, starts, digests)
        elif (length := named_stretch(model, "trees_stretch")) is not None:
            residual = recentred(fleet, starts, length)
        elif (
            length := named_stretch(model, "ridge") or named_stretch(model, "median")
        ) is not None:
            if length not in of_stretch:
                of_stretch[length] = stretch_models(
                    hourly["features"], targets, starts, length, held
                )
            median, ridge = of_stretch[length]
            residual = targets - (ridge if model.startswith("ridge") else median)
        else:
            raise ValueError(f"{model} is neither built here nor named with its answers")
        residuals[model] = np.where(held[:fitted, None], np.nan, residual[:fitted])
    temperatures = carrying(residuals[TREES], len(hourly["conditions"]))
    return Year(
        label=label,
        farm=row["farm"],
        turbine=int(row["turbine"]),
        clock=row["clock"],
        offset=int(row["offset"]),
        starts=tuple(starts),
        temperatures=tuple(temperatures),
        spreads=tuple(
            (scale_of(residuals[TREES][:, t], fitted) or (0.0, np.nan))[1] for t in temperatures
        ),
        residuals=residuals,
    )


def sibling_hours(own: Excerpt, hours: Hours, faults: Sequence[Excerpt]) -> Bools:
    """Per hour, whether the fitted year holds a row of a fault's lead-up in another excerpt.

    A row is the same row when every average it holds is, whatever its stamp: the benchmark's
    excerpts of one turbine overlap, shifted by whole years. A sensor either excerpt holds no
    reading of is left out of the match: the reader keeps none of a sensor that failed for good
    in an excerpt's own fitted year, and two excerpts of a turbine can differ in that.
    """
    kept = ~np.isnan(own.values).all(axis=0)
    matched = np.zeros(len(own.values), dtype=np.bool_)
    for fault in faults:
        both = kept & ~np.isnan(fault.values).all(axis=0)
        if not both.any():
            continue
        inside = {row.tobytes() for row in fault.values[fault.in_event][:, both]}
        matched |= np.asarray(
            [row.tobytes() in inside for row in own.values[:, both]], dtype=np.bool_
        )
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


def sibling_masks(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Each read excerpt's fitted hours that hold a sibling's fault rows, turbine by turbine."""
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


def fleet_table(
    features: Sequence[Floats], targets: Sequence[Floats], rows: int, seed: int, label: str
) -> tuple[Floats, Floats]:
    """The hours of a farm's other turbines a model that never read this one is handed.

    Their fitted hours whose conditions are whole and in which a temperature is scored, each
    once, as two excerpts of a turbine can hold the same year; of those at most ``rows``, the
    ones the seed ranks first for the excerpt, in the order they were read. A row is ranked by
    its place among them, so the draw is that of these excerpts in this order. An hour is the
    same hour whatever a temperature one of the excerpts holds no hour of reads in it: two
    excerpts of a turbine can differ in a sensor that failed for good. Of an hour held twice
    the one with the most temperatures is kept, the one read first among equals, where it
    was read.
    """
    width = features[0].shape[1]
    table = np.column_stack([np.concatenate(features), np.concatenate(targets)])
    held = np.isfinite(table[:, :width]).all(axis=1) & np.isfinite(table[:, width:]).any(axis=1)
    table = table[held]
    compared = np.ones(table.shape[1], dtype=np.bool_)
    for of_excerpt in targets:
        if len(of_excerpt):
            compared[width:] &= ~np.isnan(of_excerpt).all(axis=0)
    # Rows alike to the last bit, a missing temperature for a missing one.
    keys = np.ascontiguousarray(table[:, compared])
    as_bytes = keys.view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()
    fullest = np.argsort(-np.isfinite(table[:, width:]).sum(axis=1), kind="stable")
    table = table[np.sort(fullest[np.unique(as_bytes[fullest], return_index=True)[1]])]
    if len(table) > rows:
        ranked = sorted(range(len(table)), key=lambda at: seeded_rank(seed, "table", label, at))
        table = table[np.sort(ranked[:rows])]
    return table[:, :width], table[:, width:]


def write_tables(
    rows: Sequence[Mapping[str, str]],
    others: Mapping[str, Sequence[str]],
    hourly: Path,
    out: Path,
    *,
    most: int = TABLE_ROWS,
    seed: int = 1,
) -> None:
    """Each planned excerpt's table: fitted hours of the excerpts named for it, and how drawn.

    ``others`` names, per planned excerpt, the excerpts of its farm's other turbines.
    """
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        label = row["label"]
        held = [np.load(hourly / f"hourly-{other}.npz") for other in others[label]]
        features, values = fleet_table(
            [other["features"][: int(other["fitted"])] for other in held],
            [other["targets"][: int(other["fitted"])] for other in held],
            most,
            seed,
            label,
        )
        np.savez_compressed(
            out / f"table-{label}.npz", features=features, values=values, rows=most, seed=seed
        )
        print(f"{label}: {len(features)} rows of {len(held)} excerpts", flush=True)


def write_stretches(
    rows: Sequence[Mapping[str, str]],
    siblings: Mapping[str, Bools],
    hourly: Path,
    out: Path,
    length: int,
) -> None:
    """Each planned excerpt's table of its own stretches: what a model of a stretch is handed.

    ``table-<label>.npz`` holds the stretch's ``length``, the segments' ``starts``, and per
    segment the stretch's hours a model is fitted on (``rows``, ``[segments, length,
    temperatures]``) and the segment's hours it answers (``read``), as ``stretch_rows`` names
    them, an hour holding a sibling excerpt's fault handed as missing.

    Raises:
        ValueError: If the stretch is longer than a segment: the first segment begins where
            such a stretch ends.
    """
    if not 1 <= length <= SEGMENT:
        raise ValueError(f"a stretch is of a segment's {SEGMENT} hours or fewer, not {length}")
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        label = row["label"]
        held = np.load(hourly / f"hourly-{label}.npz")
        starts = [int(start) for start in row["starts"].split()]
        targets = np.where(np.asarray(siblings[label])[:, None], np.nan, held["targets"])
        _, handed, read = stretch_rows(held["features"], targets, starts, length, stopped(held))
        np.savez_compressed(
            out / f"table-{label}.npz",
            length=length,
            starts=np.asarray(starts, dtype=np.int64),
            rows=handed,
            read=read,
        )
        counts = handed.sum(axis=1)
        print(
            f"{label}: {int((counts > 0).sum())} fits of {length} hours, "
            f"{int(counts[counts > 0].min()) if counts.any() else 0} rows at the least",
            flush=True,
        )


def stretched(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Each planned excerpt's table of the stretches before its segments."""
    write_stretches(
        planned_rows(arguments.plan),
        np.load(arguments.trees / "siblings.npz"),
        arguments.trees,
        arguments.out,
        arguments.length,
    )


def tabled(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads the benchmark
    """Each planned excerpt's table of the farm's other turbines."""
    plan = planned_rows(arguments.plan)
    events = {f"{event.farm}-{event.event}": event for event in read_events(arguments.root)}
    others = {
        row["label"]: [
            f"{other.farm}-{other.event}"
            for other in others_of(events[row["label"]], list(events.values()))
        ]
        for row in plan
    }
    write_tables(
        plan, others, arguments.trees, arguments.out, most=arguments.rows, seed=arguments.seed
    )


def planned(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads the benchmark
    """The excerpts labelled without a fault, each on the clock of its weather."""
    quiet = [event for event in read_events(arguments.root) if event.ranked and not event.anomaly]
    events = {f"{event.farm}-{event.event}": event for event in quiet}
    hours = {label: np.load(arguments.trees / f"hourly-{label}.npz") for label in events}
    winds = {label: held["context"][:, held["targets"].shape[1]] for label, held in hours.items()}
    placed = calendars_of(winds, {label: event.farm for label, event in events.items()})
    clocks = clocks_of(placed, winds)
    rows: list[dict[str, object]] = []
    for label, event in events.items():
        clock, offset = clocks[label]
        fitted = int(hours[label]["fitted"])
        rows.append(
            {
                "label": label,
                "farm": event.farm,
                "turbine": event.turbine,
                "clock": clock,
                "offset": offset,
                "fitted": fitted,
                "starts": " ".join(
                    str(start) for start in segment_starts(offset, fitted, first=STRETCH_FIRST)
                ),
            }
        )
    for clock in sorted({clock for clock, _ in clocks.values()}):
        held = [label for label, (other, _) in clocks.items() if other == clock]
        calendars = {placed[label][:2] for label in held}
        print(f"{clock}: {len(held)} excerpts of {len(calendars)} calendars")
    arguments.out.mkdir(parents=True, exist_ok=True)
    written(arguments.out / "years.csv", rows)


def turn_row(turn: Turn, model: str, control: str, *, judged: bool) -> dict[str, object]:
    """A turn as it is written: with its lifts only where the models are judged."""
    row: dict[str, object] = {
        "model": model,
        "control": control,
        "label": turn.label,
        "unit": turn.unit,
        "occasion": turn.occasion,
        "temperature": turn.temperature,
        "start": turn.start,
    }
    for name, of in (("model", model), ("control", control), ("trees", TREES)):
        if judged:
            row[f"{name}_lift"] = round(turn.lifts[of], 4)
        for at, days in enumerate(DAYS):
            row[f"{name}_null_{days}"] = round(turn.nulls[of][at], 4)
            row[f"{name}_ceiling_{days}"] = round(turn.ceilings[of][at], 4)
    return row


# Everything a reading writes: one that is refused leaves nothing of an earlier one behind.
WRITTEN = ("inputs.csv", "turns.csv", "checks.csv", "readings.csv", "floor.csv", "power.csv")


def laid_out(
    arguments: argparse.Namespace,
    plan: Sequence[Mapping[str, str]],
    pairs: Sequence[tuple[str, str]],
    answers: Mapping[str, Answers],
) -> tuple[dict[tuple[str, str], list[Turn]], list[dict[str, object]]]:  # pragma: no cover
    """Each pair's turns beside the trees, and what must hold of them all before any is judged."""
    siblings = dict(np.load(arguments.trees / "siblings.npz"))
    models = sorted({model for pair in pairs for model in pair})
    years = [
        year_of(arguments.trees, row, siblings[row["label"]], models, answers, arguments.tables)
        for row in plan
    ]
    alone: dict[str, int] = {}
    for year in years:
        alone[year.farm] = alone.get(year.farm, 0) + len(turns_of(year, (TREES,)))
    turns = {
        (model, control): [t for year in years for t in turns_of(year, (model, control, TREES))]
        for model, control in pairs
    }
    bands = dict(error_band(spec) for spec in arguments.error)
    if unknown := set(bands) - {model for model, _ in pairs}:
        raise SystemExit(f"an error band names {sorted(unknown)[0]}, which is not read")
    checks = [
        check
        for pair, own in turns.items()
        for check in (*gates(own, *pair, alone), *error_checks(years, *pair, bands.get(pair[0])))
    ]
    return turns, checks


def error_band(spec: str) -> tuple[str, tuple[float, float]]:
    """A model's name and the band its error beside the trees is held to, from ``NAME=LOW:HIGH``.

    Raises:
        SystemExit: If the band is not two numbers in order.
    """
    name, _, band = spec.partition("=")
    low, _, high = band.partition(":")
    try:
        ends = float(low), float(high)
    except ValueError:
        raise SystemExit(f"{spec} names no band of an error: MODEL=LOW:HIGH") from None
    if not name or not ends[0] < ends[1]:
        raise SystemExit(f"{spec} names no band of an error: MODEL=LOW:HIGH")
    return name, ends


def read_turns(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Each model named read beside its control and the trees, and the floor over the family."""
    pairs = []
    for pair in arguments.compare:
        model, colon, control = pair.partition(":")
        if not model or not colon or not control or ":" in control or model == control:
            raise SystemExit(f"{pair} names no model and control")
        pairs.append((model, control))
    answers = dict(Answers.named(spec, arguments.commit) for spec in arguments.answers)
    if TREES in answers:
        raise SystemExit(f"{TREES} are the trees: their answers lie with --trees")
    for name in answers:
        if re.fullmatch(r"(ridge|median|trees_stretch)_\d+", name):
            raise SystemExit(f"{name} is built by the reading: answers bear another name")
    for model, control in pairs:
        if model.startswith("reference-"):
            try:
                stretch = Reference.named(model).length
            except ValueError as error:
                raise SystemExit(str(error)) from error
            if control != f"ridge_{stretch}":
                raise SystemExit(
                    f"{model} is read beside ridge_{stretch}, the ridge of its stretch"
                )
    commit, dirty = clean_source(arguments.trial)
    arguments.out.mkdir(parents=True, exist_ok=True)
    for name in WRITTEN:
        (arguments.out / name).unlink(missing_ok=True)
    plan = planned_rows(arguments.plan)
    of_trees = hashlib.sha256()
    for row in plan:
        for kind in ("hourly", "answers"):
            of_trees.update((arguments.trees / f"{kind}-{row['label']}.npz").read_bytes())
    written(
        arguments.out / "inputs.csv",
        [
            {"input": "read at", "value": commit + (" with changes" if dirty else "")},
            {"input": "answers held to", "value": arguments.commit or "none: a trial"},
            {"input": "compare", "value": " ".join(arguments.compare)},
            {"input": "answers", "value": " ".join(arguments.answers)},
            {"input": "tables", "value": str(arguments.tables or "")},
            {"input": "error bands", "value": " ".join(arguments.error)},
            {"input": "the trees' hours and answers", "value": of_trees.hexdigest()},
        ]
        + [
            {"input": path.name, "value": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in (arguments.plan / "years.csv", arguments.trees / "siblings.npz")
        ],
    )
    turns, checks = laid_out(arguments, plan, pairs, answers)
    failed = [check for check in checks if not check["passed"]]
    written(
        arguments.out / "turns.csv",
        [
            turn_row(t, *pair, judged=not failed and not arguments.trial)
            for pair, own in turns.items()
            for t in own
        ],
    )
    written(arguments.out / "checks.csv", checks)
    if arguments.trial:
        print(f"a trial: {len(checks) - len(failed)} of {len(checks)} checks hold", flush=True)
        return
    if failed:
        # Nothing that judges is computed or left behind: the layout is mended and read again.
        raise SystemExit(
            f"{len(failed)} checks fail, the first: {failed[0]['model']}: "
            f"{failed[0]['check']} ({failed[0]['farm']} {failed[0]['days']}); nothing is judged"
        )
    candidates = [
        Candidate.read(own, *pair, resamples=arguments.resamples) for pair, own in turns.items()
    ]
    readings: list[dict[str, object]] = []
    power: list[dict[str, object]] = []
    # The level a claim is simulated at: the family's, shared evenly by the models read here.
    level = ALPHA / len(candidates)
    for candidate, own in zip(candidates, turns.values(), strict=True):
        claims = (
            ("detects", candidate.detects),
            ("leads", candidate.leads),
            ("trees", candidate.trees),
            ("detects", candidate.detects_by_half_years),
            ("leads", candidate.leads_by_half_years),
        )
        readings += [{"claim": claim, "without": ""} | read.row() for claim, read in claims]
        for farm in sorted({turn.farm for turn in own}):
            rest = [turn for turn in own if turn.farm != farm]
            if len({turn.unit for turn in rest}) < 2:
                continue
            without = compared(
                rest, candidate.model, candidate.control, resamples=arguments.resamples
            )
            readings.append({"claim": "leads", "without": farm} | without.row())
        low, high = candidate.leads.edges()
        firm, _ = candidate.leads_by_half_years.edges()
        print(
            f"{candidate.model} beside {candidate.control}: lead {candidate.leads.lead:.3f} "
            f"[{low:.3f}; {high:.3f}], from {firm:.3f} by half-years, "
            f"beside the trees {candidate.trees.lead:.3f}",
            flush=True,
        )
        for claim, read in claims[:2] if arguments.power else ():
            groups = crossed(own, read.model, read.beside, read.share)
            spreads = spreads_of(groups)
            simulated = [(planted, 0.0) for planted in PLANTED] + [(0.0, c) for c in CARRIES]
            for (planted, carry), months in itertools.product(simulated, (1, HALF_YEAR)):
                power.append(
                    {
                        "claim": claim,
                        "model": read.model,
                        "beside": read.beside,
                        "unit_spread": round(spreads[0], 4),
                        "month_spread": round(spreads[1], 4),
                        "cell_spread": round(spreads[2], 4),
                        "months_carry": carry,
                        "occasion_months": months,
                        "level": round(level, 5),
                        "planted": planted,
                        "confirmed": confirmed_share(
                            groups,
                            spreads,
                            planted,
                            carry=carry,
                            months=months,
                            alpha=level,
                            draws=arguments.power,
                        ),
                    }
                )
    written(arguments.out / "readings.csv", readings)
    written(
        arguments.out / "floor.csv",
        [
            {
                "model": candidate.model,
                "control": candidate.control,
                "passes": passes,
                "holds_by_half_years": holds,
                "may_lead_the_trees": candidate.may_lead_the_trees,
            }
            for candidate, passes, holds in zip(
                candidates,
                floor_passed(candidates),
                floor_passed(candidates, half_years=True),
                strict=True,
            )
        ],
    )
    if power:
        written(arguments.out / "power.csv", power)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads files
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("siblings", "plan", "tables", "stretches", "read"):
        command = commands.add_parser(name)
        command.add_argument("--trees", type=Path, required=True)
        if name not in ("read", "stretches"):
            command.add_argument("--root", type=Path, required=True)
        if name != "siblings":
            command.add_argument("--out", type=Path, required=True)
    tables = commands.choices["tables"]
    tables.add_argument("--plan", type=Path, required=True)
    tables.add_argument("--rows", type=int, default=TABLE_ROWS)
    tables.add_argument("--seed", type=int, default=1)
    stretches = commands.choices["stretches"]
    stretches.add_argument("--plan", type=Path, required=True)
    stretches.add_argument("--length", type=int, required=True, metavar="HOURS")
    read = commands.choices["read"]
    read.add_argument("--plan", type=Path, required=True)
    read.add_argument("--compare", nargs="+", required=True, metavar="MODEL:CONTROL")
    read.add_argument("--answers", nargs="*", default=[], metavar="NAME=DIR[:KEY]")
    read.add_argument(
        "--tables", type=Path, help="a tabular model's tables, to hold its answers to"
    )
    source = read.add_mutually_exclusive_group(required=True)
    source.add_argument("--commit", default="", help="the declaration's")
    source.add_argument("--trial", action="store_true", help="the checks alone, nothing judged")
    read.add_argument("--resamples", type=int, default=RESAMPLES)
    read.add_argument("--power", type=int, default=0, metavar="DRAWS")
    read.add_argument(
        "--error",
        action="append",
        default=[],
        metavar="MODEL=LOW:HIGH",
        help="the band a model's error beside the trees is held to",
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "read" and not arguments.trial and not arguments.commit:
        parser.error("a reading that judges needs the declaration's --commit")
    commands_by_name = {
        "siblings": sibling_masks,
        "plan": planned,
        "tables": tabled,
        "stretches": stretched,
        "read": read_turns,
    }
    commands_by_name[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
