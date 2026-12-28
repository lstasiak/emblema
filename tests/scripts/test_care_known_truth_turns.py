"""A known truth with every month in its turn: the clock, the segments and the statistic."""

import csv
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from emblema.evaluation.domain.identifiers import UnitKey
from emblema.evaluation.domain.statistics.crossed_unit_reading import CrossedUnitReading
from emblema.evaluation.domain.statistics.crossed_units import CrossedCell, CrossedUnits
from scripts import care_known_truth_turns as turns
from scripts.care_chronos2_answers import GAP, RECENT, SEGMENT, Frame, stretch_end
from scripts.care_detection_reading import SETTLING, Reading, settled, unusualness
from scripts.care_excerpts import Event, Hours
from scripts.care_known_truth_turns import (
    DAYS,
    FLOOR_SHARE,
    HALF_YEAR,
    PLACES,
    SIZES,
    STRETCH_FIRST,
    TREES,
    Answers,
    Candidate,
    Compared,
    Turn,
    Year,
    agreement,
    block_levels,
    by_length,
    calendar_offsets,
    calendars_of,
    carrying,
    clocks_of,
    compared,
    confirmed_share,
    crossed,
    error_band,
    error_checks,
    faults_beside,
    fleet_table,
    floor_passed,
    gates,
    lag_between,
    lift_of,
    main,
    named_stretch,
    over_turbines,
    recentred,
    segment_starts,
    shared,
    shift_between,
    sibling_hours,
    spreads_of,
    stretch_models,
    stretch_rows,
    turn_statistics,
    turns_of,
    write_stretches,
    write_tables,
    year_of,
)
from scripts.care_normal_behaviour_scores import ridge_fit, scale_of
from scripts.care_tabular_answers import write_answers
from tests.scripts.test_care_excerpts import excerpt

YEAR = 8760
WEEK = 7 * 24


def weather(hours: int, seed: int = 0) -> NDArray[np.float64]:
    """A wind that returns to its level within days: no stretch of it is like another."""
    wind = np.empty(hours)
    level = 0.0
    for hour, gust in enumerate(np.random.default_rng(seed).normal(size=hours)):
        level = 0.97 * level + gust
        wind[hour] = level
    return wind


def residual(seed: int = 1, hours: int = YEAR) -> NDArray[np.float64]:
    """A model's residual that stays where it is: noise about nought, unread in stops."""
    values = np.random.default_rng(seed).normal(size=hours)
    for stop in range(200, hours, 700):
        values[stop : stop + 30] = np.nan
    return values


def place_of(days: int, back: int) -> int:
    return PLACES.index((days, back))


def test_the_instruments_settings_are_the_ones_declared() -> None:
    assert (SEGMENT, DAYS, SIZES) == (720, (7, 15, 30), (1.0, 2.0, 4.0))
    assert (turns.STRIDE, turns.LEAST_BESIDE) == (12, 1.0)
    assert (turns.LEAST_AGREEMENT, turns.LEAST_SHARED) == (0.8, 1000)
    assert (turns.FLOOR_SHARE, turns.CEILING, turns.ALPHA) == (0.5, 0.95, 0.025)
    assert (turns.LEAST_READ, turns.NULL_APART, turns.LEAST_HELD) == (0.5, 0.1, 0.9)
    assert (turns.TABLE_ROWS, turns.RESAMPLES) == (10_000, 10_000)
    assert (turns.PLANTED, turns.CARRIES) == ((0.0, 0.03, 0.05, 0.1), (0.6, 0.8))
    assert HALF_YEAR == 6
    # A week is laid at four places of a segment, a fortnight at two, a month at one.
    assert PLACES == ((7, 0), (7, 1), (7, 2), (7, 3), (15, 0), (15, 1), (30, 0))


def test_two_series_agree_at_the_lag_one_begins_after_the_other() -> None:
    wind = weather(12_000)
    first, second = wind[:9000], wind[2500:11_000]

    for one, other, lag in ((first, second, 2500), (second, first, -2500)):
        agreed, hours = agreement(one, other, lag)
        assert agreed == pytest.approx(1.0)
        assert hours == 6500
    assert abs(agreement(first, second, 2400)[0]) < 0.99
    assert agreement(first, second, 8999) == (0.0, 0)
    assert agreement(np.ones(100), wind[:100], 0) == (0.0, 100)


def test_the_lag_between_two_excerpts_is_found_through_missing_hours_and_noise() -> None:
    wind = weather(14_000)
    draws = np.random.default_rng(3)
    first = wind[:9000] + draws.normal(scale=0.5, size=9000)
    second = wind[3100:12_000] + draws.normal(scale=0.5, size=8900)
    second[draws.random(8900) < 0.2] = np.nan

    found = lag_between(first, second)
    back = lag_between(second, first)

    assert found is not None
    assert back is not None
    assert (found[0], back[0]) == (3100, -3100)
    assert found[1] > 0.9


def test_a_lag_longer_than_the_shorter_excerpt_is_found_on_either_side() -> None:
    wind = weather(9000)
    short, long = wind[5000:8000], wind

    found = lag_between(short, long)
    back = lag_between(long, short)

    assert found is not None
    assert back is not None
    assert (found[0], back[0]) == (-5000, 5000)


@pytest.mark.parametrize("stuck", [1200, 1600, 2400])
@pytest.mark.parametrize("level", [0.0, 7.5])
def test_a_stretch_that_does_not_vary_hides_no_lag(stuck: int, level: float) -> None:
    wind = weather(14_000)
    first, second = wind[:9000].copy(), wind[3100:12_000].copy()
    # A sensor stuck over the first hours of one and the last of the other: at some lags only
    # those hours are shared, and the sums over them are round-off, at nought of either sign.
    first[:stuck] = level
    second[-stuck:] = level

    found = lag_between(first, second)

    assert found is not None
    assert found[0] == 3100


def test_excerpts_that_share_no_weather_or_too_few_hours_have_no_lag() -> None:
    wind = weather(20_000)

    assert lag_between(weather(9000, seed=1), weather(9000, seed=2)) is None
    # They share 500 hours: fewer than a lag is trusted on.
    assert lag_between(wind[:9000], wind[8500:17_000]) is None


def test_winds_that_agree_less_than_four_fifths_are_not_one_calendar() -> None:
    wind = weather(12_000)
    draws = np.random.default_rng(5)
    first = wind[:9000]

    # The wind's own spread is about 4.1: noise of 2.2 leaves an agreement near 0.88, of 4.0
    # one near 0.72.
    near = lag_between(first, wind[2000:11_000] + draws.normal(scale=2.2, size=9000))
    far = lag_between(first, wind[2000:11_000] + draws.normal(scale=4.0, size=9000))

    assert near is not None
    assert near[0] == 2000
    assert 0.8 < near[1] < 0.95
    assert far is None


def test_a_farms_excerpts_lie_on_the_calendar_their_winds_agree_on() -> None:
    wind = weather(30_000)
    winds = {
        "A-1": wind[5000:14_000],
        "A-2": wind[:9000],
        "A-3": wind[13_500:22_000],
        "A-4": weather(9000, seed=9),
        "A-5": wind[9000:18_000],
    }

    placed = calendar_offsets(winds)

    assert placed["A-1"] == (0, 0)
    assert placed["A-2"] == (0, -5000)
    assert placed["A-5"] == (0, 4000)
    # A-3 shares 500 hours with A-1, too few, and is placed through A-5.
    assert placed["A-3"] == (0, 8500)
    assert placed["A-4"] == (1, 0)
    assert calendar_offsets({}) == {}
    assert calendar_offsets({"A-4": winds["A-4"]}) == {"A-4": (0, 0)}


def test_excerpts_two_paths_place_differently_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    apart = {(1.0, 2.0): 100, (2.0, 3.0): 100, (1.0, 3.0): 250}

    def lag(first: NDArray[np.float64], second: NDArray[np.float64]) -> tuple[int, float]:
        return apart[(float(first[0]), float(second[0]))], 0.9

    monkeypatch.setattr(turns, "lag_between", lag)

    with pytest.raises(ValueError, match=r"hours apart by their winds, \d+ by the excerpts"):
        calendar_offsets({"A-1": np.ones(1), "A-2": np.full(1, 2.0), "A-3": np.full(1, 3.0)})


def test_two_calendars_lie_apart_by_their_excerpts_commonest_lag() -> None:
    assert shift_between([-17_375, -17_375, -17_374]) == -17_375
    # Of the commonest lags the one nearest nought, whichever way the calendars are named.
    assert shift_between([-340, -339]) == -339
    assert shift_between([339, 340]) == 339
    assert shift_between([6186]) == 6186


def test_excerpts_that_place_two_calendars_hours_apart_are_refused() -> None:
    with pytest.raises(ValueError, match="6186 hours apart by most of their excerpts and 6188"):
        shift_between([6186, 6186, 6188])


def placed_on_calendars(winds: dict[str, NDArray[np.float64]]) -> dict[str, tuple[str, int, int]]:
    """Each excerpt's farm, calendar and hour, a farm named by the first letter of its excerpts."""
    return calendars_of(winds, {name: name[0] for name in winds})


def test_two_farms_in_one_weather_lie_on_one_clock_and_a_farm_apart_on_its_own() -> None:
    wind = weather(40_000)
    winds = {
        "A-1": weather(9000, seed=7),
        "B-1": wind[10_000:19_000],
        "B-2": wind[14_000:23_000],
        # The third farm's excerpts lie in two stretches that share no hour with each other.
        "C-1": wind[2000:11_000],
        "C-2": wind[3000:12_000],
        "C-3": wind[21_500:30_500],
    }
    placed = placed_on_calendars(winds)
    assert {placed[name][1] for name in ("C-1", "C-2", "C-3")} == {0, 1}

    clocks = clocks_of(placed, winds)

    assert clocks["A-1"] == ("A/0", 0)
    # The clock is counted from the first farm on it, whose excerpts keep their hours.
    assert clocks["B-1"] == ("B+C/0", 0)
    assert clocks["B-2"] == ("B+C/0", 4000)
    assert clocks["C-1"] == ("B+C/0", -8000)
    assert clocks["C-2"] == ("B+C/0", -7000)
    assert clocks["C-3"] == ("B+C/0", 11_500)
    # On one clock the excerpts' segments are cut on one grid of months.
    grids = {(offset + segment_starts(offset, 9000)[0]) % SEGMENT for _, offset in clocks.values()}
    assert grids == {0}


def test_a_farm_whose_calendars_no_other_farm_links_keeps_them_as_clocks_of_its_own() -> None:
    winds = {
        "A-1": weather(9000, seed=1),
        "A-2": weather(9000, seed=2),
        "B-1": weather(9000, seed=3),
    }

    clocks = clocks_of(placed_on_calendars(winds), winds)

    assert clocks == {"A-1": ("A/0", 0), "A-2": ("A/1", 0), "B-1": ("B/0", 0)}


def test_farms_placed_an_hour_apart_by_some_excerpts_share_a_clock_and_further_do_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placed = {"B-1": ("B", 0, 0), "B-2": ("B", 0, 100), "C-1": ("C", 0, 0), "C-2": ("C", 0, 50)}
    winds = {name: np.full(1, float(at)) for at, name in enumerate(placed)}
    # The second farm's calendar begins 300 hours into the first's by three pairs, 301 by one.
    lags = {(0.0, 2.0): 300, (0.0, 3.0): 350, (1.0, 2.0): 200, (1.0, 3.0): 251}

    def lag(first: NDArray[np.float64], second: NDArray[np.float64]) -> tuple[int, float]:
        return lags[(float(first[0]), float(second[0]))], 0.95

    monkeypatch.setattr(turns, "lag_between", lag)

    assert clocks_of(placed, winds)["C-1"] == ("B+C/0", 300)
    assert clocks_of(placed, winds)["C-2"] == ("B+C/0", 350)
    lags[(1.0, 3.0)] = 255
    with pytest.raises(ValueError, match="300 hours apart by most of their excerpts and 305"):
        clocks_of(placed, winds)


def test_farms_whose_calendars_two_paths_place_hours_apart_share_no_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placed = {"A-1": ("A", 0, 0), "B-1": ("B", 0, 0), "C-1": ("C", 0, 0)}
    winds = {name: np.full(1, float(at)) for at, name in enumerate(placed)}
    lags = {(0.0, 1.0): 100, (1.0, 2.0): 100, (0.0, 2.0): 201}

    def lag(first: NDArray[np.float64], second: NDArray[np.float64]) -> tuple[int, float]:
        return lags[(float(first[0]), float(second[0]))], 0.95

    monkeypatch.setattr(turns, "lag_between", lag)

    # An hour apart is the tolerance, and the calendar keeps the hour it was reached with first.
    assert clocks_of(placed, winds) == {
        "A-1": ("A+B+C/0", 0),
        "B-1": ("A+B+C/0", 100),
        "C-1": ("A+B+C/0", 201),
    }
    lags[(0.0, 2.0)] = 203
    with pytest.raises(ValueError, match="calendar 0 of farm C begins 100 hours after calendar 0"):
        clocks_of(placed, winds)


def test_the_segments_are_the_clocks_whole_months_inside_the_hours_read() -> None:
    assert segment_starts(0, YEAR) == list(range(0, YEAR - SEGMENT + 1, SEGMENT))
    # An excerpt begun 100 hours into a month of the clock: its months begin 620 hours in.
    assert segment_starts(100, YEAR)[:2] == [620, 1340]
    assert segment_starts(-100, YEAR)[0] == 100
    assert segment_starts(100, YEAR)[-1] + SEGMENT <= YEAR
    # A stretch of 888 hours lies before the first segment read.
    assert segment_starts(100, YEAR, first=888)[0] == 1340
    assert segment_starts(0, SEGMENT - 1) == []
    # A year of a whole number of segments holds its last one.
    assert segment_starts(0, 2 * SEGMENT) == [0, SEGMENT]


@pytest.mark.parametrize("at", [0, 3, 11])
def test_a_segment_in_its_turn_is_read_as_the_reading_reads_an_event_after_the_year(
    at: int,
) -> None:
    values = residual()
    spread = 0.2
    start = segment_starts(0, YEAR)[at]
    end = start + SEGMENT

    nulls, risen = turn_statistics(values, [start], spread, stride=1)

    outside = np.ones(YEAR, dtype=np.bool_)
    outside[start:end] = False
    centre, deviation = scale_of(np.where(outside, values, np.nan), YEAR) or (0.0, 1.0)
    far = settled(np.abs(values - centre) / deviation, SETTLING)
    for place, (days, back) in enumerate(PLACES):
        length = days * 24
        last = end - back * length
        rest = np.concatenate([far[:start], np.full(length, np.nan), far[end:]])
        block = far[last - length : last]

        def read(scores: NDArray[np.float64]) -> float | None:
            return unusualness(
                np.concatenate([rest, scores]),  # noqa: B023 - read within the pass
                fitted=len(rest),  # noqa: B023
                first=len(rest),  # noqa: B023
                last=len(rest) + length - 1,  # noqa: B023
                reading=Reading.LEVEL,
            )

        assert nulls[0, place] == read(block)
        for z, size in enumerate(SIZES):
            grown = size * spread * np.arange(1, length + 1) / length
            lifted = np.abs(values[last - length : last] + grown - centre) / deviation
            assert risen[0, place, z] == read(np.where(np.isnan(block), np.nan, lifted))
    # The rises are small enough to be read inside the scale, not all beyond every block.
    assert (risen < 1.0).mean() > 0.9
    assert (risen != nulls[:, :, None]).all()


def test_a_tie_with_a_block_of_the_year_reads_as_no_higher() -> None:
    # Every hour lies as far from the centre as every other: all the levels tie.
    values = np.where(np.arange(YEAR) % 2 == 0, 1.0, -1.0)
    starts = segment_starts(0, YEAR)

    nulls, risen = turn_statistics(values, starts, 0.0)

    assert (nulls == 0.0).all()
    # A rise of no size leaves the tie, and reads no higher either.
    assert (risen == 0.0).all()
    values[starts[4] : starts[4] + SEGMENT] *= 3.0
    nulls, _ = turn_statistics(values, starts, 1.0)
    assert (nulls[4] == 1.0).all()
    assert (np.delete(nulls, 4, axis=0) == 0.0).all()


def test_a_place_is_read_on_its_own_hours_beside_the_year_outside_its_segment() -> None:
    values = residual()
    start = segment_starts(0, YEAR)[5]
    plain_nulls, plain_risen = turn_statistics(values, [start], 0.2)
    moved = values.copy()
    # The segment's first fortnight, far above anything else in the year.
    moved[start : start + 15 * 24] += 50.0

    nulls, risen = turn_statistics(moved, [start], 0.2)

    later = [place_of(7, 0), place_of(7, 1), place_of(15, 0)]
    earlier = [place_of(7, 2), place_of(7, 3), place_of(15, 1), place_of(30, 0)]
    # The later places hold none of the moved hours, and neither the scale nor the blocks they
    # are read beside take anything from the segment.
    assert np.array_equal(nulls[0, later], plain_nulls[0, later])
    assert np.array_equal(risen[0, later], plain_risen[0, later])
    assert (nulls[0, [place_of(7, 2), place_of(7, 3), place_of(15, 1)]] == 1.0).all()
    assert (nulls[0, earlier] != plain_nulls[0, earlier]).all()


def test_a_residual_that_stays_where_it_is_reads_a_half_and_a_larger_rise_higher() -> None:
    nulls_of, lifts = [], []
    for seed in range(8):
        nulls, risen = turn_statistics(residual(seed), segment_starts(0, YEAR), 0.2)
        nulls_of.append(nulls)
        lifts.append(risen - nulls[:, :, None])
    every = np.concatenate(nulls_of)
    lift = np.concatenate(lifts).mean(axis=(0, 1))

    assert np.isfinite(every).all()
    assert every.mean() == pytest.approx(0.5, abs=0.03)
    assert 0.02 < lift[0] < lift[1] < lift[2] < 0.5


def test_a_level_that_jumps_between_segments_hides_a_rise_a_steady_one_shows() -> None:
    steady = residual(5)
    jumping = steady.copy()
    draws = np.random.default_rng(7)
    for start in range(0, YEAR, SEGMENT):
        jumping[start : start + SEGMENT] += draws.normal(scale=3.0)
    starts = segment_starts(0, YEAR)

    def lift(values: NDArray[np.float64]) -> float:
        return float(np.nanmean(lift_of(*turn_statistics(values, starts, 1.0))))

    assert lift(jumping) < lift(steady) - 0.1


def test_a_rise_is_read_only_beside_blocks_that_cover_its_length_often_enough() -> None:
    values = residual(hours=SEGMENT * 3)
    starts = segment_starts(0, len(values))
    month, week = place_of(30, 0), place_of(7, 0)

    nulls, _ = turn_statistics(values, starts, 1.0)
    strict, strict_risen = turn_statistics(values, starts, 1.0, least_beside=3.0)

    # Two months on end lie beside the first month and the last: its own length once over, not
    # three times. Beside the middle one they lie apart, and too few blocks are whole.
    assert np.isfinite(nulls[[0, 2], month]).all()
    assert np.isnan(nulls[1, month])
    assert np.isnan(strict[:, month]).all()
    assert np.isnan(strict_risen[:, month]).all()
    assert np.isfinite(strict[:, week]).all()
    # 1,440 hours on end hold 61 blocks of a month twelve hours apart, and those that reach
    # under half way into the gap count too: between 1.4 and 1.5 times a month in all.
    barely = turn_statistics(values, starts, 1.0, least_beside=1.4)[0]
    short = turn_statistics(values, starts, 1.0, least_beside=1.5)[0]
    assert np.isfinite(barely[[0, 2], month]).all()
    assert np.isnan(short[:, month]).all()


def test_a_segment_with_no_settled_hour_is_not_read_and_one_outside_the_hours_is_refused() -> None:
    unread = residual()
    unread[SEGMENT : 2 * SEGMENT] = np.nan

    nulls, _ = turn_statistics(unread, segment_starts(0, YEAR), 1.0)

    assert np.isnan(nulls[1]).all()
    assert np.isfinite(nulls[0]).all()
    for start in (-100, YEAR - SEGMENT + 1):
        with pytest.raises(ValueError, match="does not lie in 8760"):
            turn_statistics(unread, [start], 1.0)


def test_the_years_blocks_are_read_at_the_hours_the_event_holds_a_median() -> None:
    medians = np.arange(40, dtype=np.float64)
    medians[5:9] = np.nan
    held = np.asarray([0, 2, 4], dtype=np.int64)

    every = block_levels(medians, 6, held, stride=1)

    # Of the 35 blocks, the four that hold a median at one of the three hours are left out.
    assert len(every) == 31
    # The first holds all three, the second two of them: the middle of what is present.
    assert every[:2].tolist() == [2.0, 2.0]
    assert len(block_levels(medians, 6, held, stride=2)) == 16
    # A year as long as a block holds one; a shorter one, or an event with no median, none.
    assert len(block_levels(medians[:6], 6, held, stride=1)) == 1
    assert len(block_levels(medians[:5], 6, held)) == 0
    assert len(block_levels(medians, 6, np.empty(0, dtype=np.int64))) == 0


def test_models_are_compared_on_the_hours_all_of_them_answer() -> None:
    one = np.asarray([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])
    other = np.asarray([[6.0, 7.0], [np.nan, 8.0], [9.0, 10.0]])

    first, second = shared([one, other])

    held = np.asarray([[True, False], [False, True], [True, True]])
    assert np.array_equal(np.isfinite(first), held)
    assert np.array_equal(np.isfinite(second), held)
    assert first[2].tolist() == [4.0, 5.0]
    assert second[0, 0] == 6.0
    with pytest.raises(ValueError, match="one shape"):
        shared([one, other[:2]])
    with pytest.raises(ValueError, match="one shape"):
        shared([])


def test_a_segments_lift_is_the_mean_over_its_lengths_of_each_lengths_mean() -> None:
    nulls = np.full((3, len(PLACES)), 0.5)
    risen = np.full((3, len(PLACES), len(SIZES)), 0.5)
    # The weeks lifted by 0.1 at every place and size, the month by 0.4, the fortnights not.
    risen[:, : place_of(15, 0)] += 0.1
    risen[:, place_of(30, 0)] += 0.4
    # The second segment's month is not read, the third segment not at all.
    nulls[1, place_of(30, 0)] = np.nan
    nulls[2] = np.nan

    lifts = lift_of(nulls, risen)

    assert lifts[0] == pytest.approx((0.1 + 0.0 + 0.4) / 3)
    assert lifts[1] == pytest.approx((0.1 + 0.0) / 2)
    assert np.isnan(lifts[2])
    # A length read at one of its places counts as a whole length.
    nulls[0, place_of(7, 1) : place_of(15, 0)] = np.nan
    risen[0, place_of(7, 0)] = 0.5 + 0.3
    assert lift_of(nulls, risen)[0] == pytest.approx((0.3 + 0.0 + 0.4) / 3)


def conditions_and_temperatures(hours: int, seed: int = 0) -> tuple[NDArray[np.float64], ...]:
    """Three conditions and four temperatures that follow them, each with its own noise."""
    draws = np.random.default_rng(seed)
    features = draws.normal(size=(hours, 3))
    weights = draws.normal(size=(3, 4))
    return features, features @ weights + 20.0 + draws.normal(scale=0.3, size=(hours, 4))


def none_held(hours: int) -> NDArray[np.bool_]:
    return np.zeros(hours, dtype=np.bool_)


def test_a_stretchs_ridge_and_median_answer_a_segment_from_the_hours_a_week_before_it() -> None:
    features, targets = conditions_and_temperatures(4000)
    starts = [800, 1720, 3000]

    median, ridge = stretch_models(features, targets, starts, 720, none_held(4000))

    # The first segment's stretch would begin before the excerpt does.
    assert np.isnan(median[800:1520]).all()
    assert np.isnan(ridge[:1720]).all()
    stretch = slice(1720 - GAP - 720, 1720 - GAP)
    assert np.allclose(median[1720:2440], np.median(targets[stretch], axis=0))
    assert np.abs(targets[1720:2440] - ridge[1720:2440]).mean() < 0.4
    assert np.isnan(ridge[2440:3000]).all()
    moved = targets.copy()
    # Nothing since the stretch ended is read, the segment's own hours neither.
    moved[1720 - GAP :] += 100.0
    again_median, again_ridge = stretch_models(features, moved, [1720], 720, none_held(4000))
    assert np.array_equal(again_median[1720:2440], median[1720:2440])
    assert np.array_equal(again_ridge[1720:2440], ridge[1720:2440])
    moved = targets.copy()
    moved[stretch.stop - 1] += 100.0
    last = stretch_models(features, moved, [1720], 720, none_held(4000))[1]
    assert not np.array_equal(last, again_ridge)


def test_a_stretchs_models_are_fitted_on_the_hours_no_stop_holds() -> None:
    features, targets = conditions_and_temperatures(3000)
    stretch = slice(2000 - GAP - 720, 2000 - GAP)
    held = none_held(3000)
    held[stretch.start : stretch.start + 200] = True
    plain = stretch_models(features, targets, [2000], 720, held)
    moved = targets.copy()
    # A turbine cooling through a stop reads far from what its conditions say.
    moved[stretch.start : stretch.start + 200] += 100.0

    median, ridge = stretch_models(features, moved, [2000], 720, held)

    assert np.array_equal(median, plain[0], equal_nan=True)
    assert np.array_equal(ridge, plain[1], equal_nan=True)
    unheld = stretch_models(features, moved, [2000], 720, none_held(3000))
    assert not np.array_equal(unheld[1], plain[1], equal_nan=True)
    held[stretch] = True
    # A stretch held throughout says nothing.
    assert np.isnan(stretch_models(features, targets, [2000], 720, held)[0]).all()


def test_every_model_of_a_stretch_is_handed_the_same_rows_of_it() -> None:
    features, targets = conditions_and_temperatures(3000)
    start, length = 2000, 168
    first = start - GAP - length
    held = none_held(3000)
    # A stop, an hour whose conditions are not whole, a temperature unknown in thirty hours
    # and one unknown in a hundred; and an hour of the segment whose conditions are not whole.
    held[first : first + 10] = True
    features[first + 20, 1] = np.nan
    targets[first + 30 : first + 60, 1] = np.nan
    targets[first : first + 100, 2] = np.nan
    features[start + 5, 0] = np.nan

    level, rows, read = stretch_rows(features, targets, [100, start], length, held)

    assert level.shape == rows.shape == (2, length, 4)
    assert read.shape == (2, SEGMENT)
    # The first segment's stretch would begin before the excerpt does.
    assert not level[0].any()
    assert not rows[0].any()
    assert not read[0].any()
    assert level[1, :, 0].sum() == length - 10
    assert rows[1, :, 0].sum() == length - 11
    assert not rows[1, :10, 0].any()
    assert not rows[1, 20, 0]
    assert rows[1, :, 1].sum() == length - 11 - 30
    # Known in 68 hours of 168, where 84 are asked: no level and no model.
    assert not level[1, :, 2].any()
    assert not rows[1, :, 2].any()
    assert read[1].sum() == SEGMENT - 1
    assert not read[1, 5]
    # Nothing since the stretch ended is read.
    moved = targets.copy()
    moved[start - GAP :] = np.nan
    again = stretch_rows(features, moved, [100, start], length, held)
    assert np.array_equal(again[1], rows)


def test_a_stretch_with_fewer_rows_than_the_ridge_needs_keeps_its_level_and_fits_no_model() -> None:
    features, targets = conditions_and_temperatures(3000)
    start, length = 2000, 168
    first = start - GAP - length
    held = none_held(3000)
    # Three conditions: a ridge needs six rows, and the stops leave five hours of the stretch.
    held[first + 5 : start - GAP] = True

    level, rows, _ = stretch_rows(features, targets, [start], length, held)
    median, ridge = stretch_models(features, targets, [start], length, held)

    assert level[0].sum(axis=0).tolist() == [5, 5, 5, 5]
    assert not rows.any()
    assert np.isfinite(median[start : start + SEGMENT]).all()
    assert np.isnan(ridge).all()
    held[first + 5] = False
    assert stretch_rows(features, targets, [start], length, held)[1].sum(axis=1).tolist() == [
        [6] * 4
    ]


def test_a_temperature_known_in_too_few_hours_of_its_stretch_is_not_answered() -> None:
    features, targets = conditions_and_temperatures(3000)
    stretch = slice(2000 - GAP - 720, 2000 - GAP)
    targets[stretch.start + 83 : stretch.stop, 1] = np.nan
    targets[stretch.start + 84 : stretch.stop, 2] = np.nan
    features[2100] = np.nan

    median, ridge = stretch_models(features, targets, [2000], 720, none_held(3000))

    assert np.isnan(median[2000:2720, 1]).all()
    assert np.isfinite(median[2000:2720, 2]).all()
    # An hour whose conditions are not whole has a median and no ridge.
    assert np.isfinite(median[2100, 0])
    assert np.isnan(ridge[2100]).all()


def test_residuals_measured_from_their_level_over_the_stretch_lose_a_level_that_stays() -> None:
    values = np.random.default_rng(2).normal(scale=0.1, size=(4000, 3))
    values[:, 1] += 5.0
    values[1500:, 0] += 2.0
    # The third temperature holds 83 residuals in the second segment's stretch: too few.
    values[832 + 83 : 1552, 2] = np.nan

    moved = recentred(values, [800, 1720, 3000], 720)

    assert np.isnan(moved[:1720]).all()
    assert np.isnan(moved[2440:3000]).all()
    # The second temperature's level stays and is taken off; the first's step lies in the
    # second segment's stretch only in part, and in the third's wholly.
    assert abs(moved[1720:2440, 1].mean()) < 0.05
    assert abs(moved[3000:3720, 0].mean()) < 0.05
    assert moved[1720:2440, 0].mean() == pytest.approx(2.0, abs=0.1)
    assert np.isnan(moved[1720:2440, 2]).all()
    assert np.isfinite(moved[3000:3720, 2]).all()


def year(
    residuals: dict[str, NDArray[np.float64]],
    offset: int = 0,
    turbine: int = 1,
    clock: str = "A/0",
) -> Year:
    hours = len(next(iter(residuals.values())))
    return Year(
        label=f"A-{turbine}",
        farm="A",
        turbine=turbine,
        clock=clock,
        offset=offset,
        starts=tuple(segment_starts(offset, hours, first=STRETCH_FIRST)),
        temperatures=(0, 1),
        spreads=(0.2, 0.2),
        residuals=residuals,
    )


def test_a_years_segments_are_named_by_the_clocks_month_and_its_turbine() -> None:
    read = year({TREES: np.zeros((YEAR, 2))}, offset=100, turbine=7)

    assert read.unit == "A-7"
    assert read.starts[0] == 1340
    assert read.occasion(1340) == "A/0/2"
    # A segment off the grid is named by the month its middle lies in.
    assert read.occasion(1340 + 300) == "A/0/2"
    assert read.occasion(1340 + 400) == "A/0/3"
    # The same month of another clock is another month, and a clock two farms share names
    # the month for both.
    other = year({TREES: np.zeros((YEAR, 2))}, offset=100, clock="A/1")
    assert other.occasion(1340) == "A/1/2"
    assert year({TREES: np.zeros((YEAR, 2))}, offset=100, clock="B+C/0").occasion(1340) == "B+C/0/2"


def test_a_models_error_is_read_beside_the_trees_on_the_hours_all_three_answer() -> None:
    draws = np.random.default_rng(3)
    trees = draws.normal(size=(YEAR, 2))
    # Twice the trees' distance from its own median, about a constant offset that counts for
    # nothing; unanswered in a stretch where the trees' residuals are far larger.
    model = 5.0 + 2.0 * trees
    trees[:500] *= 100.0
    model[:500] = np.nan
    read = year({TREES: trees, "model": model, "control": draws.normal(size=(YEAR, 2))})

    (check,) = error_checks([read], "model", "control", None)

    assert check["check"] == "error beside the trees"
    assert check["farm"] == "A"
    assert check["value"] == pytest.approx(2.0, abs=0.01)
    assert check["passed"] is True
    assert check["bound"] == ""


def test_an_error_outside_the_band_named_for_the_model_fails_its_check() -> None:
    draws = np.random.default_rng(3)
    trees = draws.normal(size=(YEAR, 2))
    read = year({TREES: trees, "model": 2.0 * trees, "control": trees.copy()})

    inside = error_checks([read], "model", "control", (1.5, 2.5))
    outside = error_checks([read], "model", "control", (0.8, 1.2))

    assert [(check["passed"], check["bound"]) for check in inside] == [(True, "1.5 to 2.5")]
    assert [(check["passed"], check["bound"]) for check in outside] == [(False, "0.8 to 1.2")]


def test_the_farms_errors_are_summed_over_their_years_before_they_are_compared() -> None:
    draws = np.random.default_rng(5)
    quiet, loud = draws.normal(size=(YEAR, 2)), 10.0 * draws.normal(size=(YEAR, 2))
    years = [
        year({TREES: quiet, "model": quiet.copy(), "control": quiet.copy()}, turbine=1),
        year({TREES: loud, "model": 3.0 * loud, "control": loud.copy()}, turbine=2),
    ]

    (check,) = error_checks(years, "model", "control", None)

    # The loud year carries ten times the error of the quiet one, so the ratio is near three,
    # not the mean of one and three.
    assert check["value"] == pytest.approx((1.0 + 30.0) / 11.0, rel=0.03)


def test_a_band_is_a_models_name_and_two_numbers_in_order() -> None:
    assert error_band("tabpfn-v2=0.85:1.1") == ("tabpfn-v2", (0.85, 1.1))
    for spec in ("tabpfn-v2", "tabpfn-v2=1.1:0.85", "=0.8:1.1", "tabpfn-v2=low:high"):
        with pytest.raises(SystemExit, match="names no band"):
            error_band(spec)


def test_models_are_read_on_the_segments_and_hours_they_share() -> None:
    draws = np.random.default_rng(4)
    steady = draws.normal(size=(YEAR, 2))
    noisy = steady * 3.0
    noisy[2100:2900, 0] = np.nan
    read = year({TREES: steady, "noisy": noisy})

    turns = turns_of(read, ("noisy", TREES))

    first = [turn for turn in turns if turn.temperature == 0]
    second = [turn for turn in turns if turn.temperature == 1]
    # The segment the model does not answer is read for neither, on that temperature alone.
    assert len(second) == len(read.starts)
    assert len(first) == len(read.starts) - 1
    assert 2160 not in {turn.start for turn in first}
    assert {turn.occasion for turn in second} == {read.occasion(start) for start in read.starts}
    assert all(set(turn.lifts) == {"noisy", TREES} for turn in turns)
    # A rise of a fifth of the trees' spread shows less in a residual three times as wide.
    lift = {model: np.mean([turn.lifts[model] for turn in turns]) for model in ("noisy", TREES)}
    assert lift["noisy"] < lift[TREES] - 0.05


def test_a_model_read_beside_another_is_read_on_the_others_hours_too() -> None:
    steady = np.random.default_rng(4).normal(size=(YEAR, 2))
    patchy = steady * 2.0
    # The model answers every other week of one segment; the trees every hour of it.
    for week in range(0, SEGMENT, 2 * WEEK):
        patchy[2160 + week : 2160 + week + WEEK, 0] = np.nan
    read = year({TREES: steady, "patchy": patchy})

    def trees_at(turns: list[Turn], start: int) -> float:
        (found,) = [t for t in turns if t.start == start and t.temperature == 0]
        return found.lifts[TREES]

    beside = turns_of(read, ("patchy", TREES))
    alone = turns_of(read, (TREES,))
    masked = turns_of(year({TREES: np.where(np.isnan(patchy), np.nan, steady)}), (TREES,))

    # Beside the model the trees are read on the hours it answers, in every segment: the
    # blocks a rise is read beside lose those hours as well.
    assert trees_at(beside, 2160) != trees_at(alone, 2160)
    assert trees_at(beside, 2880) != trees_at(alone, 2880)
    assert trees_at(beside, 2160) == trees_at(masked, 2160)
    assert trees_at(beside, 2880) == trees_at(masked, 2880)


def test_a_spans_statistic_is_kept_as_the_mean_over_each_lengths_places_read() -> None:
    values = np.full(len(PLACES), np.nan)
    values[place_of(7, 0)], values[place_of(7, 2)] = 0.2, 0.6
    values[place_of(30, 0)] = 0.9

    week, fortnight, month = by_length(values)

    assert week == pytest.approx(0.4)
    assert np.isnan(fortnight)
    assert month == 0.9


def turn(
    unit: str,
    occasion: str,
    lifts: dict[str, float],
    farm: str = "A",
    nulls: dict[str, tuple[float, ...]] | None = None,
    ceilings: dict[str, tuple[float, ...]] | None = None,
) -> Turn:
    level = (0.5,) * len(DAYS)
    return Turn(
        label=f"{unit}-year",
        unit=unit,
        farm=farm,
        occasion=occasion,
        temperature=0,
        start=0,
        lifts=lifts,
        nulls=nulls or dict.fromkeys(lifts, level),
        ceilings=ceilings or dict.fromkeys(lifts, (0.0,) * len(DAYS)),
    )


def test_a_mean_over_turbines_weighs_each_turbine_and_each_of_its_months_alike() -> None:
    values = [
        ("A-1", "m1", 0.2),
        ("A-1", "m1", 0.4),
        ("A-1", "m2", 0.0),
        ("A-2", "m2", 0.9),
        ("A-2", "m3", float("nan")),
    ]

    # A-1: (0.3 + 0.0) / 2; A-2: 0.9, its other month holding nothing.
    assert over_turbines(values) == pytest.approx((0.15 + 0.9) / 2)
    assert np.isnan(over_turbines([("A-1", "m1", float("nan"))]))
    assert np.isnan(over_turbines([]))


def test_a_lead_is_the_mean_over_the_turbines_of_each_turbines_mean_over_its_months() -> None:
    turns = [
        turn("A-1", "A/0/1", {"model": 0.30, "control": 0.10}),
        # Two temperatures of one turbine in one month are one cell.
        turn("A-1", "A/0/1", {"model": 0.50, "control": 0.10}),
        turn("A-1", "A/0/2", {"model": 0.20, "control": 0.20}),
        turn("A-2", "A/0/2", {"model": 0.10, "control": 0.40}),
        turn("B-1", "B/0/1", {"model": 0.40, "control": 0.00}, farm="B"),
    ]

    groups = crossed(turns, "model", "control")
    read = compared(turns, "model", "control", resamples=200)

    assert [group.group for group in groups] == ["A", "B"]
    cells = {(str(cell.unit), cell.occasion): cell.sums[0] for cell in groups[0].cells}
    # A lead lies below nought in a cell: the control's lift less the model's.
    assert cells[("A-1", "A/0/1")] == pytest.approx(-0.30)
    assert cells[("A-2", "A/0/2")] == pytest.approx(0.30)
    # A-1: (0.30 + 0.00) / 2, A-2: -0.30, B-1: 0.40.
    assert read.lead == pytest.approx((0.15 - 0.30 + 0.40) / 3)
    assert (read.units, read.occasions) == (3, 3)
    low, high = read.edges()
    assert low < read.lead < high
    assert read.row()["low"] == round(low, 4)
    held = compared(turns, "model", "control", share=0.5, resamples=200)
    # A-1: (0.35 + 0.10) / 2 with half the control's lift taken off, A-2: -0.10, B-1: 0.40.
    assert held.lead == pytest.approx((0.225 - 0.10 + 0.40) / 3)
    with pytest.raises(ValueError, match="no segment is read"):
        compared([], "model", "control")


def test_a_month_two_farms_share_is_one_occasion_and_each_farm_keeps_its_group() -> None:
    turns = [
        turn("B-1", "B+C/0/1", {"model": 0.30, "control": 0.10}, farm="B"),
        turn("B-1", "B+C/0/2", {"model": 0.20, "control": 0.10}, farm="B"),
        turn("B-2", "B+C/0/2", {"model": 0.20, "control": 0.10}, farm="B"),
        turn("C-1", "B+C/0/1", {"model": 0.40, "control": 0.10}, farm="C"),
        turn("C-1", "B+C/0/3", {"model": 0.10, "control": 0.10}, farm="C"),
    ]

    groups = crossed(turns, "model", "control")
    read = compared(turns, "model", "control", resamples=200)

    assert [group.group for group in groups] == ["B", "C"]
    # Three turbines over three months: the month both farms read is counted once.
    assert (read.units, read.occasions) == (3, 3)
    # Without the second farm the months are the first's alone.
    alone = compared([of for of in turns if of.farm != "C"], "model", "control", resamples=200)
    assert (alone.units, alone.occasions) == (2, 2)


def family(lead: float, seed: int = 0, behind_trees: float = 0.05) -> list[Turn]:
    """Six turbines of two farms over eight months: a model so far ahead of its control."""
    draws = np.random.default_rng(seed)
    turns = []
    for farm, units in (("A", 2), ("B", 4)):
        months = draws.normal(scale=0.03, size=8)
        for unit in range(units):
            level = draws.normal(scale=0.03)
            for month in range(8):
                control = 0.20 + months[month] + level + draws.normal(scale=0.02)
                turns.append(
                    turn(
                        f"{farm}-{unit}",
                        f"{farm}/0/{month}",
                        {
                            "model": control + lead + draws.normal(scale=0.02),
                            "control": control,
                            TREES: control + lead + behind_trees,
                        },
                        farm=farm,
                    )
                )
    return turns


def test_a_model_passes_the_floor_where_it_detects_as_the_trees_do_and_leads_its_control() -> None:
    ahead = Candidate.read(family(0.08), "model", "control", resamples=500)
    level = Candidate.read(family(0.0, seed=1), "model", "control", resamples=500)
    weak = Candidate.read(family(0.08, seed=2, behind_trees=0.5), "model", "control", resamples=500)

    assert ahead.leads.lead == pytest.approx(0.08, abs=0.02)
    assert ahead.detects.share == FLOOR_SHARE
    # Each claim of the floor is read again with half-years for occasions.
    again = (ahead.detects_by_half_years, ahead.leads_by_half_years)
    assert [(read.months, read.share, read.beside) for read in again] == [
        (HALF_YEAR, FLOOR_SHARE, TREES),
        (HALF_YEAR, 1.0, "control"),
    ]
    assert ahead.leads_by_half_years.occasions < ahead.leads.occasions
    assert ahead.leads_by_half_years.lead == pytest.approx(ahead.leads.lead, abs=0.02)
    assert ahead.detects.lead == pytest.approx(0.28 - 0.5 * 0.33, abs=0.03)
    assert floor_passed([ahead]) == (True,)
    assert floor_passed([level]) == (False,)
    # It leads its control and lifts under half of what the trees do.
    assert weak.leads.reading.p_value() < 0.025
    assert floor_passed([weak]) == (False,)
    assert floor_passed([ahead, level, weak]) == (True, False, False)


def claimed(lead: float, error: float = 0.01) -> Compared:
    """A lead read at so many of its errors, on eighteen turbines."""
    read = CrossedUnitReading(
        log_ratio=-lead,
        occasion_variance=error**2,
        unit_variance=0.0,
        repeat_variance=0.0,
        degrees=17,
        groups=(),
    )
    return Compared(model="model", beside="other", share=1.0, reading=read, units=18, occasions=40)


def test_a_family_of_models_is_held_to_the_level_together_by_each_models_weaker_claim() -> None:
    # At 17 degrees a lead of 2.3 errors has a chance of 0.017, one of 2.0 errors of 0.031.
    firm, close, short = claimed(0.05), claimed(0.023), claimed(0.020)

    def candidate(
        detects: Compared, leads: Compared, by_half_years: tuple[Compared, Compared] | None = None
    ) -> Candidate:
        again = by_half_years or (detects, leads)
        return Candidate(
            model="model",
            control="control",
            detects=detects,
            leads=leads,
            trees=firm,
            detects_by_half_years=again[0],
            leads_by_half_years=again[1],
        )

    assert 0.0125 < close.reading.p_value() < 0.025 < short.reading.p_value()
    # Alone it is held to the level; one of two is held to half of it.
    assert floor_passed([candidate(firm, close)]) == (True,)
    assert floor_passed([candidate(firm, close), candidate(firm, close)]) == (False, False)
    assert floor_passed([candidate(firm, firm), candidate(firm, close)]) == (True, True)
    # Either claim short of the level fails the model, the other however firm.
    assert floor_passed([candidate(firm, short)]) == (False,)
    assert floor_passed([candidate(short, firm)]) == (False,)
    # By half-years the floor is that of the claims read by half-years.
    for by_half_years in ((firm, short), (short, firm)):
        fragile = candidate(firm, firm, by_half_years)
        assert floor_passed([fragile]) == (True,)
        assert floor_passed([fragile], half_years=True) == (False,)
    assert floor_passed([candidate(short, short, (firm, firm))], half_years=True) == (True,)


def test_a_model_may_lead_the_trees_unless_its_lift_lies_wholly_below_theirs() -> None:
    near = Candidate.read(family(0.08, behind_trees=0.0), "model", "control", resamples=500)
    under = Candidate.read(family(0.08, behind_trees=0.05), "model", "control", resamples=500)

    assert near.may_lead_the_trees
    assert under.trees.edges()[1] < 0.0
    assert not under.may_lead_the_trees


def laid(
    null: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ceiling: tuple[float, float, float] = (0.0, 0.0, 0.0),
    farms: tuple[str, ...] = ("A", "B"),
    apart_on: str = "A",
) -> list[Turn]:
    """Two farms of two turbines over five months; one farm's model reads so far apart."""
    turns = []
    for farm in farms:
        shift = null if farm == apart_on else (0.0, 0.0, 0.0)
        raised = ceiling if farm == apart_on else (0.0, 0.0, 0.0)
        for unit in range(2):
            for month in range(5):
                turns.append(
                    turn(
                        f"{farm}-{unit}",
                        f"{farm}/0/{month}",
                        {"model": 0.2, "control": 0.1, TREES: 0.3},
                        farm=farm,
                        nulls={
                            "model": tuple(0.5 + gap for gap in shift),
                            "control": (0.5, 0.5, 0.5),
                            TREES: (0.5, 0.5, 0.5),
                        },
                        ceilings={
                            "model": tuple(0.05 + gap for gap in raised),
                            "control": (0.05, 0.05, 0.05),
                            TREES: (0.05, 0.05, 0.05),
                        },
                    )
                )
    return turns


def failed(turns: list[Turn], alone: dict[str, int] | None = None) -> list[tuple[object, ...]]:
    checks = gates(turns, "model", "control", alone or {"A": 20, "B": 20})
    return [(c["check"], c["farm"], c["days"]) for c in checks if not c["passed"]]


def test_a_model_is_judged_only_where_it_is_laid_out_as_its_control_and_the_trees() -> None:
    checks = gates(laid(), "model", "control", {"A": 20, "B": 20})

    # Turbines and months, then per farm its coverage and four comparisons at three lengths.
    assert len(checks) == 2 + 2 * (1 + 2 * 2 * 3)
    assert failed(laid()) == []
    assert failed(laid(null=(0.09, -0.09, 0.09), ceiling=(0.09, 0.09, -0.09))) == []
    # One farm's month-long rise read apart is not hidden by the other lengths or the farm.
    assert failed(laid(null=(0.0, 0.0, 0.11))) == [
        ("statistic without a rise beside control", "A", 30),
        ("statistic without a rise beside trees_fleet", "A", 30),
    ]
    assert failed(laid(null=(-0.11, 0.0, 0.0), apart_on="B")) == [
        ("statistic without a rise beside control", "B", 7),
        ("statistic without a rise beside trees_fleet", "B", 7),
    ]
    assert failed(laid(ceiling=(0.0, 0.11, 0.0))) == [
        ("share at the ceiling beside control", "A", 15),
        ("share at the ceiling beside trees_fleet", "A", 15),
    ]


def test_a_model_read_on_too_little_is_not_judged() -> None:
    # Read on under half the segments the trees are read on alone, on one farm.
    assert failed(laid(), {"A": 21, "B": 20}) == [("segments read beside the trees' own", "A", "")]
    assert failed(laid(farms=("A",)), {"A": 20, "B": 20}) == [
        ("segments read beside the trees' own", "B", "")
    ]
    one_turbine = [t for t in laid(farms=("A",)) if t.unit == "A-0"]
    assert ("turbines read", "", "") in failed(one_turbine, {"A": 5})
    one_month = [t for t in laid(farms=("A",)) if t.occasion == "A/0/0"]
    assert ("months read", "", "") in failed(one_month, {"A": 2})
    # A model that answers nothing fails by what it reads, not by an error.
    assert ("turbines read", "", "") in failed([], {"A": 20})
    # A length under half a farm's turns read holds nothing back, however far apart it reads.
    apart = laid(null=(0.0, 0.0, 0.3), farms=("A",))
    rare = [
        turn(
            t.unit,
            t.occasion,
            dict(t.lifts),
            nulls={m: (*v[:2], v[2] if n < 4 else float("nan")) for m, v in t.nulls.items()},
            ceilings={m: (*v[:2], v[2] if n < 4 else float("nan")) for m, v in t.ceilings.items()},
        )
        for n, t in enumerate(apart)
    ]
    assert failed(apart, {"A": 20}) != []
    assert failed(rare, {"A": 20}) == []
    half = gates(rare[:4] + apart[4:5] + rare[5:], "model", "control", {"A": 20})
    assert [c["read"] for c in half if c["days"] == 30 and not c["passed"]] == [0.5, 0.5]


def unbalanced(spreads: tuple[float, float, float], lead: float, seed: int) -> list[CrossedUnits]:
    """Cells laid out as the farms' are: turbines read in runs of months that overlap in part."""
    draws = np.random.default_rng(seed)
    unit_spread, month_spread, cell_spread = spreads
    groups = []
    for farm, units, months in (("A", 3, 18), ("B", 4, 28), ("C", 11, 42)):
        of_month = draws.normal(scale=month_spread, size=months)
        cells = []
        for unit in range(units):
            level = draws.normal(scale=unit_spread)
            first = int(draws.integers(0, months - 10))
            for month in range(first, first + 10):
                value = lead + level + of_month[month] + draws.normal(scale=cell_spread)
                cells.append(
                    CrossedCell(
                        unit=UnitKey(f"{farm}-{unit}"),
                        occasion=f"{farm}/0/{month}",
                        windows=1,
                        sums=(-value,),
                    )
                )
        groups.append(CrossedUnits(group=farm, members=("beside",), cells=tuple(cells)))
    return groups


def test_a_months_spread_is_found_where_two_farms_share_the_months_of_one_clock() -> None:
    truth = (0.02, 0.05, 0.03)
    found = []
    for seed in range(40):
        draws = np.random.default_rng(seed)
        of_month = draws.normal(scale=truth[1], size=30)
        groups = []
        for farm, units in (("B", 4), ("C", 11)):
            cells = []
            for unit in range(units):
                level = draws.normal(scale=truth[0])
                first = int(draws.integers(0, 20))
                for month in range(first, first + 10):
                    value = level + of_month[month] + draws.normal(scale=truth[2])
                    cells.append(
                        CrossedCell(
                            unit=UnitKey(f"{farm}-{unit}"),
                            occasion=f"B+C/0/{month}",
                            windows=1,
                            sums=(-value,),
                        )
                    )
            groups.append(CrossedUnits(group=farm, members=("beside",), cells=tuple(cells)))
        found.append(spreads_of(groups))

    # The months' levels are the clock's, the same for both farms' turbines.
    assert np.mean(found, axis=0) == pytest.approx(truth, rel=0.3, abs=0.01)


@pytest.mark.parametrize("truth", [(0.03, 0.03, 0.04), (0.01, 0.01, 0.06), (0.05, 0.02, 0.02)])
def test_the_spreads_of_a_leads_cells_are_found_on_turbines_read_in_different_months(
    truth: tuple[float, float, float],
) -> None:
    found = np.asarray([spreads_of(unbalanced(truth, 0.3, seed)) for seed in range(40)])

    # Over forty layouts each spread is found within a third, whatever the lead the cells
    # hold; one a sixth of the cells' own is found a little too wide, never too narrow.
    assert found.mean(axis=0) == pytest.approx(truth, rel=0.35, abs=0.012)
    # A turbine's spread is its means' less what its months and cells put into them.
    assert found.mean(axis=0)[0] < truth[0] + 0.006
    assert (found.mean(axis=0) >= np.asarray(truth) * 0.65).all()


def test_a_planted_lead_is_confirmed_more_often_the_larger_it_is_and_none_at_the_level() -> None:
    groups = unbalanced((0.03, 0.03, 0.04), 0.0, seed=1)
    spreads = (0.03, 0.03, 0.04)

    none, small, large = (
        confirmed_share(groups, spreads, lead, draws=200, resamples=200)
        for lead in (0.0, 0.03, 0.2)
    )

    # Nothing planted is confirmed about as often as the level allows, a clear lead always.
    assert none <= 0.06
    assert none < small < large
    assert large == 1.0
    # A stricter level confirms less, wider spreads too.
    assert confirmed_share(groups, spreads, 0.03, alpha=0.005, draws=200, resamples=200) < small
    wide = confirmed_share(groups, (0.06, 0.06, 0.08), 0.03, draws=200, resamples=200)
    assert wide < small


def test_a_rise_is_laid_into_the_first_chunks_temperatures_the_trees_answer_enough() -> None:
    trees = np.zeros((1000, 30))
    # Every temperature unread in a stop; one unread beside it too often, one just often enough.
    trees[100:200] = np.nan
    trees[200:291, 3] = np.nan
    trees[200:290, 4] = np.nan

    # Five conditions leave 27 of 30 temperatures a place in the first call.
    assert carrying(trees, 5) == [t for t in range(15) if t != 3]
    assert carrying(trees[:, :8], 5) == [0, 1, 2, 4, 5, 6, 7]


def test_a_models_name_says_the_stretch_it_reads() -> None:
    assert named_stretch("ridge_720", "ridge") == 720
    assert named_stretch("trees_stretch_168", "trees_stretch") == 168
    assert named_stretch("median_720", "ridge") is None
    assert named_stretch(TREES, "trees_stretch") is None
    # No number of hours, none, or more than lie before the first segment.
    for name in ("ridge_long", "ridge_0", "ridge_", "ridge_721"):
        with pytest.raises(ValueError, match="names no stretch of a segment's hours or fewer"):
            named_stretch(name, "ridge")


def test_a_models_answers_are_named_by_their_directory_and_the_array_in_each_file() -> None:
    assert Answers.named("tabular=runs/tab") == (
        "tabular",
        Answers(Path("runs/tab"), "answers", "tabular"),
    )
    assert Answers.named("ridge_fleet=runs/ridge:fleet")[1].key == "fleet"
    # A colon inside the directory is the directory's own.
    colon = Answers.named("m=runs/a:b/c", COMMIT)[1]
    assert (colon.directory, colon.key, colon.commit) == (Path("runs/a:b/c"), "answers", COMMIT)
    assert Answers.named("m=runs/a=b:own")[1].directory == Path("runs/a=b")
    for spec in ("tabular", "=runs", "m=", "m=runs:"):
        with pytest.raises(ValueError, match="names no model and directory"):
            Answers.named(spec)


HOURS, FITTED = 5200, 5000


def planned_files(directory: Path) -> Path:
    """Four excerpts as the trees' run writes them, and their plan on two farms' calendars.

    A model's answers lie in ``extra``, of nought, saying what a run's answers say.
    """
    rows = []
    labels = ("A-1", "A-2", "B-3", "B-4")
    siblings = {label: np.zeros(HOURS, dtype=np.bool_) for label in labels}
    # An hour of a sibling excerpt's fault.
    siblings["A-1"][2500] = True
    for n, label in enumerate(labels):
        features, targets = conditions_and_temperatures(HOURS, seed=n)
        # After the fitted year the turbine reads five degrees higher: nothing there is read.
        targets[FITTED:] += 5.0
        context = np.concatenate([targets, np.ones((HOURS, 3))], axis=1)
        # A stop of ten hours, by the rotor's speed.
        context[3000:3010, targets.shape[1] + 2] = 0.0
        np.savez_compressed(
            directory / f"hourly-{label}.npz",
            features=features,
            targets=targets,
            context=context,
            fitted=FITTED,
            conditions=np.asarray(["c0", "c1", "c2"]),
        )
        # The trees miss a temperature by about a degree, a ridge on its own hours by a third.
        fleet = targets + np.random.default_rng(10 + n).normal(size=targets.shape)
        np.savez_compressed(directory / f"answers-{label}.npz", fleet=fleet)
        (directory / "extra").mkdir(exist_ok=True)
        starts = segment_starts(n * 50, FITTED, first=STRETCH_FIRST)
        np.savez_compressed(
            directory / "extra" / f"answers-{label}.npz",
            answers=np.zeros((HOURS, 4)),
            starts=np.asarray(starts),
            form="extra",
            commit=COMMIT,
            dirty=False,
            hourly_sha256=hashlib.sha256(
                (directory / f"hourly-{label}.npz").read_bytes() + siblings[label].tobytes()
            ).hexdigest(),
        )
        farm, turbine = label.split("-")
        rows.append(
            {
                "label": label,
                "farm": farm,
                "turbine": turbine,
                "clock": f"{farm}/0",
                "offset": str(n * 50),
                "starts": " ".join(str(start) for start in starts),
            }
        )
    by_label: dict[str, Any] = dict(siblings)
    np.savez_compressed(directory / "siblings.npz", **by_label)
    with (directory / "years.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return directory


def first_row(trees: Path) -> dict[str, str]:
    return kept(trees / "years.csv")[0]


def test_a_planned_year_holds_each_models_residuals_off_stops_and_a_siblings_fault(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    siblings = np.load(trees / "siblings.npz")["A-1"]
    answers = {"extra": Answers(trees / "extra", "answers", "extra", COMMIT)}
    models = ("ridge_720", "median_720", "trees_stretch_720", "extra")

    read = year_of(trees, first_row(trees), siblings, models, answers)

    assert set(read.residuals) == {TREES, *models}
    assert read.starts == tuple(segment_starts(0, FITTED, first=STRETCH_FIRST))
    assert read.temperatures == (0, 1, 2, 3)
    assert all(residual.shape == (FITTED, 4) for residual in read.residuals.values())
    for residual in read.residuals.values():
        # The stop's hours and the day after it, and the sibling's hour, are read by no model.
        assert np.isnan(residual[3000:3034]).all()
        assert np.isnan(residual[2500]).all()
    hourly = np.load(trees / "hourly-A-1.npz")
    assert np.allclose(read.residuals["extra"][100], hourly["targets"][100])
    # The hour before the stop and the hour a day after it are read.
    assert np.isfinite(read.residuals[TREES][[2999, 3034]]).all()
    assert np.isnan(read.residuals["ridge_720"][: read.starts[0]]).all()
    # A rise is sized on the trees' residual over the hours read of the fitted year alone.
    answered = hourly["targets"] - np.load(trees / "answers-A-1.npz")["fleet"]
    answered[3000:3034], answered[2500] = np.nan, np.nan
    assert read.spreads[0] == (scale_of(answered[:FITTED, 0], FITTED) or (0.0, 0.0))[1]
    with pytest.raises(ValueError, match="neither built here nor named"):
        year_of(trees, first_row(trees), siblings, ("forest",), {})
    # What the trees answer at the hours a stop holds moves no level a stretch is measured from.
    fleet = np.load(trees / "answers-A-1.npz")["fleet"]
    fleet[3000:3034] += 50.0
    np.savez_compressed(trees / "answers-A-1.npz", fleet=fleet)
    again = year_of(trees, first_row(trees), siblings, ("trees_stretch_720",), {})
    assert np.array_equal(
        again.residuals["trees_stretch_720"], read.residuals["trees_stretch_720"], equal_nan=True
    )


def test_answers_that_say_their_segments_are_refused_for_others_than_the_plans(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    siblings = np.load(trees / "siblings.npz")["A-1"]
    held = dict(np.load(trees / "extra" / "answers-A-1.npz"))
    moved: dict[str, Any] = held | {"starts": held["starts"] + 24}
    np.savez_compressed(trees / "extra" / "answers-A-1.npz", **moved)

    with pytest.raises(ValueError, match=r"A-1: the answers in .+ are of other segments"):
        year_of(
            trees,
            first_row(trees),
            siblings,
            ("extra",),
            {"extra": Answers(trees / "extra", "answers")},
        )
    # Answers that say no segments hold to none, unless they are a forecaster's form.
    unframed: dict[str, Any] = {"answers": held["answers"]}
    np.savez_compressed(trees / "extra" / "answers-A-1.npz", **unframed)
    free = {"extra": Answers(trees / "extra", "answers", "extra")}
    assert "extra" in year_of(trees, first_row(trees), siblings, ("extra",), free).residuals
    form = {"reference-720": Answers(trees / "extra", "answers", "reference-720")}
    with pytest.raises(ValueError, match="are of other segments"):
        year_of(trees, first_row(trees), siblings, ("reference-720",), form)
    # A name that ends in a stretch's hours is of a model that answers segment by segment.
    weekly = {"lines_168": Answers(trees / "extra", "answers", "lines_168")}
    with pytest.raises(ValueError, match="are of other segments"):
        year_of(trees, first_row(trees), siblings, ("lines_168",), weekly)


def test_a_planned_excerpts_table_of_stretches_names_the_rows_the_stretchs_ridge_reads(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    rows = kept(trees / "years.csv")
    siblings = np.load(trees / "siblings.npz")

    write_stretches(rows, siblings, trees, tmp_path / "weeks", 720)

    table = np.load(tmp_path / "weeks" / "table-A-1.npz")
    starts = [int(start) for start in rows[0]["starts"].split()]
    assert int(table["length"]) == 720
    assert table["starts"].tolist() == starts
    assert table["rows"].shape == (len(starts), 720, 4)
    assert table["read"].shape == (len(starts), SEGMENT)
    # The hour of a sibling excerpt's fault and the hours a stop holds are in no stretch's rows.
    hours = np.asarray([np.arange(start - GAP - 720, start - GAP) for start in starts])
    assert (hours == 2500).any()
    assert not table["rows"][hours == 2500].any()
    assert not table["rows"][(hours >= 3000) & (hours < 3010 + RECENT)].any()
    assert table["rows"][hours == 2499].all()
    assert int(np.load(tmp_path / "weeks" / "table-B-4.npz")["length"]) == 720
    with pytest.raises(ValueError, match="a segment's 720 hours or fewer, not 721"):
        write_stretches(rows, siblings, trees, tmp_path / "weeks", 721)


def test_a_ridge_from_outside_on_the_table_of_stretches_reads_as_the_readings_own(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    rows = kept(trees / "years.csv")
    siblings = np.load(trees / "siblings.npz")
    weeks, out = tmp_path / "weeks", tmp_path / "outside"
    out.mkdir()
    write_stretches(rows, siblings, trees, weeks, 720)
    write_answers(
        rows[:1],
        trees,
        weeks,
        out,
        lambda fitted, values: ridge_fit(fitted, values, 0),
        source=(COMMIT, False),
        form="ridge-outside",
    )
    name = "ridge-outside_720"
    answers = {name: Answers(out, "answers", name, COMMIT)}

    read = year_of(trees, rows[0], siblings["A-1"], ("ridge_720", name), answers, weeks)

    assert np.isfinite(read.residuals[name]).sum() > 10_000
    assert np.array_equal(read.residuals[name], read.residuals["ridge_720"], equal_nan=True)
    # Without its table, or with one of another stretch, the answers are of another table.
    with pytest.raises(ValueError, match="are of other hours or another table"):
        year_of(trees, rows[0], siblings["A-1"], (name,), answers)
    write_stretches(rows, siblings, trees, tmp_path / "shorter", 168)
    with pytest.raises(ValueError, match="are of other hours or another table"):
        year_of(trees, rows[0], siblings["A-1"], (name,), answers, tmp_path / "shorter")
    # A table that names other rows than the reading does is no table of the stretches.
    table = dict(np.load(weeks / "table-A-1.npz"))
    table["rows"][0, 5] = False
    np.savez_compressed(weeks / "table-A-1.npz", **table)
    with pytest.raises(ValueError, match=r"A-1: the table in .+ does not name the rows"):
        year_of(trees, rows[0], siblings["A-1"], ("ridge_720",), {}, weeks)


COMMIT = "c" * 40


@pytest.fixture(autouse=True)
def a_clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reading asks git where it runs; here it runs at the commit its answers are held to."""
    monkeypatch.setattr(turns, "clean_source", lambda trial: (COMMIT, False))


def reading_arguments(trees: Path, out: Path, *compare: str, trial: bool = False) -> list[str]:
    arguments = ["read", "--trees", str(trees), "--plan", str(trees), "--out", str(out)]
    arguments += ["--trial"] if trial else ["--commit", COMMIT]
    return [*arguments, "--resamples", "200", "--compare", *compare]


def kept(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_a_reading_writes_each_segment_each_lead_the_floor_and_what_a_lead_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trees = planned_files(tmp_path)
    out = tmp_path / "read"
    arguments = reading_arguments(trees, out, "ridge_720:median_720", "extra:median_720")

    def simulated(
        groups: object,
        spreads: object,
        lead: float,
        *,
        carry: float,
        months: int,
        alpha: float,
        draws: int,
    ) -> float:
        """What a simulation was asked for, in place of what it would find."""
        return lead + carry + alpha + draws / 1000 + months / 100

    def held(candidates: Sequence[Candidate], *, half_years: bool = False) -> tuple[bool, ...]:
        """Which floor was asked for, in place of who passes it."""
        return tuple(half_years for _ in candidates)

    monkeypatch.setattr(turns, "confirmed_share", simulated)
    monkeypatch.setattr(turns, "floor_passed", held)

    main([*arguments, "--answers", f"extra={trees / 'extra'}", "--power", "20"])

    assert sorted(path.name for path in out.iterdir()) == [
        "checks.csv",
        "floor.csv",
        "inputs.csv",
        "power.csv",
        "readings.csv",
        "turns.csv",
    ]
    inputs = {row["input"]: row["value"] for row in kept(out / "inputs.csv")}
    assert (inputs["read at"], inputs["answers held to"]) == (COMMIT, COMMIT)
    assert inputs["compare"] == "ridge_720:median_720 extra:median_720"
    assert inputs["answers"] == f"extra={trees / 'extra'}"
    assert inputs["tables"] == ""
    digests = [
        inputs[name] for name in ("years.csv", "siblings.npz", "the trees' hours and answers")
    ]
    assert [len(digest) for digest in digests] == [64, 64, 64]
    assert all(row["passed"] == "True" for row in kept(out / "checks.csv"))
    segments = kept(out / "turns.csv")
    assert {row["model"] for row in segments} == {"ridge_720", "extra"}
    assert {row["unit"] for row in segments} == {"A-1", "A-2", "B-3", "B-4"}
    assert {"model_lift", "trees_null_30", "control_ceiling_7"} <= set(segments[0])
    readings = kept(out / "readings.csv")
    by_month = [row for row in readings if row["occasion_months"] == "1"]
    whole = {(row["model"], row["claim"]): row for row in by_month if not row["without"]}
    assert set(whole) == {
        (model, claim)
        for model in ("ridge_720", "extra")
        for claim in ("detects", "leads", "trees")
    }
    # The two claims of the floor are read by half-years too, on fewer occasions.
    by_half_year = {(r["model"], r["claim"]): r for r in readings if r["occasion_months"] == "6"}
    assert set(by_half_year) == {
        (model, claim) for model in ("ridge_720", "extra") for claim in ("detects", "leads")
    }
    assert all(
        int(row["occasions"]) < int(whole[key]["occasions"]) for key, row in by_half_year.items()
    )
    # A ridge on the conditions the temperatures follow leads their stretch's median.
    assert float(whole[("ridge_720", "leads")]["lead"]) > 0.05
    assert {row["without"] for row in readings if row["claim"] == "leads"} == {"", "A", "B"}
    without = {
        row["without"]: row
        for row in readings
        if row["model"] == "ridge_720" and row["claim"] == "leads"
    }
    assert without["A"]["units"] == without["B"]["units"] == "2"
    assert without["A"]["lead"] != without["B"]["lead"]
    floor = {row["model"]: row for row in kept(out / "floor.csv")}
    assert floor["ridge_720"]["control"] == "median_720"
    # A model passes by the floor read by months, and holds by the one read by half-years.
    assert {(row["passes"], row["holds_by_half_years"]) for row in floor.values()} == {
        ("False", "True")
    }
    power = kept(out / "power.csv")
    # Two models, two claims each: four leads planted, and nought twice more with months that
    # carry over, each read by months and by half-years; the level is shared by the family.
    assert len(power) == 2 * 2 * 6 * 2
    assert {row["level"] for row in power} == {"0.0125"}
    assert {row["claim"] for row in power} == {"detects", "leads"}
    of_claim = [
        row
        for row in power
        if (row["model"], row["claim"], row["occasion_months"]) == ("extra", "leads", "6")
    ]
    assert [(row["planted"], row["months_carry"]) for row in of_claim] == [
        ("0.0", "0.0"),
        ("0.03", "0.0"),
        ("0.05", "0.0"),
        ("0.1", "0.0"),
        ("0.0", "0.6"),
        ("0.0", "0.8"),
    ]
    # Each row is simulated at the lead, the carry, the occasions and the level it is written
    # with.
    for row in power:
        asked = float(row["planted"]) + float(row["months_carry"]) + float(row["level"]) + 0.02
        assert float(row["confirmed"]) == pytest.approx(asked + int(row["occasion_months"]) / 100)


def test_a_reading_whose_check_fails_judges_nothing_and_leaves_no_earlier_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trees = planned_files(tmp_path)
    out = tmp_path / "read"
    arguments = reading_arguments(trees, out, "ridge_720:median_720")
    main(arguments)
    assert (out / "floor.csv").exists()
    # No model reads a span without a rise exactly as its control does.
    monkeypatch.setattr(turns, "NULL_APART", 0.0)

    with pytest.raises(SystemExit, match=r"\d+ checks fail, the first: ridge_720: .+ \(. \d+\)"):
        main(arguments)

    assert sorted(path.name for path in out.iterdir()) == ["checks.csv", "inputs.csv", "turns.csv"]
    # The turns are written with what failed, not with what would judge.
    assert "model_lift" not in kept(out / "turns.csv")[0]
    assert "model_null_7" in kept(out / "turns.csv")[0]


def test_a_model_that_answers_nothing_fails_its_checks_and_no_model_is_judged(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    for path in (trees / "extra").iterdir():
        nothing: dict[str, Any] = dict(np.load(path)) | {"answers": np.full((HOURS, 4), np.nan)}
        np.savez_compressed(path, **nothing)
    out = tmp_path / "read"
    arguments = reading_arguments(trees, out, "extra:median_720", "ridge_720:median_720")

    with pytest.raises(SystemExit, match="the first: extra: turbines read"):
        main([*arguments, "--answers", f"extra={trees / 'extra'}"])

    checks = kept(out / "checks.csv")
    # The model that follows it is still checked, and neither is judged.
    assert {row["model"] for row in checks} == {"extra", "ridge_720"}
    assert all(row["passed"] == "True" for row in checks if row["model"] == "ridge_720")
    assert not (out / "floor.csv").exists()


@pytest.mark.parametrize(
    ("compare", "answers", "message"),
    [
        ("ridge_720", [], "ridge_720 names no model and control"),
        ("ridge_720:median_720:x", [], "names no model and control"),
        ("ridge_720:ridge_720", [], "names no model and control"),
        ("ridge_720:median_720", ["trees_fleet=somewhere"], "are the trees"),
    ],
)
def test_a_reading_refuses_what_names_no_pair_or_renames_the_trees_before_it_reads(
    tmp_path: Path, compare: str, answers: list[str], message: str
) -> None:
    arguments = reading_arguments(tmp_path, tmp_path / "read", compare)

    with pytest.raises(SystemExit, match=message):
        main([*arguments, "--answers", *answers])

    assert not (tmp_path / "read").exists()


def test_a_fitted_row_equal_to_a_siblings_fault_row_marks_its_hour() -> None:
    values = 10.0 + np.arange(6 * 8 * 2, dtype=np.float64).reshape(6 * 8, 2)
    own = excerpt(values, fitted_rows=6 * 6, event_rows=(6 * 6, 6 * 8 - 1))
    fault_values = np.full((6 * 8, 2), 99.0)
    fault_values[40] = values[6 * 2 + 3]
    fault = excerpt(fault_values, fitted_rows=6 * 6, event_rows=(38, 45))

    marked = sibling_hours(own, Hours.of(own), [fault])

    assert marked.tolist() == [False, False, True, False, False, False, False, False]


def test_a_sensor_one_excerpt_keeps_none_of_does_not_hide_a_siblings_fault_row() -> None:
    values = 10.0 + np.arange(6 * 8 * 3, dtype=np.float64).reshape(6 * 8, 3)
    # The excerpt keeps no reading of its last sensor; the fault's excerpt holds them.
    kept = values.copy()
    kept[:, 2] = np.nan
    own = excerpt(kept, fitted_rows=6 * 6, event_rows=(6 * 6, 6 * 8 - 1))
    fault_values = np.full((6 * 8, 3), 99.0)
    fault_values[40] = values[6 * 2 + 3]
    fault = excerpt(fault_values, fitted_rows=6 * 6, event_rows=(38, 45))
    other = fault_values.copy()
    other[40, 0] += 1.0
    apart = excerpt(other, fitted_rows=6 * 6, event_rows=(38, 45))

    marked = sibling_hours(own, Hours.of(own), [fault, apart])

    assert marked.tolist() == [False, False, True, False, False, False, False, False]
    assert not sibling_hours(own, Hours.of(own), [apart]).any()
    assert not sibling_hours(own, Hours.of(own), []).any()


def test_a_sensor_the_fault_s_excerpt_keeps_none_of_does_not_hide_its_rows() -> None:
    values = 10.0 + np.arange(6 * 8 * 3, dtype=np.float64).reshape(6 * 8, 3)
    # Readings the file does not hold, in both excerpts alike, and a row that holds none.
    values[6 * 2 + 3, 1] = np.nan
    values[6 * 4] = np.nan
    own = excerpt(values, fitted_rows=6 * 6, event_rows=(6 * 6, 6 * 8 - 1))
    fault_values = np.full((6 * 8, 3), 99.0)
    fault_values[40] = values[6 * 2 + 3]
    fault_values[41] = values[6 * 4]
    fault_values[:, 2] = np.nan
    fault = excerpt(fault_values, fitted_rows=6 * 6, event_rows=(38, 45))

    marked = sibling_hours(own, Hours.of(own), [fault])

    # The row that holds no reading is no one's row.
    assert marked.tolist() == [False, False, True, False, False, False, False, False]


def test_a_fault_s_excerpt_with_no_reading_marks_no_hour() -> None:
    values = 10.0 + np.arange(6 * 8 * 2, dtype=np.float64).reshape(6 * 8, 2)
    own = excerpt(values, fitted_rows=6 * 6, event_rows=(6 * 6, 6 * 8 - 1))
    empty = excerpt(np.full((6 * 8, 2), np.nan), fitted_rows=6 * 6, event_rows=(38, 45))

    assert not sibling_hours(own, Hours.of(own), [empty]).any()


def test_a_turbines_other_faults_are_its_siblings() -> None:
    own = Event("C", 1, 12, False, 0, 1)
    every = [own, Event("C", 2, 12, True, 0, 1), Event("C", 3, 12, False, 0, 1)]
    every += [Event("C", 4, 13, True, 0, 1)]

    assert [e.event for e in faults_beside(own, every)] == [2]


def test_a_reading_that_judges_takes_answers_that_say_its_commit_and_their_source(
    tmp_path: Path,
) -> None:
    said: dict[str, Any] = {"answers": np.zeros((4, 2)), "commit": COMMIT, "hourly_sha256": "d1"}
    np.savez_compressed(tmp_path / "answers-A-1.npz", dirty=False, form="model", **said)
    np.savez_compressed(tmp_path / "answers-A-2.npz", dirty=True, form="model", **said)
    np.savez_compressed(tmp_path / "answers-A-6.npz", dirty=False, **said)
    np.savez_compressed(tmp_path / "answers-A-3.npz", answers=np.ones((4, 2)))
    np.savez_compressed(
        tmp_path / "answers-A-4.npz", answers=np.ones((4, 2)), commit=COMMIT, dirty=False
    )
    np.savez_compressed(tmp_path / "answers-A-5.npz", answers=np.ones((4, 2)), hourly_sha256="d1")
    held = Answers(tmp_path, "answers", commit=COMMIT)

    assert held.of("A-1", [], ["d1"]).shape == (4, 2)
    with pytest.raises(ValueError, match=r"A-2: the answers in .+ are of another commit"):
        held.of("A-2", [], ["d1"])
    with pytest.raises(ValueError, match=r"A-1: the answers in .+ are of another commit"):
        Answers(tmp_path, "answers", commit="d" * 40).of("A-1", [], ["d1"])
    # A file that does not say where it comes from, from what, or in which form judges nothing.
    for label in ("A-3", "A-4", "A-5", "A-6"):
        with pytest.raises(ValueError, match="do not say what they were answered from and at"):
            held.of(label, [], ["d1"])
    # A trial holds to no commit and takes them all.
    assert Answers(tmp_path, "answers").of("A-3", []).sum() == 8.0
    assert Answers(tmp_path, "answers").of("A-2", [], ["d1"]).shape == (4, 2)


def test_a_model_in_the_trees_seat_is_handed_the_other_turbines_hours_each_once() -> None:
    draws = np.random.default_rng(0)
    first = draws.normal(size=(50, 3)), draws.normal(size=(50, 2))
    second = draws.normal(size=(40, 3)), draws.normal(size=(40, 2))
    # A row whose conditions are not whole, one no temperature is scored in, and one scored in
    # one temperature alone; then the first excerpt's last ten hours again, as its year's.
    first[0][3, 1] = np.nan
    first[1][5] = np.nan
    first[1][7, 0] = np.nan
    again = first[0][40:], first[1][40:]

    features, values = fleet_table(
        [first[0], second[0], again[0]], [first[1], second[1], again[1]], 1000, 1, "A-1"
    )

    assert features.shape == (50 + 40 - 2, 3)
    assert values.shape == (88, 2)
    assert np.isfinite(features).all()
    assert np.isnan(values[:, 0]).sum() == 1
    # In the order the hours were read: the first excerpt's, then the second's.
    assert np.array_equal(features[0], first[0][0])
    assert np.array_equal(features[-1], second[0][-1])


def test_an_hour_two_excerpts_share_is_handed_once_though_one_keeps_none_of_a_sensor() -> None:
    draws = np.random.default_rng(2)
    features, targets = draws.normal(size=(30, 3)), draws.normal(size=(30, 2))
    # One hour lacks its first sensor's reading: the sensor is held, and still compared.
    targets[3, 0] = np.nan
    # A second excerpt of the turbine holds the last ten hours again, without its second sensor.
    again = targets[20:].copy()
    again[:, 1] = np.nan

    kept_rows, values = fleet_table(
        [features, features[20:], features[:0]],
        [targets, again, targets[:0]],
        1000,
        1,
        "A-1",
    )

    assert kept_rows.shape == (30, 3)
    # The hour is kept with what the excerpt that holds the sensor reads of it.
    assert np.array_equal(values, targets, equal_nan=True)
    # And so whichever excerpt is read first, and whatever is read after them.
    turned, held = fleet_table(
        [features[20:], features, features[:5]], [again, targets, targets[:5]], 1000, 1, "A-1"
    )
    # Each kept hour stands where its own excerpt was read.
    assert np.array_equal(turned, features)
    assert np.array_equal(held, targets, equal_nan=True)
    # Two hours alike but in the sensor both excerpts hold are two hours.
    other = again.copy()
    other[:, 0] += 1.0
    apart, _ = fleet_table(
        [features, features[20:], features[:0]], [targets, other, targets[:0]], 1000, 1, "A-1"
    )
    assert len(apart) == 40


def test_a_table_longer_than_asked_keeps_the_rows_the_seed_ranks_first_for_the_excerpt() -> None:
    draws = np.random.default_rng(1)
    features, targets = [draws.normal(size=(300, 3))], [draws.normal(size=(300, 2))]

    kept_rows, values = fleet_table(features, targets, 100, 1, "A-1")
    again, _ = fleet_table(features, targets, 100, 1, "A-1")
    other, _ = fleet_table(features, targets, 100, 1, "A-2")
    reseeded, _ = fleet_table(features, targets, 100, 2, "A-1")

    assert kept_rows.shape == (100, 3)
    assert values.shape == (100, 2)
    assert np.array_equal(kept_rows, again)
    assert not np.array_equal(kept_rows, other)
    assert not np.array_equal(kept_rows, reseeded)
    # Still in the order read: each kept row lies after the one before it.
    places = [int(np.flatnonzero((features[0] == row).all(axis=1))[0]) for row in kept_rows]
    assert places == sorted(places)


def test_a_trial_writes_the_checks_and_the_turns_without_lifts_and_judges_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trees = planned_files(tmp_path)
    out = tmp_path / "read"
    main(reading_arguments(trees, out, "ridge_720:median_720"))
    capsys.readouterr()

    main([*reading_arguments(trees, out, "ridge_720:median_720", trial=True), "--power", "20"])

    # The earlier verdict is gone, and nothing printed or written says how the model reads.
    assert sorted(path.name for path in out.iterdir()) == ["checks.csv", "inputs.csv", "turns.csv"]
    assert "model_lift" not in kept(out / "turns.csv")[0]
    printed = capsys.readouterr().out
    assert "a trial:" in printed
    assert "lead" not in printed


def test_a_reading_that_judges_names_the_declarations_commit_and_runs_on_a_clean_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trees = planned_files(tmp_path)
    out = tmp_path / "read"
    plain = ["read", "--trees", str(trees), "--plan", str(trees), "--out", str(out)]
    plain += ["--compare", "ridge_720:median_720"]

    for flags in ([], ["--commit", ""], ["--commit", COMMIT, "--trial"]):
        with pytest.raises(SystemExit) as stopped:
            main([*plain, *flags])
        assert stopped.value.code == 2

    def changed(trial: bool) -> tuple[str, bool]:
        if not trial:
            raise SystemExit("a tracked file differs from the commit")
        return COMMIT, True

    monkeypatch.setattr(turns, "clean_source", changed)
    with pytest.raises(SystemExit, match="a tracked file differs"):
        main([*plain, "--commit", COMMIT])
    assert not out.exists()
    main([*plain, "--trial", "--resamples", "200"])
    assert {r["input"]: r["value"] for r in kept(out / "inputs.csv")}["read at"].endswith(
        "with changes"
    )


def test_a_forecasters_form_is_read_beside_the_ridge_of_its_own_stretch(tmp_path: Path) -> None:
    arguments = reading_arguments(tmp_path, tmp_path / "read", "reference-720:ridge_168")

    with pytest.raises(SystemExit, match="reference-720 is read beside ridge_720"):
        main([*arguments, "--answers", f"reference-720={tmp_path}"])
    with pytest.raises(SystemExit, match="reference-long names no reference form"):
        main([*reading_arguments(tmp_path, tmp_path / "read", "reference-long:ridge_720")])
    # A model the reading builds itself is not taken from outside under its name.
    built = reading_arguments(tmp_path, tmp_path / "read", "ridge_168:median_168")
    with pytest.raises(SystemExit, match="ridge_168 is built by the reading"):
        main([*built, "--answers", f"ridge_168={tmp_path}"])

    assert not (tmp_path / "read").exists()


def test_the_first_segment_begins_where_a_forecasters_longest_stretch_is_whole() -> None:
    def whole(first: int) -> bool:
        frame = Frame(first + SEGMENT, SEGMENT)
        return all(stretch_end(frame, hour) >= SEGMENT for hour in range(first, first + SEGMENT))

    # A stretch of a segment's hours ends a week before the segment, moved back to the hour of
    # the day of the hour answered: an hour earlier and some hour's stretch begins before the
    # excerpt does.
    assert whole(STRETCH_FIRST)
    assert not whole(STRETCH_FIRST - 1)


def test_answers_are_held_to_the_hours_the_form_and_the_table_they_say_they_come_from(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    siblings = np.load(trees / "siblings.npz")["A-1"]
    held = dict(np.load(trees / "extra" / "answers-A-1.npz"))
    hours = (trees / "hourly-A-1.npz").read_bytes()
    named = {"extra": Answers(trees / "extra", "answers", "extra", COMMIT)}

    def saved_with(**fields: Any) -> None:
        every: dict[str, Any] = held | fields
        np.savez_compressed(trees / "extra" / "answers-A-1.npz", **every)

    assert "extra" in year_of(trees, first_row(trees), siblings, ("extra",), named).residuals
    # Answered with another mask of the sibling's fault hours, or from other hours.
    saved_with(hourly_sha256=hashlib.sha256(hours + (~siblings).tobytes()).hexdigest())
    with pytest.raises(ValueError, match=r"A-1: the answers in .+ are of other hours"):
        year_of(trees, first_row(trees), siblings, ("extra",), named)
    # A tabular model's answers say the hours and the table: held to with the tables named.
    np.savez_compressed(trees / "table-A-1.npz", features=np.zeros((3, 3)), values=np.zeros((3, 4)))
    tabled = hashlib.sha256(hours + (trees / "table-A-1.npz").read_bytes()).hexdigest()
    saved_with(hourly_sha256=tabled)
    with pytest.raises(ValueError, match="are of other hours or another table"):
        year_of(trees, first_row(trees), siblings, ("extra",), named)
    assert "extra" in year_of(trees, first_row(trees), siblings, ("extra",), named, trees).residuals
    # Answers in one form are no other model's.
    other = {"other": Answers(trees / "extra", "answers", "other", COMMIT)}
    with pytest.raises(ValueError, match=r"A-1: the answers in .+ are extra's, not other's"):
        year_of(trees, first_row(trees), siblings, ("other",), other, trees)


def test_an_earlier_verdict_does_not_outlive_a_reading_that_cannot_read_its_answers(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    out = tmp_path / "read"
    arguments = reading_arguments(trees, out, "extra:median_720")
    main([*arguments, "--answers", f"extra={trees / 'extra'}"])
    assert (out / "floor.csv").exists()
    held = dict(np.load(trees / "extra" / "answers-A-1.npz"))
    moved: dict[str, Any] = held | {"starts": held["starts"] + 24}
    np.savez_compressed(trees / "extra" / "answers-A-1.npz", **moved)

    with pytest.raises(ValueError, match="are of other segments"):
        main([*arguments, "--answers", f"extra={trees / 'extra'}"])

    # What the reading that stopped was asked for, and nothing of the one before it.
    assert [path.name for path in out.iterdir()] == ["inputs.csv"]


def test_a_table_holds_the_fitted_hours_of_the_excerpts_named_for_it_and_how_it_was_drawn(
    tmp_path: Path,
) -> None:
    trees = planned_files(tmp_path)
    with (trees / "years.csv").open(newline="") as handle:
        plan = list(csv.DictReader(handle))[:2]
    others = {"A-1": ["A-2", "B-3"], "A-2": ["A-1"]}

    write_tables(plan, others, trees, tmp_path / "tables", most=6000, seed=3)

    first, second = (
        np.load(tmp_path / "tables" / f"table-{label}.npz") for label in ("A-1", "A-2")
    )
    assert (int(first["rows"]), int(first["seed"])) == (6000, 3)
    assert first["features"].shape == (6000, 3)
    assert second["features"].shape == (FITTED, 3)
    # Every row is a fitted hour of an excerpt named, and none is the excerpt's own.
    named = np.concatenate(
        [np.load(trees / f"hourly-{o}.npz")["features"][:FITTED] for o in others["A-1"]]
    )
    own = np.load(trees / "hourly-A-1.npz")["features"]
    rows = {row.tobytes() for row in first["features"]}
    assert rows <= {row.tobytes() for row in named}
    assert not rows & {row.tobytes() for row in own}
    after = np.load(trees / "hourly-A-1.npz")["features"][FITTED:]
    assert not {row.tobytes() for row in second["features"]} & {row.tobytes() for row in after}
    # Another seed draws other rows.
    write_tables(plan[:1], others, trees, tmp_path / "again", most=6000, seed=4)
    again = np.load(tmp_path / "again" / "table-A-1.npz")["features"]
    assert not np.array_equal(again, first["features"])


def test_rows_alike_in_their_conditions_and_apart_in_a_temperature_are_two_rows() -> None:
    features = np.ones((4, 3))
    targets = np.asarray([[1.0, 2.0], [1.0, 2.0], [1.0, 3.0], [1.0, np.nan]])

    kept_rows, values = fleet_table([features], [targets], 100, 1, "A-1")

    assert kept_rows.shape == (3, 3)
    assert values[:, 1].tolist()[:2] == [2.0, 3.0]
    assert np.isnan(values[2, 1])


def test_months_that_carry_over_confirm_more_of_nothing_than_months_apart() -> None:
    groups = unbalanced((0.0, 0.05, 0.02), 0.0, seed=1)
    spreads = (0.0, 0.05, 0.02)

    plain = confirmed_share(groups, spreads, 0.0, draws=300, resamples=200)
    carried_over = confirmed_share(groups, spreads, 0.0, carry=0.8, draws=300, resamples=200)

    # Months drawn one by one hide what a level carried over adds: more is confirmed of nothing.
    assert plain <= 0.03
    assert carried_over > plain + 0.03
    # Drawn by half-years, less of it is hidden.
    by_half_years = confirmed_share(
        groups, spreads, 0.0, carry=0.8, months=HALF_YEAR, draws=300, resamples=200
    )
    assert by_half_years < carried_over - 0.02


def test_a_months_level_is_one_for_every_turbine_read_in_it() -> None:
    cells = tuple(
        CrossedCell(unit=UnitKey(f"A-{unit}"), occasion=f"A/0/{month}", windows=1, sums=(0.0,))
        for unit in range(10)
        for month in range(6)
    )
    groups = [CrossedUnits(group="A", members=("beside",), cells=cells)]

    # A month that lifts every turbine alike is not averaged away by reading ten of them: over
    # six months a lead of 0.05 is seldom confirmed where the months spread by 0.08.
    assert confirmed_share(groups, (0.0, 0.08, 0.0), 0.05, draws=200, resamples=200) < 0.5


def test_a_turbine_read_on_many_temperatures_weighs_as_one_in_what_must_hold() -> None:
    level: tuple[float, ...] = (0.5, 0.5, 0.5)
    apart: dict[str, tuple[float, ...]] = {"model": (0.8, 0.8, 0.8), "control": level, TREES: level}
    alike: dict[str, tuple[float, ...]] = {"model": level, "control": level, TREES: level}
    lifts = {"model": 0.2, "control": 0.1, TREES: 0.3}
    turns_of_farm = [turn("A-0", "A/0/0", lifts, nulls=apart) for _ in range(30)]
    turns_of_farm += [
        turn(f"A-{unit}", f"A/0/{month}", lifts, nulls=alike)
        for unit in range(1, 4)
        for month in range(2)
    ]

    checks = gates(turns_of_farm, "model", "control", {"A": 36})

    # One turbine of four reads 0.3 apart: 0.075 over the turbines, 0.25 over the turns.
    week = next(c for c in checks if c["check"] == "statistic without a rise beside control")
    assert week["value"] == pytest.approx(0.075)
    assert all(c["passed"] for c in checks)


def test_an_occasion_of_half_a_year_holds_the_months_of_one_clock_that_lie_in_it() -> None:
    lifts = [("A/0/1", 0.10), ("A/0/5", 0.30), ("A/0/7", 0.50), ("A/1/5", 0.70), ("A/0/-1", 0.90)]
    read = [turn("A-1", month, {"model": lift, "control": 0.0}) for month, lift in lifts]
    read += [turn("A-2", "A/0/1", {"model": 0.2, "control": 0.0})]

    by_month = crossed(read, "model", "control")
    by_half_year = crossed(read, "model", "control", months=HALF_YEAR)

    assert len(by_month[0].cells) == 6
    cells = {(str(cell.unit), cell.occasion): -cell.sums[0] for cell in by_half_year[0].cells}
    # Months 1 and 5 share a half-year, month 7 lies in the next, the month before the clock's
    # first in the one before it, and another clock's months are its own.
    assert cells == {
        ("A-1", "A/0/0"): pytest.approx(0.20),
        ("A-1", "A/0/1"): pytest.approx(0.50),
        ("A-1", "A/1/0"): pytest.approx(0.70),
        ("A-1", "A/0/-1"): pytest.approx(0.90),
        ("A-2", "A/0/0"): pytest.approx(0.20),
    }
    held = compared(read, "model", "control", months=HALF_YEAR, resamples=200)
    assert (held.months, held.occasions, held.row()["occasion_months"]) == (6, 4, 6)
