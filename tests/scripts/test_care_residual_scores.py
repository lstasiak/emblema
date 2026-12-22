"""Score files from residuals: what a rerun of the trees must reproduce of the run read."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_excerpts import ROTOR_SPEED
from scripts.care_known_truth import unread
from scripts.care_normal_behaviour_scores import (
    FAMILY,
    FLEET,
    ridge_fit,
    scored,
    temperature_answers,
)
from scripts.care_residual_scores import (
    DAYS,
    MOST_FOLLOWING,
    ErrorRow,
    PlaceboRow,
    added_families,
    appended,
    behaviour_family,
    daily_departures,
    departure_families,
    differences,
    error_level,
    error_rows,
    excerpt_means,
    held_of,
    placebo_pair,
    placebo_reading,
    placebo_starts,
    placebo_statistic,
    ratio_over_turbines,
    refuse_uneven,
    residual_departures,
    series_of,
    stand_in,
    unread_by_hour,
    without,
)
from tests.scripts.test_care_normal_behaviour_scores import FITTED, hourly

DAY_HOURS, DAY_FITTED = 24 * 7 * 12, 24 * 7 * 10


def residuals(seed: int = 4, *, step_from: int | None = None) -> NDArray[np.float64]:
    """Three temperatures' residuals; from ``step_from`` the first stands two deviations higher."""
    values = np.random.default_rng(seed).standard_normal((DAY_HOURS, 3))
    if step_from is not None:
        values[step_from:, 0] += 2.0
    return values


def files() -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[Any]], dict[str, NDArray[Any]]]:
    """A score file as a run writes it, the answers kept beside it and the hours it read."""
    read = hourly()
    answered = temperature_answers(read, [hourly(3)], ridge_fit, seed=1)
    scores = scored(answered, read)
    names = sorted(scores)
    assert answered.fleet is not None
    stored = {
        "arms": np.asarray(names),
        "scores": np.stack([scores[name] for name in names]).astype(np.float32),
        "fitted": np.asarray(FITTED),
        "first": np.asarray(FITTED + 10),
        "last": np.asarray(FITTED + 40),
        "explained": answered.shares,
    }
    answers = {"own": answered.own, "fleet": answered.fleet}
    return stored, answers, {"targets": read.targets, "fitted": np.asarray(FITTED)}


def test_a_rerun_equal_to_the_bit_with_answers_that_reproduce_it_differs_in_nothing() -> None:
    stored, answers, hours = files()

    assert differences(stored, dict(stored), answers, hours) == []


def test_a_rerun_apart_in_a_score_or_a_share_is_named() -> None:
    stored, answers, hours = files()
    rerun = dict(stored)
    rerun["scores"] = stored["scores"].copy()
    rerun["scores"][0, 5] = np.nextafter(rerun["scores"][0, 5], np.float32(np.inf))
    rerun["explained"] = stored["explained"] + 1e-12

    assert differences(stored, rerun, answers, hours) == ["explained", "scores"]


def test_answers_that_do_not_give_the_stored_scores_are_named_by_family() -> None:
    stored, answers, hours = files()
    fleet = answers["fleet"].copy()
    fleet[FITTED + 20] -= 50.0
    moved = {"own": answers["own"], "fleet": fleet}

    found = differences(stored, dict(stored), moved, hours)

    assert found == [f"{FLEET}/max from the answers", f"{FLEET}/mean from the answers"]


def test_answers_without_the_farms_model_are_named() -> None:
    stored, answers, hours = files()

    found = differences(stored, dict(stored), {"own": answers["own"]}, hours)

    assert found == ["answers: no fleet"]
    assert f"{FAMILY}/max" in [str(arm) for arm in stored["arms"]]


def test_a_level_the_hours_hide_in_their_noise_departs_over_the_day() -> None:
    plain = residuals(step_from=DAY_FITTED)
    days_after = slice(DAY_FITTED + 24, DAY_FITTED + 72)

    daily = daily_departures(plain, DAY_FITTED)["max-day-7d"]
    hourly = residual_departures(plain, DAY_FITTED)["max-window-6h"]

    assert set(daily_departures(plain, DAY_FITTED)) == {
        f"{r}-day-{d}d" for r in ("max", "mean") for d in DAYS
    }
    assert np.nanmedian(daily[days_after]) > 2 * np.nanmedian(daily[:DAY_FITTED])
    assert np.nanmedian(hourly[days_after]) < 1.5 * np.nanmedian(hourly[:DAY_FITTED])


def test_a_day_with_fewer_than_18_of_its_hours_holds_nothing() -> None:
    values = residuals()
    values[:, 1:] = np.nan
    values[500:507, 0] = np.nan  # seven hours: the days over them hold 17

    scores = daily_departures(values, DAY_FITTED)["max-day-7d"]

    assert np.isnan(scores[506:524]).all()
    assert np.isfinite(scores[524])


def test_a_day_of_fewer_hours_departs_by_its_mean_and_not_by_how_many_it_holds() -> None:
    values = np.full((DAY_HOURS, 1), 2.0)
    values[1500:1506, 0] = np.nan  # six hours: the days over them hold 18

    scores = daily_departures(values, DAY_FITTED)["max-day-7d"]

    # The level never moves, so nothing departs, the days of 18 hours among them.
    assert (scores[1505:1529] == 0.0).all()


def test_nothing_of_the_scored_window_moves_a_fitted_hours_departure() -> None:
    plain, moved = residuals(), residuals()
    moved[DAY_FITTED:] += 7.0

    for detector in (residual_departures, daily_departures):
        before, after = detector(plain, DAY_FITTED), detector(moved, DAY_FITTED)
        for name, series in before.items():
            assert np.array_equal(series[:DAY_FITTED], after[name][:DAY_FITTED], equal_nan=True)


def test_a_residuals_hourly_departures_are_the_six_of_the_hours_summary() -> None:
    scores = residual_departures(residuals(), DAY_FITTED)

    assert set(scores) == {f"{r}-window-{s}h" for r in ("max", "mean") for s in (6, 24, 72)}


def test_a_models_families_are_its_behaviour_and_its_residuals_departures() -> None:
    read = hourly()
    answered = temperature_answers(read, [hourly(3)], ridge_fit, seed=1)

    behaviour = behaviour_family("chronos2_day", answered.own, read)
    departures = departure_families("chronos2_day", read.targets - answered.own, read.fitted)

    assert set(behaviour) == {"chronos2_day/max", "chronos2_day/mean"}
    assert {name.split("/")[0] for name in departures} == {
        "chronos2_day_departures",
        "chronos2_day_daily",
    }
    # A forecaster is scored as the trees' own family is.
    assert np.array_equal(
        behaviour["chronos2_day/max"], scored(answered, read)[f"{FAMILY}/max"], equal_nan=True
    )


def test_an_answer_of_an_hour_whose_input_holds_a_stop_is_not_scored_and_scales_nothing() -> None:
    read = hourly()
    answers = temperature_answers(read, [], ridge_fit, seed=1).own
    held = np.zeros(len(read.targets), dtype=np.bool_)
    held[1000:1060] = True
    echoing = answers.copy()
    echoing[held] += 40.0

    def families(given: np.ndarray) -> dict[str, np.ndarray]:
        left = unread(given, held)
        return behaviour_family("f", left, read) | departure_families(
            "f", read.targets - left, read.fitted
        )

    plain, echoed = families(answers), families(echoing)

    for name, series in plain.items():
        assert np.array_equal(series, echoed[name], equal_nan=True), name
    assert np.isnan(plain["f/mean"][held]).all()
    assert np.isnan(plain["f_departures/max-window-6h"][held]).all()


def test_a_reading_adds_the_forecaster_the_trees_on_its_hours_and_the_trees_departures() -> None:
    read = hourly()
    answered = temperature_answers(read, [hourly(3)], ridge_fit, seed=1)
    assert answered.fleet is not None
    held = np.zeros(len(read.targets), dtype=np.bool_)
    held[1000:1060] = True

    added = added_families("day", answered.own, answered.fleet, read, held)

    assert {name.split("/")[0] for name in added} == {
        "chronos2_day",
        "chronos2_day_departures",
        "chronos2_day_daily",
        "trees_fleet_as_read",
        "trees_fleet_departures",
        "trees_fleet_daily",
    }
    # The forecaster and the trees set beside it read the same hours, none a stop holds; the
    # trees' departures read every hour of theirs.
    for name in ("chronos2_day/mean", "trees_fleet_as_read/mean"):
        assert np.isnan(added[name][held]).all(), name
        assert np.isfinite(added[name][~held]).all(), name
    assert np.isnan(added["chronos2_day_departures/max-window-6h"][held]).all()
    assert np.isfinite(added["trees_fleet_departures/max-window-6h"][1010:1060]).all()
    # Handed the trees' answers, the forecaster's family is the trees' on its hours.
    same = added_families("day", answered.fleet, answered.fleet, read, held)
    assert np.array_equal(same["chronos2_day/max"], same["trees_fleet_as_read/max"], equal_nan=True)


def test_a_variants_stops_are_read_from_the_rotors_speed_among_what_it_is_handed() -> None:
    hours, temperatures = 400, 3
    context = np.full((hours, temperatures + 5), 10.0)
    context[100:110, temperatures + ROTOR_SPEED] = 0.0
    context[200:210, temperatures + 1] = 0.0  # the power falls, the rotor turns: no stop
    handed = {
        "context": context,
        "targets": np.zeros((hours, temperatures)),
        "fitted": np.asarray(300),
    }

    assert np.flatnonzero(held_of(handed, "hour")).tolist() == list(range(100, 110 + 47))
    assert np.flatnonzero(held_of(handed, "day")).tolist() == list(range(100, 110 + 71))


def test_arms_are_added_in_name_order_and_a_clash_or_another_length_is_refused() -> None:
    stored, _, _ = files()
    hours = stored["scores"].shape[1]

    laid = appended(stored, {"a_new/max": np.ones(hours), "a_new/mean": np.zeros(hours)})

    assert [str(arm) for arm in laid["arms"]][:2] == ["a_new/max", "a_new/mean"]
    assert laid["scores"].dtype == np.float32
    assert np.array_equal(laid["scores"][2:], stored["scores"], equal_nan=True)
    assert laid["explained"] is stored["explained"]
    with pytest.raises(ValueError, match="already holds"):
        appended(stored, {f"{FAMILY}/max": np.ones(hours)})
    with pytest.raises(ValueError, match="not over"):
        appended(stored, {"a_new/max": np.ones(hours - 1)})


def test_a_family_left_out_takes_its_arms_and_their_scores() -> None:
    stored, _, _ = files()

    kept = without(stored, [FLEET])

    assert [str(arm) for arm in kept["arms"]] == [f"{FAMILY}/max", f"{FAMILY}/mean"]
    assert np.array_equal(kept["scores"], stored["scores"][:2], equal_nan=True)


def test_excerpts_of_different_arms_or_a_family_of_one_arm_are_refused() -> None:
    refuse_uneven({"A-1": ["f/a", "f/b", "availability"], "A-2": ["availability", "f/b", "f/a"]})
    with pytest.raises(ValueError, match="different arms"):
        refuse_uneven({"A-1": ["f/a", "f/b"], "A-2": ["f/a", "f/c"]})
    with pytest.raises(ValueError, match="one arm"):
        refuse_uneven({"A-1": ["f/a", "f/b", "g/a"], "A-2": ["f/a", "f/b", "g/a"]})


def rows_at(ratios: dict[tuple[str, int], float]) -> list[ErrorRow]:
    """Two excerpts a turbine, three temperatures each, the forecaster off by ``ratios``."""
    return [
        ErrorRow(farm, turbine, f"{farm}-{turbine}-{n}", t, 100, ratio * (1.0 + t), 1.0 + t, 1.0)
        for (farm, turbine), ratio in ratios.items()
        for n in range(2)
        for t in range(3)
    ]


def test_a_forecaster_off_by_one_ratio_everywhere_reads_that_ratio_with_no_spread() -> None:
    point, low, high = ratio_over_turbines(rows_at({("A", 1): 1.2, ("A", 2): 1.2, ("C", 3): 1.2}))

    assert point == pytest.approx(1.2)
    assert low == pytest.approx(1.2)
    assert high == pytest.approx(1.2)
    assert error_level(point, low, high) == "worse"


def test_turbines_apart_give_the_geometric_mean_and_an_interval_around_it() -> None:
    ratios = {("A", 1): 1.0, ("A", 2): 1.44, ("C", 3): 1.0, ("C", 4): 1.44}

    point, low, high = ratio_over_turbines(rows_at(ratios))

    assert point == pytest.approx(1.2)
    assert low < 1.2 < high
    assert error_level(point, low, high) == "comparable"
    assert error_level(0.8, 0.7, 0.95) == "better"


def test_an_error_is_taken_over_the_fitted_hours_every_model_answers_none_left_out() -> None:
    targets = np.tile(np.r_[5.0, 6.0][:, None], (5, 2))
    answers = {kind: np.full((10, 2), 4.0) for kind in ("forecaster", "fleet", "own")}
    answers["forecaster"][:, 1] = np.r_[5.0, 4.0].repeat(5)
    answers["fleet"][2, 0] = np.nan
    left_out = np.zeros(10, dtype=np.bool_)
    left_out[3] = True

    rows = error_rows("B", 7, "B-1", targets, 8, answers, left_out)

    assert [(r.temperature, r.hours) for r in rows] == [(0, 6), (1, 7)]
    # The fleet's answer is off by a constant, which no score reads: about its median three of
    # the seven hours held lie a degree away, as the targets swing.
    assert rows[1].fleet == pytest.approx(3 / 7)


def test_an_answer_off_by_a_constant_misses_no_more_than_the_same_answer() -> None:
    targets = np.random.default_rng(5).standard_normal((50, 1))
    answers = dict.fromkeys(("forecaster", "fleet", "own"), targets * 0.5)
    answers["fleet"] = answers["fleet"] + 3.0

    (row,) = error_rows("C", 1, "C-1", targets, 50, answers, np.zeros(50, dtype=np.bool_))

    assert row.fleet == pytest.approx(row.forecaster)


def test_the_stand_in_is_the_trees_answers_moved_on() -> None:
    fleet = np.arange(12.0).reshape(6, 2)

    moved = stand_in(fleet, 2)

    assert np.array_equal(moved[2:], fleet[:4])


def test_an_hours_unread_share_is_of_its_rows_and_an_hour_without_rows_is_unread() -> None:
    row_hour = np.asarray([0, 0, 0, 0, 2, 2], dtype=np.int64)
    row_read = np.asarray([True, True, False, True, False, False], dtype=np.bool_)

    assert unread_by_hour(row_hour, row_read, 3).tolist() == [0.25, 1.0, 1.0]


def test_placebos_lie_in_the_fitted_year_none_over_a_blocked_hour_in_the_seeds_order() -> None:
    blocked = np.zeros(400, dtype=np.bool_)
    blocked[100:150] = True

    starts = placebo_starts(300, 40, blocked, "C-1", seed=1)

    assert len(starts) == 5
    assert all(0 <= s <= 260 and not blocked[s : s + 40].any() for s in starts)
    assert starts == placebo_starts(300, 40, blocked, "C-1", seed=1)
    assert starts != placebo_starts(300, 40, blocked, "C-1", seed=2)


def test_a_placebo_that_stands_above_its_year_reads_beyond_it() -> None:
    scores = np.random.default_rng(3).random(2000)
    scores[700:760] += 2.0

    high = placebo_statistic(scores, 700, 60, 2000)
    plain = placebo_statistic(scores, 1200, 60, 2000)

    assert high == 1.0
    assert plain is not None
    assert plain < 0.95


def placebo_rows(
    statistic: Callable[[int, bool, float], float], arm: str = "x/mean"
) -> list[PlaceboRow]:
    """Eight excerpts a farm, two a turbine, five placebos each; every other excerpt a fault's."""
    rows = []
    for farm in ("A", "B"):
        for n in range(8):
            anomaly = n % 2 == 0
            for start in range(5):
                unread = ((n * 7 + start * 3) % 11) / 11.0
                rows.append(
                    PlaceboRow(
                        farm,
                        n // 2,
                        f"{farm}-{n}",
                        anomaly,
                        arm,
                        start,
                        statistic(n * 5 + start, anomaly, unread),
                        unread,
                    )
                )
    return rows


def test_a_placebo_free_of_stops_and_labels_follows_neither() -> None:
    draws = np.random.default_rng(11)

    reading = placebo_reading(placebo_rows(lambda k, a, u: float(draws.random())), "x/mean")

    assert reading["follows"] is False
    assert float(str(reading["chance"])) > 0.05


def test_a_placebo_that_follows_its_unread_rows_or_its_label_is_said_to() -> None:
    draws = np.random.default_rng(11)

    stops = placebo_reading(placebo_rows(lambda k, a, u: u + 0.05 * draws.random()), "x/mean")
    half = placebo_reading(placebo_rows(lambda k, a, u: u + 2.0 * draws.random()), "x/mean")
    labels = placebo_reading(
        placebo_rows(lambda k, a, u: (0.8 if a else 0.2) + 0.05 * draws.random()), "x/mean"
    )

    assert stops["follows"] is True
    assert float(str(stops["following"])) > 0.9
    assert MOST_FOLLOWING < float(str(half["following"])) < 0.8
    assert half["follows"] is True
    assert labels["follows"] is False
    assert labels["area"] == 1.0
    assert float(str(labels["chance"])) < 0.05


def test_two_detectors_lifted_alike_by_the_labels_do_not_differ_on_placebos() -> None:
    draws = np.random.default_rng(5)

    def lifted(k: int, anomaly: bool, unread: float) -> float:
        return (0.7 if anomaly else 0.3) + 0.1 * float(draws.random())

    rows = placebo_rows(lifted, "one/mean") + placebo_rows(lifted, "other/mean")

    pair = placebo_pair(rows, "one/mean", "other/mean")

    # Each reads the labels where no fault is, as an event's length makes a reading do; the
    # pair, read on the same hours, shows no difference.
    assert placebo_reading(rows, "one/mean")["area"] == 1.0
    assert pair["excerpts"] == 16
    assert abs(float(str(pair["difference"]))) < 0.05
    assert pair["differs"] is False


def test_a_detector_that_alone_reads_the_labels_differs_from_its_pair_on_placebos() -> None:
    draws = np.random.default_rng(5)
    rows = placebo_rows(
        lambda k, a, u: (0.9 if a else 0.1) + 0.05 * float(draws.random()), "one/mean"
    ) + placebo_rows(
        lambda k, a, u: (0.1 if a else 0.9) + 0.05 * float(draws.random()), "other/mean"
    )

    pair = placebo_pair(rows, "one/mean", "other/mean")

    assert pair["difference"] == 1.0
    assert pair["differs"] is True


def test_a_pair_is_read_on_the_excerpts_both_give_a_statistic() -> None:
    draws = np.random.default_rng(5)
    rows = placebo_rows(lambda k, a, u: float(draws.random()), "one/mean") + [
        row
        for row in placebo_rows(lambda k, a, u: float(draws.random()), "other/mean")
        if row.excerpt not in ("A-0", "B-3")
    ]

    assert placebo_pair(rows, "one/mean", "other/mean")["excerpts"] == 14
    assert set(excerpt_means(rows, "other/mean")) == {
        f"{farm}-{n}" for farm in "AB" for n in range(8)
    } - {"A-0", "B-3"}


def test_a_score_files_series_are_named_by_detector() -> None:
    stored, _, _ = files()

    series = series_of(stored)

    assert sorted(series) == [str(arm) for arm in stored["arms"]]
    assert series[f"{FAMILY}/max"].dtype == np.float64
    assert np.array_equal(series[f"{FAMILY}/max"], stored["scores"][0], equal_nan=True)


def test_a_pair_is_judged_by_its_turbines_and_two_turbines_cannot_tell_it_apart() -> None:
    rows = [
        PlaceboRow("A", turbine, f"A-{turbine}-{n}", n % 2 == 0, arm, 0, level, 0.0)
        for turbine in (1, 2)
        for n in range(4)
        for arm, level in (
            ("one/mean", 0.9 if n % 2 == 0 else 0.1),
            ("other/mean", 0.1 if n % 2 == 0 else 0.9),
        )
    ]

    pair = placebo_pair(rows, "one/mean", "other/mean")

    # One detector reads every label and the other none, yet a turbine's excerpts are swapped
    # together: of the four ways to swap two turbines, two give as large a difference.
    assert pair["difference"] == 1.0
    assert float(str(pair["chance"])) == pytest.approx(0.5, abs=0.05)
    assert pair["differs"] is False


def test_a_cell_one_model_leaves_unanswered_is_read_for_neither() -> None:
    read = hourly()
    answered = temperature_answers(read, [hourly(3)], ridge_fit, seed=1)
    assert answered.fleet is not None
    held = np.zeros(len(read.targets), dtype=np.bool_)
    forecaster, trees = answered.fleet.copy(), answered.fleet.copy()
    # A sensor silent a while: the forecaster answers it later than the trees; and an hour
    # whose load before the trees do not know.
    forecaster[1200:1300, 0] = np.nan
    trees[1400:1420] = np.nan

    added = added_families("day", forecaster, trees, read, held)

    # Handed the trees' answers but for those cells, the forecaster's family is the trees'
    # beside it to the bit: scale, floor and score are taken from the same cells.
    for form in ("max", "mean"):
        assert np.array_equal(
            added[f"chronos2_day/{form}"], added[f"trees_fleet_as_read/{form}"], equal_nan=True
        )
    assert np.isnan(added["chronos2_day/mean"][1400:1420]).all()
    assert np.isfinite(added["trees_fleet_departures/max-window-6h"][1250:1300]).all()
