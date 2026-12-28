"""The model of normal behaviour over an excerpt: what it is fitted on and what it answers."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from scripts.care_excerpts import Event, Hours, Sensors
from scripts.care_normal_behaviour_scores import (
    FAMILY,
    FLEET,
    FOLDS,
    HOURS_PER_WEEK,
    LOADS,
    Hourly,
    answers_of,
    behaviour_scores,
    context_of,
    deviations,
    explained,
    fleet_answers,
    folds_of,
    held_to,
    held_to_spans,
    hourly_mean,
    loads_before,
    other_spans,
    others_of,
    reduced,
    ridge_fit,
    scale_of,
    temperature_answers,
)
from tests.scripts.test_care_excerpts import excerpt
from tests.support.pinned import digest_of, patterned

HOURS, FITTED = 24 * 7 * 14, 24 * 7 * 12


def hourly(seed: int = 1, *, offset_from: int | None = None) -> Hourly:
    """A temperature that follows the power, and one that follows nothing."""
    draws = np.random.default_rng(seed)
    power = draws.random(HOURS)
    features = np.column_stack([power, draws.random(HOURS)])
    followed = 30.0 + 40.0 * power + 0.5 * draws.standard_normal(HOURS)
    if offset_from is not None:
        followed[offset_from:] += 5.0
    targets = np.column_stack([followed, 10.0 + draws.standard_normal(HOURS)])
    return Hourly(features=features, targets=targets, fitted=FITTED)


class Remembering:
    """A model standing in: answers the fitted targets' mean and remembers what it was fitted on."""

    def __init__(self) -> None:
        self.fitted_on: list[np.ndarray] = []

    def __call__(
        self, rows: np.ndarray, targets: np.ndarray, seed: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        self.fitted_on.append(rows.copy())
        level = float(targets.mean())
        return lambda new: np.full(len(new), level)


def test_the_power_before_an_hour_leaves_the_hour_itself_out() -> None:
    power = np.arange(30.0)

    loads = loads_before(power)

    assert loads.shape == (30, len(LOADS))
    assert loads[10, 0] == np.mean([7.0, 8.0, 9.0])
    assert loads[29, 2] == np.mean(np.arange(5.0, 29.0))


def test_a_load_with_fewer_than_half_its_hours_is_missing() -> None:
    power = np.arange(30.0)
    power[4:9] = np.nan

    loads = loads_before(power)

    assert np.isnan(loads[0]).all()
    assert loads[2, 0] == 0.5
    assert np.isnan(loads[8, 0])
    # One of the three hours before hour 10 holds a reading, two of those before hour 11.
    assert np.isnan(loads[10, 0])
    assert loads[11, 0] == 9.5
    assert np.isnan(loads[11, 2])


def test_the_same_hours_give_the_same_load_wherever_an_excerpt_starts() -> None:
    power = np.random.default_rng(6).random(400) * 2000.0

    whole, later = loads_before(power), loads_before(power[137:])

    assert np.array_equal(later[max(LOADS) :], whole[137 + max(LOADS) :])


def test_a_stopped_turbines_rows_count_in_the_hours_mean_power() -> None:
    values = np.full((18, 3), 7.0)
    values[:, 0] = 0.0
    values[6:12, 0] = [0.0, 0.0, 0.0, 6.0, 6.0, np.nan]
    status = np.zeros(18, dtype=np.int64)
    status[6:9] = 4
    read = excerpt(values, fitted_rows=12, event_rows=(12, 17), status=status)

    means = hourly_mean(read.values[:, 0], Hours.of(read))

    assert means.tolist() == [0.0, 2.4, 0.0]


def test_the_weeks_are_dealt_to_the_folds_in_turn() -> None:
    folds = folds_of(HOURS_PER_WEEK * 13)

    assert set(folds[:HOURS_PER_WEEK]) == {0}
    assert folds[HOURS_PER_WEEK * 7] == 1
    assert sorted(set(folds)) == list(range(FOLDS))


def test_a_fitted_hour_is_answered_by_a_model_that_never_read_it() -> None:
    read = hourly()
    model = Remembering()

    answers = answers_of(read, 0, model, seed=1)

    assert len(model.fitted_on) == FOLDS + 1
    # The scored window is answered by the model of the whole fitted year.
    assert len(model.fitted_on[-1]) == FITTED
    assert all(len(rows) < FITTED for rows in model.fitted_on[:FOLDS])
    folds = folds_of(HOURS)
    for fold, rows in enumerate(model.fitted_on[:FOLDS]):
        held = read.features[:FITTED][folds[:FITTED] == fold]
        assert not (rows[:, None, :] == held[None, :50, :]).all(axis=2).any()
    assert not np.isnan(answers).any()


def test_an_hour_without_its_conditions_has_no_answer_and_is_not_fitted_on() -> None:
    read = hourly()
    read.features[100, 0] = np.nan
    read.targets[200, 0] = np.nan
    model = Remembering()

    answers = answers_of(read, 0, model, seed=1)

    assert np.isnan(answers[100])
    assert not np.isnan(answers[200])
    assert all(np.isfinite(rows).all() for rows in model.fitted_on)


def test_the_farms_model_is_fitted_on_the_other_turbines_alone_each_hour_once() -> None:
    own, other = hourly(1), hourly(2)
    model = Remembering()

    answers = fleet_answers(own, [other, other], 0, model, seed=1)

    (rows,) = model.fitted_on
    assert len(rows) == FITTED
    assert not (rows[:, None, 0] == own.features[None, :40, 0]).any()
    assert not np.isnan(answers).any()


def test_two_excerpts_of_a_turbine_starting_apart_are_fitted_on_hour_by_hour_once() -> None:
    other = hourly(2)
    apart = Hourly(features=other.features[300:], targets=other.targets[300:], fitted=FITTED - 300)
    model = Remembering()

    fleet_answers(hourly(1), [other, apart], 0, model, seed=1)

    (rows,) = model.fitted_on
    assert len(rows) == FITTED
    # In the order the hours were read, not sorted by their values.
    assert np.array_equal(rows, other.features[:FITTED])


def test_a_farms_model_reads_the_other_turbines_excerpts_alone() -> None:
    own = Event("C", 1, 12, True, 0, 1)
    every = [
        own,
        Event("C", 2, 12, False, 0, 1),
        Event("C", 3, 15, True, 0, 1),
        Event("B", 4, 7, True, 0, 1),
    ]

    assert [other.event for other in others_of(own, every)] == [3]


def test_nothing_of_the_scored_window_enters_a_model_or_its_residuals_scale() -> None:
    plain, other = hourly(), hourly(3)
    later = Hourly(features=plain.features.copy(), targets=plain.targets.copy(), fitted=FITTED)
    later.features[FITTED:] += 0.3
    later.targets[FITTED:] += 25.0

    scores, _ = behaviour_scores(plain, [other], ridge_fit, seed=1)
    moved, _ = behaviour_scores(later, [other], ridge_fit, seed=1)

    for name, series in scores.items():
        assert np.array_equal(moved[name][:FITTED], series[:FITTED], equal_nan=True), name


def test_a_ridge_answers_a_temperature_that_follows_the_power() -> None:
    read = hourly()

    answers = answers_of(read, 0, ridge_fit, seed=1)

    assert explained(answers, read.targets[:, 0], FITTED) > 0.95
    assert explained(answers_of(read, 1, ridge_fit, seed=1), read.targets[:, 1], FITTED) < 0.05


def test_a_ridge_answers_a_row_beyond_its_rows_span_as_the_spans_end_unless_unclipped() -> None:
    draws = np.random.default_rng(0)
    rows = draws.uniform(0.0, 1.0, size=(200, 2))
    targets = 20.0 + 10.0 * rows[:, 0] + draws.normal(scale=0.01, size=200)
    beyond = np.array([[2.0, 0.5]])
    at_the_end = np.array([[rows[:, 0].max(), 0.5]])

    clipped = ridge_fit(rows, targets, 0)
    unclipped = ridge_fit(rows, targets, 0, clipped=False)

    assert clipped(beyond)[0] == pytest.approx(clipped(at_the_end)[0])
    assert unclipped(beyond)[0] == pytest.approx(40.0, abs=0.5)
    # Inside the span the two are one model.
    assert np.array_equal(clipped(rows), unclipped(rows))


def test_a_deviation_is_measured_in_the_fitted_hours_residuals() -> None:
    values = np.r_[np.tile([9.0, 11.0], 50), 20.0]
    answers = np.full(101, 10.0)

    far = deviations(answers, values, fitted=100)

    assert far[:100].tolist() == pytest.approx([1.0 / 1.4826] * 100)
    assert far[100] == pytest.approx(10.0 / 1.4826)


def test_residuals_that_mostly_agree_are_measured_in_standard_deviations() -> None:
    values = np.r_[np.full(90, 10.0), np.full(10, 12.0), 14.0]

    far = deviations(np.full(101, 10.0), values, fitted=100)

    assert far[100] == pytest.approx(4.0 / np.r_[np.zeros(90), np.full(10, 2.0)].std())


def test_an_hour_no_temperature_answers_has_no_score() -> None:
    far = np.array([[1.0, 3.0], [np.nan, 2.0], [np.nan, np.nan]])

    scores = reduced(far)

    assert scores["max"][:2].tolist() == [3.0, 2.0]
    assert scores["mean"][:2].tolist() == [2.0, 2.0]
    assert np.isnan(scores["max"][2])
    assert np.isnan(scores["mean"][2])


def test_a_temperature_that_leaves_its_answer_scores_high_in_the_scored_window() -> None:
    read = hourly(offset_from=FITTED + 24)

    scores, shares = behaviour_scores(read, [hourly(3)], ridge_fit, seed=1)

    assert set(scores) == {
        f"{family}/{name}" for family in (FAMILY, FLEET) for name in ("max", "mean")
    }
    assert shares[0] > 0.95
    for family in (FAMILY, FLEET):
        series = scores[f"{family}/max"]
        assert np.median(series[FITTED + 24 :]) > 5 * np.median(series[:FITTED])


def test_a_forecasters_context_reads_a_stopped_hour_the_model_leaves_out() -> None:
    values = 10.0 + np.arange(6 * 4 * 3, dtype=np.float64).reshape(6 * 4, 3)
    status = np.zeros(6 * 4, dtype=np.int64)
    status[6:9] = 4
    read = excerpt(values, fitted_rows=6 * 3, event_rows=(6 * 3, 6 * 4 - 1), status=status)
    sensors = Sensors(
        channels=read.columns, temperatures=read.columns[2:], conditions=read.columns[:2]
    )
    hours = Hours.of(read)

    context = context_of(read, hours, sensors)

    # The temperatures first, then the conditions, as a forecaster is handed its targets.
    assert context.shape == (4, 3)
    assert context[1].tolist() == pytest.approx(values[6:12][:, [2, 0, 1]].mean(axis=0))
    assert np.isnan(Hourly.of(read, hours, sensors).targets[1]).all()


def test_a_temperature_with_no_reading_moves_no_score() -> None:
    read, other = hourly(), hourly(3)
    wide = Hourly(read.features, np.column_stack([read.targets, np.full(HOURS, np.nan)]), FITTED)
    beside = Hourly(other.features, np.column_stack([other.targets, other.targets[:, 0]]), FITTED)

    scores, shares = behaviour_scores(wide, [beside], ridge_fit, seed=1)
    plain, plain_shares = behaviour_scores(read, [other], ridge_fit, seed=1)

    for arm, series in plain.items():
        assert np.array_equal(scores[arm], series, equal_nan=True), arm
    assert np.array_equal(shares[:2], plain_shares)
    assert np.isnan(shares[2])


def test_a_temperature_with_no_fitted_residual_has_no_scale() -> None:
    residuals = np.r_[np.full(10, np.nan), 1.0, 2.0]

    scale = scale_of(residuals, fitted=12)

    assert scale_of(residuals, fitted=10) is None
    assert scale is not None
    assert scale[0] == 1.5
    assert scale[1] == pytest.approx(0.5 * 1.4826)


def test_the_scores_are_the_deviations_from_the_answers_kept() -> None:
    read, other = hourly(), hourly(3)

    answered = temperature_answers(read, [other], ridge_fit, seed=1)
    scores, _ = behaviour_scores(read, [other], ridge_fit, seed=1)

    assert answered.fleet is not None
    for family, answers in ((FAMILY, answered.own), (FLEET, answered.fleet)):
        far = np.column_stack(
            [deviations(answers[:, t], read.targets[:, t], FITTED) for t in range(2)]
        )
        assert np.array_equal(reduced(far)["max"], scores[f"{family}/max"], equal_nan=True)


def median_fit(
    rows: np.ndarray, targets: np.ndarray, seed: int
) -> Callable[[np.ndarray], np.ndarray]:
    """A model standing in whose answer no processor rounds apart: the fitted targets' median."""
    level = float(np.median(targets))
    return lambda new: np.full(len(new), level)


def test_the_scores_and_shares_hold_to_the_bit() -> None:
    def laid(shift: int) -> Hourly:
        values = patterned(HOURS + shift, 5)[shift:]
        return Hourly(features=values[:, :3], targets=values[:, 3:], fitted=FITTED)

    scores, shares = behaviour_scores(laid(0), [laid(7)], median_fit, seed=1)

    parts = [part for name in sorted(scores) for part in (name, scores[name])]
    assert digest_of(*parts, shares) == (
        "8f654b1c629c6a873fde0c9405ee42ff42ce72716336f9ea81af6b4a1db09843"
    )


def test_an_excerpt_alone_in_its_farm_has_no_farms_model() -> None:
    scores, _ = behaviour_scores(hourly(), [], ridge_fit, seed=1)

    assert set(scores) == {f"{FAMILY}/max", f"{FAMILY}/mean"}


def test_an_excerpt_is_read_by_its_conditions_its_loads_and_its_temperatures() -> None:
    draws = np.random.default_rng(5)
    rows = 6 * 40
    values = 10.0 + draws.random((rows, 4))
    read = excerpt(values, fitted_rows=6 * 30, event_rows=(6 * 32, rows - 1))
    sensors = Sensors(
        channels=read.columns, temperatures=read.columns[2:], conditions=read.columns[:2]
    )

    laid = Hourly.of(read, Hours.of(read), sensors)

    assert laid.features.shape == (40, 2 + len(LOADS))
    assert laid.targets.shape == (40, 2)
    assert laid.fitted == 30
    assert laid.features[5, 1] == pytest.approx(values[30:36, 1].mean())
    # The second condition is the power, whose mean over the three hours before is the load.
    assert laid.features[5, 2] == pytest.approx(values[12:30, 1].mean())
    assert laid.targets[5, 0] == pytest.approx(values[30:36, 2].mean())


# --- a condition beyond what the farm's other turbines read -------------------------------------


def year(low: float, high: float, hours: int = 48) -> np.ndarray:
    """A turbine's fitted hours of two conditions: one between two ends, one at one."""
    return np.column_stack([np.linspace(low, high, hours), np.full(hours, 1.0)])


def test_a_turbine_s_conditions_are_held_to_the_other_turbines_and_never_to_its_own() -> None:
    years = {
        1: [year(0.0, 30.0)],
        2: [year(2.0, 34.0)],
        3: [year(4.0, 38.0)],
        9: [year(60.0, 150.0)],
    }

    spans = other_spans(9, years)

    assert spans == [(2.0, 34.0), (1.0, 1.0)]
    # The failed turbine stands among the others of a healthy one and moves its span little.
    assert other_spans(1, years) == [(4.0, 38.0), (1.0, 1.0)]


def test_a_turbine_s_excerpts_count_as_one_turbine() -> None:
    twice = {1: [year(0.0, 10.0), year(5.0, 30.0)], 2: [year(2.0, 34.0)], 3: [year(4.0, 38.0)]}

    assert other_spans(3, twice) == [(1.0, 32.0), (1.0, 1.0)]


def test_a_farm_of_one_turbine_holds_its_conditions_to_nothing() -> None:
    assert other_spans(1, {1: [year(0.0, 30.0)]}) is None


def test_a_turbine_not_among_the_farms_is_held_to_them_all() -> None:
    read = {1: [year(0.0, 30.0)], 2: [year(2.0, 34.0)], 3: [year(4.0, 38.0)]}

    assert other_spans(21, read) == [(2.0, 34.0), (1.0, 1.0)]


def test_an_hour_with_a_condition_beyond_the_span_loses_every_feature() -> None:
    features = np.array(
        [
            [20.0, 1.0, 0.3],
            [90.0, 1.0, 0.3],
            [20.0, 1.0, np.nan],
            [np.nan, 1.0, 0.3],
            [51.0, 1.0, 0.3],
            [95.0, 1.0, np.nan],
        ]
    )
    context = np.column_stack([np.full(6, 60.0), features[:, :2]])
    context[2, 1] = 90.0

    held, read, lost, removed = held_to(features, context, 1, [(10.0, 30.0), (1.0, 1.0)])

    # Half the span's width past its end is forty; fifty-one, ninety and ninety-five lie beyond.
    assert np.isnan(held).all(axis=1).tolist() == [False, True, False, False, True, True]
    assert held[0].tolist() == [20.0, 1.0, 0.3]
    # Of the three hours lost, the two whose features were whole are counted.
    assert lost == 2
    # In the hours' means of every row, the condition alone goes missing, the temperature stays.
    assert np.isnan(read[:, 1]).tolist() == [False, True, True, True, True, True]
    assert read[:, 0].tolist() == [60.0] * 6
    assert not np.isnan(read[:, 2]).any()
    # Four conditions of the context go missing: one of them in an hour whose features were
    # within the span, and none where the context held none.
    assert removed == 4


def test_a_condition_within_the_span_s_margin_is_read_as_it_is() -> None:
    features = np.column_stack([np.linspace(0.0, 40.0, 9), np.full(9, 1.0)])
    context = np.column_stack([np.full(9, 60.0), features])

    held, read, lost, removed = held_to(features, context, 1, [(10.0, 30.0), (1.0, 1.0)])

    assert (lost, removed) == (0, 0)
    assert np.array_equal(held, features)
    assert np.array_equal(read, context)


def laid_hours(directory: Path, turbines: dict[int, tuple[float, float]]) -> dict:
    """One laid excerpt per turbine of farm C: a condition between two ends, and a temperature."""
    paths, events = {}, []
    for turbine, (low, high) in turbines.items():
        features = np.column_stack([np.linspace(low, high, 60), np.full(60, 0.5)])
        path = directory / f"hourly-C-{turbine}.npz"
        np.savez_compressed(
            path,
            features=features,
            targets=np.full((60, 1), 40.0),
            fitted=48,
            first=50,
            last=59,
            context=np.column_stack([np.full(60, 40.0), features[:, 0]]),
            temperatures=np.asarray(["sensor_1_avg"]),
            conditions=np.asarray(["sensor_2_avg"]),
            alarm=np.zeros(60),
        )
        paths["C", turbine] = path
        events.append(Event("C", turbine, turbine, False, 50, 59))
    return {"paths": paths, "events": events}


def test_every_excerpt_is_held_to_the_spans_the_others_had_before_any_was_held(
    tmp_path: Path,
) -> None:
    laid = laid_hours(tmp_path, {1: (0.0, 30.0), 2: (2.0, 34.0), 3: (4.0, 38.0), 9: (60.0, 150.0)})
    # An hour of the third turbine that is not whole: its rows' mean of the condition is far
    # beyond the others' span, and no model reads the hour.
    third = dict(np.load(laid["paths"]["C", 3]))
    third["features"][5] = np.nan
    third["context"][5, 1] = 200.0
    np.savez_compressed(laid["paths"]["C", 3], **third)

    lines = held_to_spans(laid["paths"], laid["events"])

    held = {turbine: np.load(path) for (_, turbine), path in laid["paths"].items()}
    assert [int(held[turbine]["unanswered"]) for turbine in (1, 2, 3, 9)] == [0, 0, 0, 60]
    assert np.isnan(held[9]["features"]).all()
    assert np.isnan(held[9]["context"][:, 1]).all()
    assert (held[9]["context"][:, 0] == 40.0).all()
    # The failed turbine's hours were still the others' to be held to: none of theirs changed.
    assert not np.isnan(held[1]["features"]).any()
    assert np.isnan(held[3]["context"][5, 1])
    assert lines == [
        "C-3: 0 hours answered by no model and 1 conditions of hours of any status, beyond "
        "the other turbines' span",
        "C-9: 60 hours answered by no model and 60 conditions of hours of any status, beyond "
        "the other turbines' span",
    ]
    # Held again, the files say the same and hold one count.
    assert held_to_spans(laid["paths"], laid["events"]) == []
    assert int(np.load(laid["paths"]["C", 9])["unanswered"]) == 0
