"""The published forecaster on a new turbine: what each rung is handed and what comes back."""

from collections.abc import Sequence
from datetime import date
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.chronos2_ladder import CONTEXT
from scripts.fleet_adaptation import turbine_series
from scripts.fleet_chronos2_answers import (
    CONCURRENT,
    NBM,
    NBM_CURRENTS,
    NBM_OWN,
    NEIGHBOURS,
    OWN,
    RUNGS,
    StartTrees,
    answered,
    nbm_input,
    neighbours_mean,
    rung_input,
    tree_hours,
)
from scripts.fleet_hours import CHANNELS, CONDITIONS, TARGETS, WINDOW, Turbine, axis_of, hour_of

START = date(2021, 3, 1)
BEGIN = hour_of(START)


def turbine(name: str, level: float, hours: int = BEGIN + 400) -> Turbine:
    values = np.full((hours, len(CHANNELS)), level)
    return Turbine(name, values)


def test_the_neighbours_mean_leaves_out_the_new_turbine_and_hours_none_read() -> None:
    a, b, c = turbine("1", 1.0, 10), turbine("2", 3.0, 10), turbine("3", 5.0, 10)
    b.values[4, 0] = np.nan
    c.values[4, 0] = np.nan

    mean = neighbours_mean([a, b, c], "1")

    assert mean.shape == (10, len(TARGETS))
    assert mean[0, 0] == 4.0
    assert np.isnan(mean[4, 0])
    assert mean[4, 1] == 4.0


def test_each_rung_hands_its_hours_and_nothing_before_the_start_or_from_the_hour() -> None:
    new = turbine("1", 2.0).before(BEGIN)
    neighbours = np.arange(float(BEGIN + 400))[:, None] * np.ones((1, len(TARGETS)))
    window = BEGIN + 60

    plain = rung_input("chronos2_47", window, BEGIN, new.values, neighbours, cap=8192)
    own = rung_input(OWN, window, BEGIN, new.values, neighbours, cap=8192)
    capped = rung_input(OWN, window, BEGIN, new.values, neighbours, cap=30)
    known = rung_input(NEIGHBOURS, window, BEGIN, new.values, neighbours, cap=8192)
    ceiling = rung_input(CONCURRENT, window, BEGIN, new.values, neighbours, cap=8192)

    assert plain.shape == (len(WINDOW), CONTEXT)
    assert own.shape == (len(WINDOW), 60)
    assert np.isfinite(own).all()
    assert capped.shape == (len(WINDOW), 30)
    assert set(known) == {"target", "past_covariates"}
    assert known["past_covariates"]["n0"].tolist() == list(range(window - CONTEXT, window))
    assert ceiling["future_covariates"]["n16"].tolist() == [float(window)]
    assert len(ceiling["past_covariates"]) == len(TARGETS)


def echo(handed: Sequence[Any]) -> list[NDArray[np.float32]]:
    """A forecaster standing in: each variate's last hour handed, as every quantile."""
    out = []
    for item in handed:
        target = item["target"] if isinstance(item, dict) else item
        last = target[:, -1].astype(np.float32)
        out.append(np.repeat(last[:, None, None], 3, axis=1))
    return out


def test_every_rung_answers_every_scored_cell_and_only_those() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    axis = axis_of("1", START)
    cells = [(BEGIN + 50, axis, 0), (BEGIN + 50, axis, 16), (BEGIN + 70, axis, 3)]

    out = answered(cells, turbines, echo, median=1, cap=8192, batch=2)

    assert set(out) == set(RUNGS)
    for rung in RUNGS:
        assert out[rung] == dict.fromkeys(cells, 1.0)


def test_a_cell_of_a_turbine_not_loaded_or_an_answer_of_other_variates_is_refused() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    cells = [(BEGIN + 50, axis_of("1", START), 0)]

    def short(handed: Sequence[Any]) -> list[NDArray[np.float32]]:
        return [np.zeros((3, 3, 1), dtype=np.float32) for _ in handed]

    with pytest.raises(ValueError, match="not loaded"):
        answered([(BEGIN + 50, axis_of("9", START), 0)], turbines, echo, median=1, cap=64)
    with pytest.raises(ValueError, match="variates"):
        answered(cells, turbines, short, median=1, cap=64)


def test_the_forecaster_never_sees_the_new_turbine_before_its_start_nor_in_its_neighbours() -> None:
    new = turbine("1", 1.0)
    new.values[:BEGIN] = 100.0
    turbines = [new, turbine("2", 3.0), turbine("3", 5.0)]
    handed: list[Any] = []

    def recorded(batch: Sequence[Any]) -> list[NDArray[np.float32]]:
        handed.extend(batch)
        return echo(batch)

    answered([(BEGIN + 30, axis_of("1", START), 0)], turbines, recorded, median=1, cap=8192)

    targets = [item["target"] if isinstance(item, dict) else item for item in handed]
    assert all(not (np.asarray(t) == 100.0).any() for t in targets)
    covariates = [
        v
        for item in handed
        if isinstance(item, dict)
        for k, v in item["past_covariates"].items()
        if k.startswith("n")
    ]
    conditions = [
        v
        for item in handed
        if isinstance(item, dict)
        for k, v in item["past_covariates"].items()
        if k.startswith("s")
    ]
    assert conditions
    assert all(not (np.asarray(v) == 100.0).any() for v in conditions)
    assert covariates
    assert all((np.asarray(v) == 4.0).all() for v in covariates)


def test_a_normal_behaviour_rung_hands_the_conditions_before_and_in_the_hour_or_nothing() -> None:
    new = turbine("1", 2.0).before(BEGIN)
    new.values[:, CONDITIONS[2]] = np.arange(float(len(new.values)))
    window = BEGIN + 60

    handed = nbm_input(NBM, window, BEGIN, new.values, cap=8192)
    wider = nbm_input(NBM_CURRENTS, window, BEGIN, new.values, cap=8192)
    longer = nbm_input(NBM_OWN, window, BEGIN, new.values, cap=8192)
    capped = nbm_input(NBM_OWN, window, BEGIN, new.values, cap=30)
    new.values[window, CONDITIONS[0]] = np.nan
    missing = nbm_input(NBM, window, BEGIN, new.values, cap=8192)

    assert handed is not None
    assert wider is not None
    assert longer is not None
    assert capped is not None
    assert longer["target"].shape == (len(TARGETS), 60)
    assert np.isfinite(longer["target"]).all()
    assert longer["past_covariates"][f"s{CONDITIONS[2]}"].tolist() == list(range(BEGIN, window))
    assert capped["target"].shape == (len(TARGETS), 30)
    assert handed["target"].shape == (len(TARGETS), CONTEXT)
    assert set(handed["past_covariates"]) == {f"s{i}" for i in CONDITIONS}
    key = f"s{CONDITIONS[2]}"
    assert handed["past_covariates"][key].tolist() == list(range(window - CONTEXT, window))
    assert handed["future_covariates"][key].tolist() == [float(window)]
    assert len(wider["future_covariates"]) == len(CONDITIONS) + 3
    assert missing is None


def test_held_the_forecast_hour_is_handed_the_last_hours_conditions_and_nothing_else() -> None:
    ramped = turbine("1", 2.0)
    ramped.values[:, : len(TARGETS)] += np.arange(float(len(ramped.values)))[:, None]
    new = ramped.before(BEGIN)
    new.values[:, CONDITIONS[2]] = np.arange(float(len(new.values)))
    window = BEGIN + 60
    key = f"s{CONDITIONS[2]}"

    for rung in (NBM, NBM_OWN):
        plain = nbm_input(rung, window, BEGIN, new.values, cap=8192)
        held = nbm_input(rung, window, BEGIN, new.values, cap=8192, held=True)
        assert plain is not None
        assert held is not None
        assert held["future_covariates"][key].tolist() == [float(window - 1)]
        assert np.array_equal(held["target"], plain["target"], equal_nan=True)
        for name, past in plain["past_covariates"].items():
            assert np.array_equal(held["past_covariates"][name], past, equal_nan=True)
    new.values[window, CONDITIONS[0]] = np.nan
    assert nbm_input(NBM, window, BEGIN, new.values, cap=8192, held=True) is not None
    new.values[window - 1, CONDITIONS[0]] = np.nan
    assert nbm_input(NBM, window, BEGIN, new.values, cap=8192, held=True) is None


def test_the_normal_behaviour_rungs_answer_the_temperatures_where_the_hour_is_known() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    axis = axis_of("1", START)
    gap = BEGIN + 70
    turbines[0].values[gap, CONDITIONS[1]] = np.nan
    cells = [(BEGIN + 50, axis, 0), (gap, axis, 3)]

    out = answered(cells, turbines, echo, median=1, cap=8192)

    for rung in (NBM, NBM_CURRENTS, NBM_OWN):
        assert out[rung] == {(BEGIN + 50, axis, 0): 1.0}


def test_held_answers_follow_the_last_hours_conditions_on_every_known_rung() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    turbines[0].values[:, CONDITIONS[2]] = np.arange(float(len(turbines[0].values)))
    window = BEGIN + 50
    cells = [(window, axis_of("1", START), 0)]
    key = f"s{CONDITIONS[2]}"

    def condition(handed: Sequence[Any]) -> list[NDArray[np.float32]]:
        """A forecaster standing in: the forecast hour's condition, for every variate."""
        values = [float(item["future_covariates"][key][0]) for item in handed]
        return [np.full((len(TARGETS), 3, 1), v, dtype=np.float32) for v in values]

    rungs = (NBM, NBM_OWN)
    plain = answered(cells, turbines, condition, median=1, cap=8192, rungs=rungs)
    held = answered(cells, turbines, condition, median=1, cap=8192, rungs=rungs, held=True)

    for rung in rungs:
        assert plain[rung] == {cells[0]: float(window)}
        assert held[rung] == {cells[0]: float(window - 1)}


def test_with_weights_each_rung_answers_the_weighed_sum_of_its_quantiles() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    cells = [(BEGIN + 50, axis_of("1", START), 0)]

    def spread(handed: Sequence[Any]) -> list[NDArray[np.float32]]:
        """A forecaster standing in: quantiles 1, 2 and 6 for every variate."""
        out = []
        for item in handed:
            variates = (item["target"] if isinstance(item, dict) else item).shape[0]
            out.append(
                np.tile(
                    np.array([1.0, 2.0, 6.0], dtype=np.float32)[None, :, None], (variates, 1, 1)
                )
            )
        return out

    weights = np.array([0.2, 0.5, 0.3])
    plain = answered(cells, turbines, spread, median=1, cap=8192)
    weighed = answered(cells, turbines, spread, median=1, cap=8192, weights=weights)

    for rung in RUNGS:
        assert plain[rung] == {cells[0]: 2.0}
        assert weighed[rung] == {cells[0]: pytest.approx(3.0)}


def test_only_the_rungs_asked_for_are_answered() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    cells = [(BEGIN + 50, axis_of("1", START), 0)]

    out = answered(cells, turbines, echo, median=1, cap=8192, rungs=(NBM, NBM_OWN))

    assert set(out) == {NBM, NBM_OWN}


def test_a_starts_trees_answers_are_sliced_on_the_farms_hours_none_outside() -> None:
    answers = np.arange(4 * len(TARGETS), dtype=np.float64).reshape(4, len(TARGETS))

    out = tree_hours((100, answers), 98, 106)

    assert out.shape == (len(TARGETS), 8)
    assert np.isnan(out[:, :2]).all()
    assert np.isnan(out[:, 6:]).all()
    assert out[:, 2:6] == pytest.approx(answers.T)


def test_a_hybrid_is_handed_the_trees_as_it_read_them_in_training() -> None:
    new = turbine("1", 2.0).before(BEGIN)
    window = BEGIN + 60
    answers = np.full((400, len(TARGETS)), 0.5) + np.arange(400.0)[:, None]
    trees = (BEGIN, answers)
    plain = nbm_input(NBM_OWN, window, BEGIN, new.values, cap=8192)
    covariate = nbm_input(
        NBM_OWN, window, BEGIN, new.values, cap=8192, trees=trees, hybrid="covariate"
    )
    residual = nbm_input(
        NBM_OWN, window, BEGIN, new.values, cap=8192, trees=trees, hybrid="residual"
    )
    trained = turbine_series(
        turbine("1", 2.0),
        BEGIN + 400,
        trees=np.zeros((BEGIN + 400, len(TARGETS))),
        hybrid="covariate",
    )[0]

    assert plain is not None
    assert covariate is not None
    assert residual is not None
    assert list(covariate["past_covariates"]) == list(trained["past_covariates"])
    assert list(covariate["future_covariates"]) == list(trained["future_covariates"])
    assert covariate["past_covariates"]["t5"] == pytest.approx(answers[:60, 5])
    assert covariate["future_covariates"]["t5"].tolist() == [60.5]
    assert residual["target"] == pytest.approx(plain["target"] - answers[:60].T)
    with pytest.raises(ValueError, match="none are handed"):
        nbm_input(NBM, window, BEGIN, new.values, cap=8192, hybrid="residual")
    with pytest.raises(ValueError, match="no hybrid 'sum'"):
        nbm_input(NBM, window, BEGIN, new.values, cap=8192, trees=trees, hybrid="sum")


def test_a_residual_answer_adds_the_trees_back_and_a_hybrid_needs_their_hour() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    axis = axis_of("1", START)
    answers = np.full((400, len(TARGETS)), 3.0)
    answers[70, 0] = np.nan
    cells = [(BEGIN + 50, axis, 0), (BEGIN + 70, axis, 0)]
    rungs = (NBM, NBM_OWN)
    bounded = {w: np.full((CONTEXT + 1, len(TARGETS)), 3.0) for w, _, _ in cells}
    bounded[BEGIN + 70][-1, 0] = np.nan
    trees = {axis: StartTrees((BEGIN, answers), bounded)}

    residual = answered(
        cells,
        turbines,
        echo,
        median=1,
        cap=8192,
        rungs=rungs,
        trees=trees,
        hybrid="residual",
    )
    covariate = answered(
        cells,
        turbines,
        echo,
        median=1,
        cap=8192,
        rungs=rungs,
        trees=trees,
        hybrid="covariate",
    )

    for rung in rungs:
        # echo hands back the target's last hour: 1.0 less the trees' 3.0, and the 3.0 back.
        assert residual[rung] == {cells[0]: pytest.approx(1.0)}
        assert covariate[rung] == {cells[0]: 1.0}
    with pytest.raises(ValueError, match="normal-behaviour rungs alone"):
        answered(
            cells,
            turbines,
            echo,
            median=1,
            cap=8192,
            trees=trees,
            hybrid="residual",
        )
    with pytest.raises(ValueError, match="cannot hold the hour's conditions"):
        answered(
            cells,
            turbines,
            echo,
            median=1,
            cap=8192,
            rungs=rungs,
            held=True,
            trees=trees,
            hybrid="residual",
        )


def test_each_rung_is_handed_the_trees_answers_read_from_its_own_hours_alone() -> None:
    turbines = [turbine("1", 1.0), turbine("2", 2.0)]
    axis = axis_of("1", START)
    window = BEGIN + 120
    cells = [(window, axis, 0)]
    # The start's answers read every hour since it; the window's, its 47 hours alone.
    trees = {
        axis: StartTrees(
            (BEGIN, np.full((400, len(TARGETS)), 5.0)),
            {window: np.full((CONTEXT + 1, len(TARGETS)), 7.0)},
        )
    }
    handed: list[Any] = []

    def recording(items: Sequence[Any]) -> list[NDArray[np.float32]]:
        handed.extend(items)
        return echo(items)

    covariate = answered(
        cells,
        turbines,
        recording,
        median=1,
        cap=8192,
        rungs=(NBM, NBM_OWN),
        trees=trees,
        hybrid="covariate",
    )
    residual = answered(
        cells,
        turbines,
        echo,
        median=1,
        cap=8192,
        rungs=(NBM, NBM_OWN),
        trees=trees,
        hybrid="residual",
    )

    short, own = handed
    assert short["past_covariates"]["t3"].tolist() == [7.0] * CONTEXT
    assert short["future_covariates"]["t3"].tolist() == [7.0]
    assert own["past_covariates"]["t3"].tolist() == [5.0] * 120
    assert own["future_covariates"]["t3"].tolist() == [5.0]
    assert covariate[NBM] == {cells[0]: 1.0}
    # echo hands back the target's last hour, the trees' answer taken off and then added back.
    assert residual[NBM] == {cells[0]: pytest.approx(1.0)}
    assert residual[NBM_OWN] == {cells[0]: pytest.approx(1.0)}
    elsewhere = {axis: StartTrees(trees[axis].span, {window + 1: trees[axis].windows[window]})}
    with pytest.raises(ValueError, match="bounded to the 47 hours of window"):
        answered(
            cells,
            turbines,
            echo,
            median=1,
            cap=8192,
            rungs=(NBM,),
            trees=elsewhere,
            hybrid="covariate",
        )
    assert answered(
        cells,
        turbines,
        echo,
        median=1,
        cap=8192,
        rungs=(NBM_OWN,),
        trees=elsewhere,
        hybrid="covariate",
    ) == {NBM_OWN: {cells[0]: 1.0}}
