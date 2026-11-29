"""The farm's trees for every hour a hybrid fit reads: from trees that never read that hour."""

from collections.abc import Callable
from datetime import date

import numpy as np
import pytest

from scripts.cold_start_cells import CONTEXT
from scripts.fleet_adaptation import SPAN
from scripts.fleet_hours import (
    CHANNELS,
    CONDITIONS,
    READ_UNTIL,
    TARGETS,
    Turbine,
    axis_of,
    hour_of,
)
from scripts.fleet_tree_answers import answered
from scripts.fleet_tree_hours import TREE, fold_hours

CUT = date(2021, 1, 1)
START = date(2021, 3, 1)


def farm(seed: int = 5) -> list[Turbine]:
    """Three turbines read from 100 days before the cut to 60 days after the start."""
    rng = np.random.default_rng(seed)
    begin, end = hour_of(CUT) - 100 * 24, hour_of(START) + 60 * 24
    turbines = []
    for name in ("1", "2", "3"):
        values = np.full((hour_of(READ_UNTIL), len(CHANNELS)), np.nan)
        values[begin:end] = np.cumsum(rng.normal(size=(end - begin, len(CHANNELS))), axis=0) * 0.1
        turbines.append(Turbine(name, values))
    return turbines


def mean_of_targets(
    rows: np.ndarray, targets: np.ndarray, seed: int
) -> Callable[[np.ndarray], np.ndarray]:
    """A model standing in: the fitted targets' mean plus each row's last feature."""
    level = float(targets.mean())
    return lambda new: level + new[:, -1]


def level_of(
    rows: np.ndarray, targets: np.ndarray, seed: int
) -> Callable[[np.ndarray], np.ndarray]:
    """A model standing in: the fitted targets' mean, whatever the row."""
    level = float(targets.mean())
    return lambda new: np.full(len(new), level)


def test_a_starts_hours_hold_the_cells_tree_answers_at_their_hours() -> None:
    turbines = farm()
    axis = axis_of("1", START)
    keys = [(hour_of(START) + h, axis, c) for h in (60, 200, 333) for c in (0, 10)]

    hours = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT)
    cells = answered(
        turbines, keys, mean_of_targets, seed=1, cut=CUT, left_out={"1": ("1",)}, trees=[TREE]
    )[TREE]

    assert hours[f"answered/{axis}"].shape == (SPAN + 1, len(TARGETS))
    assert cells
    for (window, _, channel), value in cells.items():
        assert hours[f"answered/{axis}"][window - hour_of(START), channel] == pytest.approx(value)


def test_a_turbine_read_is_answered_by_trees_that_read_neither_it_nor_the_fold() -> None:
    first = fold_hours(farm(), ("1",), [], level_of, cut=CUT)
    fold_moved, own_moved, other_moved = farm(), farm(), farm()
    fold_moved[0].values[:] += 50.0
    own_moved[1].values[:] += 50.0
    other_moved[2].values[:] += 50.0

    assert set(first) == {"read/2", "read/3"}
    assert first["read/2"].shape == (hour_of(CUT), len(TARGETS))
    for moved in (fold_moved, own_moved):
        again = fold_hours(moved, ("1",), [], level_of, cut=CUT)
        assert np.array_equal(again["read/2"], first["read/2"], equal_nan=True)
    shifted = fold_hours(other_moved, ("1",), [], level_of, cut=CUT)["read/2"]
    answered_hours = np.isfinite(first["read/2"])
    assert answered_hours[CONTEXT:].any()
    assert shifted[answered_hours] == pytest.approx(first["read/2"][answered_hours] + 50.0)


def test_nothing_after_the_cut_nor_before_a_start_is_read() -> None:
    axis = axis_of("1", START)
    first = fold_hours(farm(), ("1",), [axis], mean_of_targets, cut=CUT)
    moved = farm()
    for turbine in moved:
        turbine.values[hour_of(CUT) :] += 9.0
    moved[0].values[: hour_of(START)] -= 50.0
    again = fold_hours(moved, ("1",), [axis], mean_of_targets, cut=CUT)

    for name in ("read/2", "read/3"):
        assert np.array_equal(again[name], first[name], equal_nan=True)
    start = first[f"answered/{axis}"]
    assert np.isfinite(start).any()
    # The new turbine's own hours since the start moved by 9: so do the answers read from them.
    assert again[f"answered/{axis}"][np.isfinite(start)] == pytest.approx(
        start[np.isfinite(start)] + 9.0
    )


def test_a_start_outside_the_fold_or_before_the_cut_is_refused() -> None:
    with pytest.raises(ValueError, match="no start of the fold"):
        fold_hours(farm(), ("1",), [axis_of("2", START)], level_of, cut=CUT)
    with pytest.raises(ValueError, match="before the trees' cut"):
        fold_hours(farm(), ("1",), [axis_of("1", date(2020, 6, 1))], level_of, cut=CUT)


def test_with_gaps_an_hour_lacking_a_condition_is_answered_too() -> None:
    turbines = farm()
    hole = hour_of(CUT) - 30 * 24
    turbines[1].values[hole, CONDITIONS[3]] = np.nan

    whole = fold_hours(turbines, ("1",), [], level_of, cut=CUT)["read/2"]
    gaps = fold_hours(turbines, ("1",), [], level_of, cut=CUT, gaps=True, most=0)["read/2"]

    assert np.isnan(whole[hole]).all()
    assert np.isfinite(gaps[hole]).all()


def test_the_rows_are_drawn_and_the_fits_seeded_as_the_cells_trees_were() -> None:
    turbines = farm()
    axis = axis_of("1", START)
    keys = [(hour_of(START) + h, axis, c) for h in (60, 200) for c in (0, 10)]
    for seed in (1, 7):
        hours = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT, seed=seed, most=300)
        cells = answered(
            turbines,
            keys,
            mean_of_targets,
            seed=seed,
            cut=CUT,
            left_out={"1": ("1",)},
            trees=[TREE],
            most=300,
        )[TREE]
        for (window, _, channel), value in cells.items():
            assert hours[f"answered/{axis}"][window - hour_of(START), channel] == pytest.approx(
                value
            )
    drawn_apart = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT, seed=1, most=300)
    every_row = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT, seed=1, most=0)
    assert not np.allclose(
        drawn_apart[f"answered/{axis}"], every_row[f"answered/{axis}"], equal_nan=True
    )


def test_with_gaps_the_hours_hold_the_cells_gaps_trees_where_those_answer() -> None:
    turbines = farm()
    turbines[2].values[hour_of(CUT) - 40 * 24 : hour_of(CUT) - 20 * 24, CONDITIONS[1]] = np.nan
    axis = axis_of("1", START)
    keys = [(hour_of(START) + h, axis, c) for h in (60, 200, 333) for c in (0, 10)]

    hours = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT, gaps=True, most=0)
    cells = answered(
        turbines,
        keys,
        mean_of_targets,
        seed=1,
        cut=CUT,
        left_out={"1": ("1",)},
        trees=[TREE],
        gaps=True,
        most=0,
    )[TREE]
    plain = fold_hours(turbines, ("1",), [axis], mean_of_targets, cut=CUT, most=0)

    assert cells
    for (window, _, channel), value in cells.items():
        assert hours[f"answered/{axis}"][window - hour_of(START), channel] == pytest.approx(value)
    # The rows lacking a condition were fitted on: the trees are not the whole rows' trees.
    assert not np.allclose(hours[f"answered/{axis}"], plain[f"answered/{axis}"], equal_nan=True)


def test_a_fold_of_two_turbines_is_read_by_trees_of_neither() -> None:
    turbines = farm()
    axis = axis_of("1", START)
    keys = [(hour_of(START) + h, axis, c) for h in (60, 200) for c in (0, 10)]

    hours = fold_hours(turbines, ("1", "2"), [axis], mean_of_targets, cut=CUT)
    cells = answered(
        turbines, keys, mean_of_targets, seed=1, cut=CUT, left_out={"1": ("1", "2")}, trees=[TREE]
    )[TREE]
    alone = answered(
        turbines, keys, mean_of_targets, seed=1, cut=CUT, left_out={"1": ("1",)}, trees=[TREE]
    )[TREE]

    assert set(hours) == {"read/3", f"answered/{axis}"}
    for (window, _, channel), value in cells.items():
        assert hours[f"answered/{axis}"][window - hour_of(START), channel] == pytest.approx(value)
    assert any(abs(cells[k] - alone[k]) > 1e-9 for k in cells)
