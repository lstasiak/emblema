"""A tabular model in the trees' seat: what it is handed and what it answers."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import Provenance
from scripts.care_tabular_answers import CONTROL, FORM, LEAST_ROWS, write_answers, year_answers

Floats = NDArray[np.float64]
HOURS, FITTED, INPUTS, TEMPERATURES, CONDITIONS = 300, 250, 3, 40, 2
SOURCE = ("c" * 40, False)


class Lines:
    """A model standing in: a line through the table's rows, and a count of what it was handed."""

    def __init__(self) -> None:
        self.fitted: list[tuple[int, int]] = []

    def __call__(self, rows: Floats, values: Floats) -> Callable[[Floats], Floats]:
        self.fitted.append(rows.shape)
        design = np.column_stack([rows, np.ones(len(rows))])
        weights = np.linalg.lstsq(design, values, rcond=None)[0]

        def answer(new: Floats) -> Floats:
            return np.asarray(np.column_stack([new, np.ones(len(new))]) @ weights)

        return answer


def table_and_hours(seed: int = 0) -> tuple[Floats, Floats, Floats, Floats]:
    """A table of other turbines' rows and an excerpt's hours whose temperatures follow them."""
    draws = np.random.default_rng(seed)
    weights = draws.normal(size=(INPUTS, TEMPERATURES))
    features = draws.normal(size=(500, INPUTS))
    hours = draws.normal(size=(HOURS, INPUTS))
    return features, features @ weights + 20.0, hours, hours @ weights + 20.0


def test_the_first_chunks_temperatures_are_answered_over_the_fitted_year() -> None:
    features, values, hours, truth = table_and_hours()
    hours[7, 1] = np.nan
    model = Lines()

    answers = year_answers(features, values, hours, FITTED, CONDITIONS, model)

    # Two conditions leave 20 of 40 temperatures a place in the first call.
    assert np.isfinite(answers[:FITTED, :20]).all(axis=1).sum() == FITTED - 1
    assert np.isnan(answers[:, 20:]).all()
    assert np.isnan(answers[FITTED:]).all()
    assert np.isnan(answers[7]).all()
    assert np.allclose(answers[:FITTED, :20][8:], truth[:FITTED, :20][8:])
    assert model.fitted == [(500, INPUTS)] * 20


def test_a_temperature_is_fitted_on_the_rows_it_is_scored_in_and_needs_twelve() -> None:
    features, values, hours, _ = table_and_hours()
    values[LEAST_ROWS - 1 :, 0] = np.nan
    values[LEAST_ROWS:, 1] = np.nan
    values[100:, 2] = np.nan
    model = Lines()

    answers = year_answers(features, values, hours, FITTED, CONDITIONS, model)

    assert np.isnan(answers[:, 0]).all()
    assert np.isfinite(answers[:FITTED, 1]).all()
    assert model.fitted[:2] == [(LEAST_ROWS, INPUTS), (100, INPUTS)]


def test_the_temperatures_answered_are_those_the_forecasters_first_call_holds() -> None:
    features, values, hours, _ = table_and_hours()

    few = year_answers(features, values, hours, FITTED, 20, Lines())

    # Twenty conditions leave twelve of forty temperatures a place in a call of 32, in four
    # calls of ten.
    assert np.isfinite(few).any(axis=0).tolist() == [True] * 10 + [False] * 30


def written(directory: Path, seed: int = 0) -> list[dict[str, str]]:
    features, values, hours, truth = table_and_hours(seed)
    np.savez_compressed(
        directory / "hourly-A-1.npz",
        features=hours,
        targets=truth,
        fitted=FITTED,
        conditions=np.asarray(["c0", "c1"]),
    )
    np.savez_compressed(directory / "table-A-1.npz", features=features, values=values)
    return [{"label": "A-1"}]


def test_a_years_answers_are_kept_with_what_they_were_answered_from(tmp_path: Path) -> None:
    rows = written(tmp_path)
    model = Lines()

    write_answers(rows, tmp_path, tmp_path, tmp_path, model, source=SOURCE, runtime="as run")

    held = np.load(tmp_path / "answers-A-1.npz")
    found = Provenance.of(held)
    assert (found.form, found.commit, found.dirty, found.runtime) == (FORM, *SOURCE, "as run")
    hours = np.load(tmp_path / "hourly-A-1.npz")
    assert np.allclose(held["answers"][:FITTED, :20], hours["targets"][:FITTED, :20])
    assert not list(tmp_path.glob("partial-*"))
    calls = len(model.fitted)
    # A file this very run would write is passed over.
    write_answers(rows, tmp_path, tmp_path, tmp_path, model, source=SOURCE, runtime="as run")
    assert len(model.fitted) == calls


@pytest.mark.parametrize(
    ("seed", "source", "runtime", "message"),
    [
        (1, SOURCE, "as run", "other hours"),
        (0, ("d" * 40, False), "as run", "ran at ccccccccc, not ddddddddd"),
        (0, ("c" * 40, True), "as run", "on a clean tree"),
        (0, SOURCE, "otherwise", "ran as as run, not otherwise"),
    ],
)
def test_answers_of_another_table_or_another_run_stop_this_one(
    tmp_path: Path, seed: int, source: tuple[str, bool], runtime: str, message: str
) -> None:
    rows = written(tmp_path)
    write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=SOURCE, runtime="as run")
    written(tmp_path, seed)

    with pytest.raises(SystemExit, match=message):
        write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=source, runtime=runtime)


def test_answers_of_another_table_of_the_same_hours_stop_this_run(tmp_path: Path) -> None:
    rows = written(tmp_path)
    write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=SOURCE)
    table = dict(np.load(tmp_path / "table-A-1.npz"))
    np.savez_compressed(
        tmp_path / "table-A-1.npz", features=table["features"][:400], values=table["values"][:400]
    )

    with pytest.raises(SystemExit, match="other hours"):
        write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=SOURCE)


def test_a_ridge_in_the_models_seat_writes_its_own_answers_and_takes_no_others(
    tmp_path: Path,
) -> None:
    rows = written(tmp_path)
    write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=SOURCE)

    with pytest.raises(SystemExit, match="handed the form tabpfn-v2, not ridge_table"):
        write_answers(rows, tmp_path, tmp_path, tmp_path, Lines(), source=SOURCE, form=CONTROL)

    (tmp_path / "control").mkdir()
    write_answers(
        rows, tmp_path, tmp_path, tmp_path / "control", Lines(), source=SOURCE, form=CONTROL
    )
    held = np.load(tmp_path / "control" / "answers-A-1.npz")
    model = np.load(tmp_path / "answers-A-1.npz")
    assert str(held["form"]) == "ridge_table"
    # The same rows of the same table: one digest for the model and its control.
    assert str(held["hourly_sha256"]) == str(model["hourly_sha256"])
