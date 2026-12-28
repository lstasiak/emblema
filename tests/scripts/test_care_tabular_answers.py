"""A tabular model in the trees' seat: what it is handed and what it answers."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import GAP, SEGMENT, Provenance
from scripts.care_normal_behaviour_scores import ridge_fit
from scripts.care_tabular_answers import (
    CONTROL,
    FORM,
    LEAST_ROWS,
    on_columns,
    stretch_answers,
    stretch_fit,
    write_answers,
    year_answers,
)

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


def stretch_table(start: int = 2000, length: int = 168) -> dict[str, Any]:
    """A table of one segment's stretch: every hour of it fitted on, every hour of it answered."""
    return {
        "length": np.asarray(length),
        "starts": np.asarray([start]),
        "rows": np.ones((1, length, TEMPERATURES), dtype=np.bool_),
        "read": np.ones((1, SEGMENT), dtype=np.bool_),
    }


def test_a_segment_is_answered_from_the_rows_of_its_stretch_the_table_names() -> None:
    _, _, hours, truth = table_and_hours()
    features = np.tile(hours, (10, 1))
    targets = np.tile(truth, (10, 1))
    table = stretch_table()
    first = 2000 - GAP - 168
    # A row left out of one temperature's fit, a temperature with no rows, an hour not answered.
    table["rows"][0, 3, 0] = False
    table["rows"][0, :, 1] = False
    table["read"][0, 7] = False
    model = Lines()

    answers = stretch_answers(features, targets, table, CONDITIONS, model)

    segment = slice(2000, 2000 + SEGMENT)
    assert np.allclose(answers[segment, 0][8:], targets[segment, 0][8:])
    assert np.isnan(answers[2007]).all()
    assert np.isnan(answers[segment, 1]).all()
    # Two conditions leave 20 of 40 temperatures a place in the first call.
    assert np.isnan(answers[:, 20:]).all()
    assert np.isnan(answers[:2000]).all()
    assert np.isnan(answers[2000 + SEGMENT :]).all()
    assert model.fitted == [(167, INPUTS)] + [(168, INPUTS)] * 18
    # Nothing outside the rows named is read: the segment's own hours, the week between, the
    # row left out, and the temperature the table names no rows for.
    moved = targets.copy()
    moved[first + 168 :] += 100.0
    moved[first + 3, 0] += 100.0
    moved[:, 1] += 100.0
    assert np.array_equal(
        stretch_answers(features, moved, table, CONDITIONS, Lines()), answers, equal_nan=True
    )
    moved[first + 4, 0] += 100.0
    again = stretch_answers(features, moved, table, CONDITIONS, Lines())
    assert not np.array_equal(again[segment, 0], answers[segment, 0], equal_nan=True)
    assert np.array_equal(again[segment, 2], answers[segment, 2], equal_nan=True)


def test_a_model_of_a_stretch_says_its_segments_and_is_named_with_the_stretchs_hours(
    tmp_path: Path,
) -> None:
    rows = written(tmp_path)
    _, _, hours, truth = table_and_hours()
    # A year long enough to hold a segment after its stretch and the week between.
    np.savez_compressed(
        tmp_path / "hourly-A-1.npz",
        features=np.tile(hours, (4, 1)),
        targets=np.tile(truth, (4, 1)),
        fitted=4 * HOURS,
        conditions=np.asarray(["c0", "c1"]),
    )
    (tmp_path / "weeks").mkdir()
    np.savez_compressed(tmp_path / "weeks" / "table-A-1.npz", **stretch_table(start=300, length=24))
    out = tmp_path / "out"
    out.mkdir()

    write_answers(rows, tmp_path, tmp_path / "weeks", out, Lines(), source=SOURCE)

    held = np.load(out / "answers-A-1.npz")
    assert str(held["form"]) == "tabpfn-v2_24"
    assert held["starts"].tolist() == [300]
    assert np.isfinite(held["answers"][300 : 300 + SEGMENT, :20]).all()
    assert np.isnan(held["answers"][:300]).all()
    # The cheaper models of a stretch take the same seat; the ridge of the farm's rows does not.
    (tmp_path / "ridge").mkdir()
    write_answers(
        rows,
        tmp_path,
        tmp_path / "weeks",
        tmp_path / "ridge",
        Lines(),
        source=SOURCE,
        form="ridge-outside",
    )
    assert str(np.load(tmp_path / "ridge" / "answers-A-1.npz")["form"]) == "ridge-outside_24"
    with pytest.raises(SystemExit, match="ridge_table is no model of a turbine's own stretch"):
        write_answers(rows, tmp_path, tmp_path / "weeks", out, Lines(), source=SOURCE, form=CONTROL)
    with pytest.raises(SystemExit, match="trees-small is no model of the farm's other turbines"):
        write_answers(rows, tmp_path, tmp_path, out, Lines(), source=SOURCE, form="trees-small")


def test_a_model_on_some_of_the_inputs_is_handed_only_those() -> None:
    features, values, hours, _ = table_and_hours()
    model = Lines()

    answer = on_columns(model, (2, 0))(features, values[:, 0])

    assert model.fitted == [(500, 2)]
    plain = Lines()(features[:, [2, 0]], values[:, 0])
    assert np.array_equal(answer(hours), plain(hours[:, [2, 0]]))


def test_the_cheaper_models_of_a_stretch_are_the_ridge_as_read_unclipped_and_on_two_inputs() -> (
    None
):
    draws = np.random.default_rng(0)
    rows = draws.uniform(0.0, 1.0, size=(300, 6))
    # A temperature that follows the wind's speed alone, which a ridge on the power and the
    # temperature outside is not handed.
    values = 20.0 + 10.0 * rows[:, 0] + draws.normal(scale=0.01, size=300)
    beyond = np.full((1, 6), 0.5)
    beyond[0, 0] = 2.0

    outside = stretch_fit("ridge-outside")(rows, values)
    unclipped = stretch_fit("ridge-unclipped")(rows, values)
    two = stretch_fit("ridge-two")(rows, values)

    assert np.array_equal(outside(rows), ridge_fit(rows, values, 0)(rows))
    assert outside(beyond)[0] < 31.0
    assert unclipped(beyond)[0] == pytest.approx(40.0, abs=0.5)
    assert np.abs(outside(rows) - values).mean() < 0.05
    assert np.abs(two(rows) - values).mean() > 2.0
    moved = rows.copy()
    moved[:, [0, 2, 3, 5]] += 1.0
    assert np.array_equal(two(moved), two(rows))
    with pytest.raises(ValueError, match="forest is no model of a stretch"):
        stretch_fit("forest")
