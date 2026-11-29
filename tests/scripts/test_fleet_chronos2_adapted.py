"""Which fit of an arm answers which cell, and the fits that may not answer them."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.chronos2_ladder import CONTEXT
from scripts.fleet_adaptation import FitRecord
from scripts.fleet_chronos2_adapted import (
    answer_trees,
    arm_hybrid,
    asked_trees,
    assigned,
    fit_trees,
    named_as,
    read_tree_hours,
    saving,
    speeding,
)
from scripts.fleet_chronos2_answers import NBM
from scripts.fleet_hours import TARGETS, axis_of, hour_of
from tests.scripts.test_fleet_adaptation import record

AFTER = date(2020, 6, 1)


def fit(
    name: str, answers: tuple[str, ...], read: tuple[str, ...], arm: str = "a", **changed: Any
) -> FitRecord:
    turbines = tuple(f"penmanshiel/{t}" for t in read)
    return record(name=name, answers=answers, turbines=turbines, arm=arm, **changed)


def test_each_cell_goes_to_the_one_fit_that_answers_its_turbine() -> None:
    fits = [fit("f0", ("01", "07"), ("02", "04")), fit("f1", ("02", "04"), ("01", "07"))]
    cells = [
        (5, axis_of("01", AFTER), 0),
        (6, axis_of("04", AFTER), 2),
        (7, axis_of("07", AFTER), 1),
    ]

    out = assigned(fits, cells)

    assert out == {"f0": [cells[0], cells[2]], "f1": [cells[1]]}


def test_two_arms_a_turbine_no_fit_answers_or_a_fit_that_read_it_are_refused() -> None:
    cells = [(5, axis_of("01", AFTER), 0)]
    with pytest.raises(ValueError, match="not to one arm"):
        assigned([fit("f0", ("01",), ()), fit("f1", ("02",), (), arm="b")], cells)
    with pytest.raises(ValueError, match="0 fits answer turbine 01"):
        assigned([fit("f0", ("02",), ())], cells)
    with pytest.raises(ValueError, match="2 fits answer turbine 01"):
        assigned([fit("f0", ("01",), ()), fit("f1", ("01",), ())], cells)
    with pytest.raises(ValueError, match="read turbine 01"):
        assigned([fit("f0", ("01",), ("01",))], cells)


def test_adapters_kept_on_the_way_answer_under_a_name_of_their_own_at_a_constant_rate() -> None:
    constant = [record(schedule="constant", arm="s")]

    assert named_as(constant, "checkpoint", None) == "s"
    assert named_as(constant, "checkpoint-8000", "s_8000") == "s_8000"
    with pytest.raises(ValueError, match="constant rate and a name"):
        named_as(constant, "checkpoint-8000", None)
    with pytest.raises(ValueError, match="constant rate and a name"):
        named_as([record(schedule="linear")], "checkpoint-8000", "s_8000")
    assert named_as(constant, "checkpoint", "s_held", otherwise=True) == "s_held"
    with pytest.raises(ValueError, match="otherwise than the plain median are read under a name"):
        named_as(constant, "checkpoint", None, otherwise=True)


def test_the_trainer_is_told_to_keep_adapters_and_run_faster_only_when_asked() -> None:
    assert saving(None) == {}
    assert saving(8000) == {"save_strategy": "steps", "save_steps": 8000, "save_total_limit": None}
    assert speeding(False, 0) == {}
    assert speeding(True, 0) == {"torch_compile": True}
    assert speeding(False, 2) == {"dataloader_num_workers": 2}
    assert speeding(True, 4) == {"torch_compile": True, "dataloader_num_workers": 4}
    with pytest.raises(ValueError, match="-1 loader workers"):
        speeding(False, -1)


def tree_file(
    path: Path,
    fold: tuple[str, ...],
    read: tuple[str, ...],
    starts: tuple[str, ...],
    *,
    bounded: bool = True,
) -> Path:
    """A file as fleet_tree_hours.py writes it, each array filled with its turbine's number."""
    about = {
        "manifest": "sha256:aa",
        "farm": "penmanshiel",
        "fold": 0,
        "folds": 5,
        "turbines": list(fold),
        "until": "2020-01-01",
        "seed": 1,
    }
    arrays: dict[str, Any] = {
        f"read/{t}": np.full((5, len(TARGETS)), float(t), dtype=np.float32) for t in read
    }
    arrays |= {f"answered/{a}": np.full((3, len(TARGETS)), 9.0, dtype=np.float32) for a in starts}
    if bounded:
        arrays |= {f"windows/{a}": np.array([700, 900], dtype=np.int64) for a in starts}
        arrays |= {
            f"bounded/{a}": np.stack([np.full((48, len(TARGETS)), float(w)) for w in (7, 9)])
            for a in starts
        }
    np.savez_compressed(path, about=np.array(json.dumps(about)), **arrays)
    return path


def test_a_hybrid_fit_reads_the_trees_of_its_own_farm_fold_and_cut(tmp_path: Path) -> None:
    about, arrays = read_tree_hours(tree_file(tmp_path / "t.npz", ("01", "08"), ("02", "04"), ()))

    trees = fit_trees(
        about,
        arrays,
        farm="penmanshiel",
        answers=("08", "01"),
        until=date(2020, 1, 1),
        manifest="sha256:aa",
    )

    assert set(trees) == {"penmanshiel/02", "penmanshiel/04"}
    assert trees["penmanshiel/04"].dtype == np.float64
    assert (trees["penmanshiel/04"] == 4.0).all()
    cut = date(2020, 1, 1)
    with pytest.raises(ValueError, match="the trees' hours are of penmanshiel"):
        fit_trees(
            about, arrays, farm="kelmarsh", answers=("01", "08"), until=cut, manifest="sha256:aa"
        )
    with pytest.raises(ValueError, match="the trees' hours are of penmanshiel"):
        fit_trees(
            about, arrays, farm="penmanshiel", answers=("02", "10"), until=cut, manifest="sha256:aa"
        )
    with pytest.raises(ValueError, match="the trees' hours are of penmanshiel"):
        fit_trees(
            about,
            arrays,
            farm="penmanshiel",
            answers=("01", "08"),
            until=date(2022, 1, 1),
            manifest="sha256:aa",
        )
    with pytest.raises(ValueError, match="the fit reads sha256:bb"):
        fit_trees(
            about, arrays, farm="penmanshiel", answers=("01", "08"), until=cut, manifest="sha256:bb"
        )


def test_a_hybrid_arms_cells_are_handed_the_trees_each_fit_read_and_no_others(
    tmp_path: Path,
) -> None:
    first = axis_of("01", AFTER)
    files = [
        read_tree_hours(tree_file(tmp_path / "f0.npz", ("01", "07"), ("02",), (first,))),
        read_tree_hours(
            tree_file(tmp_path / "f1.npz", ("02", "04"), ("01",), (axis_of("04", AFTER),))
        ),
    ]
    fits = [
        fit("f0", ("01", "07"), ("02", "04"), tree_hours=json.dumps(files[0][0], sort_keys=True)),
        fit("f1", ("02", "04"), ("01", "07"), tree_hours=json.dumps(files[1][0], sort_keys=True)),
    ]

    out = answer_trees(files, fits)

    assert set(out) == {first, axis_of("04", AFTER)}
    assert out[first].span[0] == hour_of(AFTER)
    assert (out[first].span[1] == 9.0).all()
    assert set(out[first].windows) == {700, 900}
    assert (out[first].windows[900] == 9.0).all()
    assert out[first].of(NBM, 700)[0] == 700 - CONTEXT
    unbounded = read_tree_hours(
        tree_file(tmp_path / "u.npz", ("01", "07"), ("02",), (first,), bounded=False)
    )
    with pytest.raises(ValueError, match="no trees' answers bounded to the windows"):
        answer_trees([unbounded, files[1]], fits)
    with pytest.raises(ValueError, match="no file holds the trees the fits read"):
        answer_trees(files[:1], fits)
    with pytest.raises(ValueError, match="no fit read the trees"):
        answer_trees(files, fits[:1])
    with pytest.raises(ValueError, match="two files hold the trees"):
        answer_trees([files[0], files[0], files[1]], fits)
    other = dict(files[0][0]) | {"gaps": True}
    with pytest.raises(ValueError, match="no fit read the trees"):
        answer_trees([(other, files[0][1]), files[1]], fits)


def test_a_fit_asks_for_the_trees_only_as_a_hybrid_and_an_arm_reads_them_in_one_form() -> None:
    asked_trees("residual", Path("t.npz"))
    asked_trees(None, None)
    with pytest.raises(ValueError, match="only one, reads the trees"):
        asked_trees("residual", None)
    with pytest.raises(ValueError, match="only one, reads the trees"):
        asked_trees(None, Path("t.npz"))
    plain = [fit("f0", ("01",), ("02",)), fit("f1", ("02",), ("01",))]
    hybrid = [
        fit("f0", ("01",), ("02",), hybrid="residual"),
        fit("f1", ("02",), ("01",), hybrid="residual"),
    ]
    assert arm_hybrid(plain, handed=False) == ""
    assert arm_hybrid(hybrid, handed=True) == "residual"
    with pytest.raises(ValueError, match="not in one form"):
        arm_hybrid([plain[0], hybrid[1]], handed=True)
    with pytest.raises(ValueError, match="and only theirs"):
        arm_hybrid(plain, handed=True)
    with pytest.raises(ValueError, match="and only theirs"):
        arm_hybrid(hybrid, handed=False)
