"""Which fit of an arm answers which cell, and the fits that may not answer them."""

import json
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.fleet_adaptation import SPAN, FitRecord, digest, training_series
from scripts.fleet_chronos2_adapted import assigned, main, named_as, saving, speeding
from scripts.fleet_hours import CHANNELS, axis_of, hour_of, loaded_farm
from tests.scripts.test_fleet_adaptation import record
from tests.support.pinned import patterned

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
    assert named_as(constant, "checkpoint", "s_held", held=True) == "s_held"
    with pytest.raises(ValueError, match="last hour's conditions are read under a name"):
        named_as(constant, "checkpoint", None, held=True)


def test_the_trainer_is_told_to_keep_adapters_and_run_faster_only_when_asked() -> None:
    assert saving(None) == {}
    assert saving(8000) == {"save_strategy": "steps", "save_steps": 8000, "save_total_limit": None}
    assert speeding(False, 0) == {}
    assert speeding(True, 0) == {"torch_compile": True}
    assert speeding(False, 2) == {"dataloader_num_workers": 2}
    assert speeding(True, 4) == {"torch_compile": True, "dataloader_num_workers": 4}
    with pytest.raises(ValueError, match="-1 loader workers"):
        speeding(False, -1)


def farm_written(directory: Path, names: tuple[str, ...], spans: int) -> Path:
    """A farm's hourly means read for ``spans`` spans before 2020, each turbine its own values."""
    directory.mkdir()
    first = hour_of(date(2020, 1, 1)) - spans * (SPAN + 1)
    for place, name in enumerate(names):
        np.savez(
            directory / f"hourly-{name}.npz",
            hours=np.arange(first, first + spans * (SPAN + 1)),
            channels=np.asarray(CHANNELS),
            means=patterned(spans * (SPAN + 1), len(CHANNELS)) + place,
            counts=np.ones((spans * (SPAN + 1), len(CHANNELS))),
        )
    return directory


def test_the_series_of_a_fit_are_printed_with_its_record_and_no_model_is_loaded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    own = farm_written(tmp_path / "kelmarsh", ("1", "3"), spans=2)
    one = farm_written(tmp_path / "penmanshiel", ("01", "02"), spans=3)
    two = farm_written(tmp_path / "towie", ("T01",), spans=1)
    asked = ["--farm", "kelmarsh", "--hourly", str(own), "--until", "2020-01-01", "--arm", "a"]

    main(
        [
            "series",
            *asked,
            *("--other", "penmanshiel", str(one), "--other", "towie", str(two)),
            *("--draws", "penmanshiel=1/2", "towie=1/2", "--out", str(tmp_path / "fits" / "o2")),
        ]
    )
    printed = capsys.readouterr().out

    written, _, counted = printed.rpartition("series ")
    counted, _, real = counted.partition("real ")
    stated = json.loads(written)
    expected = training_series(
        {"penmanshiel": loaded_farm(one), "towie": loaded_farm(two)},
        left_out=(),
        until=date(2020, 1, 1),
        draws={"penmanshiel": Fraction(1, 2), "towie": Fraction(1, 2)},
    )
    assert counted.split() == ["12", "digest", digest(expected.series)]
    assert (
        real.split()
        == ["7", "digest", digest(expected.real)]
        == ["7", "digest", stated["real_digest"]]
    )
    assert (stated["name"], stated["answers"]) == ("o2", ["1", "3"])
    assert stated["turbines"] == ["penmanshiel/01", "penmanshiel/02", "towie/T01"]
    assert stated["draws"] == [["penmanshiel", "1/2"], ["towie", "1/2"]]
    assert (stated["repeats"], stated["farm_series"]) == (
        [["penmanshiel", 1], ["towie", 6]],
        [["penmanshiel", 6], ["towie", 1]],
    )
    assert not (tmp_path / "fits").exists()

    main(["series", *asked, "--fold", "0", "--folds", "2", "--out", str(tmp_path / "fits" / "s")])
    alike = json.loads(capsys.readouterr().out.rpartition("series ")[0])
    assert (alike["answers"], alike["turbines"]) == (["1"], ["kelmarsh/3"])
    assert (alike["draws"], alike["repeats"], alike["farm_series"]) == ([], [], [])

    beside = ["--synthetic", "generic", "--synthetic-share", "1/8", "--real-repeats", "7"]
    main(["series", *asked, "--fold", "0", "--folds", "2", *beside, "--out", str(tmp_path / "g")])
    drawn = json.loads(capsys.readouterr().out.rpartition("series ")[0])
    assert (drawn["synthetic"], drawn["synthetic_share"], drawn["real_repeats"]) == (
        "generic",
        "1/8",
        7,
    )
    assert (drawn["turbine_series"], drawn["synthetic_series"]) == (14, 2)
    assert drawn["real_digest"] == alike["real_digest"]


@pytest.mark.parametrize(
    ("more", "refusal"),
    [
        (["--other", "kelmarsh", "DIR"], "is the farm answered"),
        (["--other", "penmanshiel", "DIR", "--draws", "penmanshiel"], "not one <farm>=<share>"),
        (["--other", "penmanshiel", "DIR", "--draws", "penmanshiel=1/0"], "not one <farm>=<share>"),
        (["--other", "penmanshiel", "DIR", "--draws", "towie=1"], "shares of"),
        (["--fold", "0", "--folds", "1", "--real-repeats", "4"], "given with --synthetic"),
        (["--fold", "0", "--folds", "1", "--synthetic", "physics"], "of --network-models"),
        (
            ["--fold", "0", "--folds", "1", "--synthetic", "generic", "--network-models", "DIR"],
            "read no models",
        ),
        (["--fold", "0", "--folds", "1", "--synthetic", "generic"], "is no share"),
        (
            ["--fold", "0", "--folds", "1", "--synthetic", "generic", "--synthetic-share", "2"],
            "cannot take a share",
        ),
    ],
)
def test_a_fit_that_cannot_be_built_is_refused_in_words(
    tmp_path: Path, more: list[str], refusal: str
) -> None:
    own = farm_written(tmp_path / "kelmarsh", ("1",), spans=1)
    other = farm_written(tmp_path / "penmanshiel", ("01",), spans=1)
    asked = ["series", "--farm", "kelmarsh", "--hourly", str(own), "--until", "2020-01-01"]
    asked += ["--arm", "a", "--out", str(tmp_path / "fit")]

    with pytest.raises(SystemExit, match=refusal):
        main([*asked, *(str(other) if word == "DIR" else word for word in more)])
