"""What the forecaster is fine-tuned on: series before a cut, nothing of the turbines it answers."""

import json
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.fleet_adaptation import (
    LEAST_READ,
    SPAN,
    FitRecord,
    Synthetic,
    digest,
    folds,
    mission_series,
    refused,
    repeats_of,
    scope_of,
    shares_of,
    spans,
    training_series,
    turbine_series,
)
from scripts.fleet_hours import (
    CHANNELS,
    CONDITIONS,
    SENVION,
    TARGETS,
    Turbine,
    axis_of,
    hour_of,
)
from tests.scripts.test_fleet_synthetic_systems import conditions as spans_of_conditions
from tests.scripts.test_fleet_synthetic_systems import fitted
from tests.support.layouts import ANOTHER
from tests.support.pinned import digest_of, patterned

CUT = date(2020, 1, 1)
END = hour_of(CUT) + 24 * 400


def turbine(name: str, level: float = 1.0, first: int = 0) -> Turbine:
    """Read from hour ``first`` to a year past the cut; each hour's value is its index."""
    values = np.full((END, len(CHANNELS)), np.nan)
    values[first:] = level + np.arange(first, END, dtype=np.float64)[:, None]
    return Turbine(name, values)


def record(**changed: Any) -> FitRecord:
    # Any: one test changes one field, of whichever type it has.
    fields: dict[str, Any] = {
        "name": "penmanshiel-fold0",
        "arm": "adapted_fleet",
        "farm": "penmanshiel",
        "answers": ("01", "07"),
        "turbines": ("penmanshiel/02", "penmanshiel/04"),
        "missions": (),
        "share": 0.0,
        "turbine_series": 100,
        "mission_series": 0,
        "until": "2020-01-01",
        "model": "amazon/chronos-2",
        "mode": "lora",
        "rank": 8,
        "steps": 2000,
        "learning_rate": 1e-5,
        "schedule": "linear",
        "context": 2048,
        "batch": 256,
        "save_every": 0,
        "seed": 1,
    }
    fields.update(changed)
    return FitRecord(**fields)


def test_folds_deal_the_sorted_names_in_turn_and_refuse_more_folds_than_names() -> None:
    names = ["07", "01", "15", "02", "04"]

    assert folds(names, 2) == [("01", "04", "15"), ("02", "07")]
    assert folds(names, 5) == [("01",), ("02",), ("04",), ("07",), ("15",)]
    with pytest.raises(ValueError, match="cannot be dealt"):
        folds(names, 6)
    with pytest.raises(ValueError, match="cannot be dealt"):
        folds(names, 0)


def test_a_turbines_spans_end_before_the_cut_and_start_at_its_first_reading() -> None:
    first = hour_of(CUT) - 2 * (SPAN + 1) - 100
    series = turbine_series(turbine("01", first=first), hour_of(CUT))

    assert [s["target"].shape for s in series] == [
        (len(TARGETS), SPAN + 1),
        (len(TARGETS), SPAN + 1),
        (len(TARGETS), 100),
    ]
    assert series[0]["target"][0, 0] == 1.0 + first
    assert series[-1]["target"][0, -1] == 1.0 + hour_of(CUT) - 1
    assert set(series[0]["past_covariates"]) == {f"s{i}" for i in CONDITIONS}
    assert series[1]["past_covariates"][f"s{CONDITIONS[1]}"][0] == 1.0 + first + SPAN + 1
    assert series[0]["future_covariates"] == {f"s{i}": None for i in CONDITIONS}
    assert turbine_series(turbine("01", first=hour_of(CUT) - LEAST_READ + 1), hour_of(CUT)) == []


def test_a_span_reading_too_few_hours_is_left_out() -> None:
    read = np.zeros(3 * (SPAN + 1), dtype=bool)
    read[5 : 5 + LEAST_READ] = True
    read[5 + SPAN + 1 : 5 + SPAN + LEAST_READ] = True
    read[5 + 2 * (SPAN + 1) :] = True

    assert spans(read) == [slice(5, 5 + SPAN + 1), slice(5 + 2 * (SPAN + 1), 3 * (SPAN + 1))]
    assert spans(np.zeros(10, dtype=bool)) == []


def test_the_series_read_nothing_of_the_turbines_left_out_nor_from_the_cut() -> None:
    farm = [turbine("01"), turbine("02", 5.0), turbine("04", 9.0)]
    trained = training_series({"penmanshiel": farm}, left_out={"penmanshiel/02"}, until=CUT)

    changed = [Turbine(t.name, t.values.copy()) for t in farm]
    changed[1].values[:] = -1.0
    for t in changed:
        t.values[hour_of(CUT) :] = -1.0
    again = training_series({"penmanshiel": changed}, left_out={"penmanshiel/02"}, until=CUT)

    assert trained.turbines == ("penmanshiel/01", "penmanshiel/04")
    assert (
        trained.turbine_series
        == len(trained.series)
        == 2 * len(turbine_series(farm[0], hour_of(CUT)))
    )
    assert trained.mission_series == 0
    assert len(again.series) == len(trained.series)
    for a, b in zip(trained.series, again.series, strict=True):
        assert np.array_equal(a["target"], b["target"])


def test_a_turbine_is_left_out_by_its_farm_and_a_farm_beside_is_read_whole() -> None:
    farms = {"kelmarsh": [turbine("1"), turbine("3", 5.0)], "penmanshiel": [turbine("1", 9.0)]}

    trained = training_series(farms, left_out={"kelmarsh/1"}, until=CUT)

    assert trained.turbines == ("kelmarsh/3", "penmanshiel/1")
    with pytest.raises(ValueError, match="left out but not loaded"):
        training_series(farms, left_out={"1"}, until=CUT)


def test_a_fit_answers_a_fold_it_leaves_out_or_a_farm_it_reads_nothing_of() -> None:
    names = ["07", "01", "15", "02"]

    assert scope_of("penmanshiel", names, fold=1, of=2) == (
        ("02", "15"),
        ("penmanshiel/02", "penmanshiel/15"),
    )
    assert scope_of("penmanshiel", names, fold=0, of=4, beside="kelmarsh")[1] == ("penmanshiel/01",)
    assert scope_of("penmanshiel", names, others=("kelmarsh",), missions=True) == (tuple(names), ())
    assert scope_of("penmanshiel", names, others=("kelmarsh", "towie")) == (tuple(names), ())
    farm = "penmanshiel"
    for refusal, asked in (
        (
            "either a fold's farm or other farms",
            lambda: scope_of(farm, names, fold=0, of=2, others=("k",)),
        ),
        (
            "either a fold's farm or other farms",
            lambda: scope_of(farm, names, others=("k",), beside="x"),
        ),
        (
            "missions are read beside other",
            lambda: scope_of(farm, names, fold=0, of=2, missions=True),
        ),
        ("name a fold of the farm, or another farm", lambda: scope_of(farm, names)),
        ("name a fold of the farm, or another farm", lambda: scope_of(farm, names, fold=0)),
        ("folds 0 to 1, not 2", lambda: scope_of(farm, names, fold=2, of=2)),
        ("is the farm answered", lambda: scope_of(farm, names, others=(farm,))),
        ("is the farm answered", lambda: scope_of(farm, names, fold=0, of=2, beside=farm)),
        ("named twice", lambda: scope_of(farm, names, others=("k", "h", "k"))),
    ):
        with pytest.raises(ValueError, match=refusal):
            asked()


def test_the_missions_take_their_share_of_the_series_in_groups_of_at_most_seventeen() -> None:
    farm = [turbine(name, first=hour_of(CUT) - 3 * (SPAN + 1)) for name in ("1", "3")]
    missions = {"M1": np.ones((10 * (SPAN + 1), 20)), "M2": np.ones((4 * (SPAN + 1), 17))}

    trained = training_series(
        {"kelmarsh": farm}, left_out=(), until=CUT, missions=missions, share=0.5, seed=3
    )
    pool = mission_series(missions["M1"])

    assert trained.turbine_series == 6
    assert trained.mission_series == 6
    assert len(trained.series) == 12
    assert all("past_covariates" not in s for s in trained.series[6:])
    assert sorted({s["target"].shape[0] for s in pool}) == [3, 17]
    assert len(pool) == 20
    with pytest.raises(ValueError, match="hold 24 series, not the 54 wanted"):
        training_series({"kelmarsh": farm}, left_out=(), until=CUT, missions=missions, share=0.9)
    with pytest.raises(ValueError, match="cannot take a share"):
        training_series({"kelmarsh": farm}, left_out=(), until=CUT, missions=missions, share=1.0)


def test_a_turbine_held_unread_a_fold_not_loaded_or_a_cut_past_the_years_is_refused() -> None:
    with pytest.raises(ValueError, match="held unread"):
        training_series({"penmanshiel": [turbine("05")]}, left_out=(), until=CUT)
    with pytest.raises(ValueError, match="left out but not loaded"):
        training_series({"penmanshiel": [turbine("01")]}, left_out={"penmanshiel/09x"}, until=CUT)
    with pytest.raises(ValueError, match="may read nothing from 2023"):
        training_series({"penmanshiel": [turbine("01")]}, left_out=(), until=date(2023, 1, 2))


def test_a_fit_refuses_cells_of_turbines_it_read_does_not_answer_or_that_start_before_it() -> None:
    fit = record(answers=("01", "02"))
    after, before = date(2020, 3, 1), date(2019, 12, 1)

    assert refused(fit, [(10, axis_of("01", after), 0)]) == []
    reasons = refused(
        fit,
        [(1, axis_of("02", after), 0), (2, axis_of("07", after), 0), (3, axis_of("01", before), 0)],
    )
    assert any("read turbine 02" in r for r in reasons)
    assert any("does not answer turbine 07" in r for r in reasons)
    assert any("starts before" in r for r in reasons)
    # Another farm's turbine of the same name was read: the farm's own was not.
    beside = record(answers=("02",), turbines=("penmanshiel/04", "kelmarsh/02"))
    assert refused(beside, [(1, axis_of("02", after), 0)]) == []


def test_a_fits_record_reads_back_as_written(tmp_path: Path) -> None:
    fit = record(missions=("ESA-Mission1",), share=0.5, mission_series=100)
    fit.write(tmp_path)

    assert FitRecord.read(tmp_path) == fit
    # A record written before the fits could be compiled or fed by loader workers reads as one
    # that was neither.
    kept = (tmp_path / "fit.json").read_text()
    older = ',\n  "compiled": false,\n  "loader_workers": 0'
    assert older in kept
    (tmp_path / "fit.json").write_text(kept.replace(older, ""))
    assert FitRecord.read(tmp_path) == fit


@pytest.mark.parametrize(
    ("field", "value"), [("complete", True), ("hybrid", "covariate"), ("tree_hours", "{}")]
)
def test_a_record_of_a_retired_arm_reads_only_at_its_plain_value(
    tmp_path: Path, field: str, value: object
) -> None:
    fit = record()
    fit.write(tmp_path)
    data = json.loads((tmp_path / "fit.json").read_text())
    plain = {**data, "complete": False, "hybrid": "", "tree_hours": ""}
    (tmp_path / "fit.json").write_text(json.dumps(plain))
    assert FitRecord.read(tmp_path) == fit

    (tmp_path / "fit.json").write_text(json.dumps({**plain, field: value}))
    with pytest.raises(ValueError, match=f"fitted with {field}"):
        FitRecord.read(tmp_path)


def test_a_senvion_turbines_series_are_what_they_were_to_the_bit() -> None:
    cut = hour_of(CUT)
    values = np.full((END, len(CHANNELS)), np.nan)
    values[cut - 3 * (SPAN + 1) :] = patterned(END - cut + 3 * (SPAN + 1), len(CHANNELS))

    series = turbine_series(Turbine("01", values), cut)

    parts: list[np.ndarray | str] = []
    for one in series:
        parts.append(one["target"])
        for name, covariate in one["past_covariates"].items():
            parts += [name, covariate]
        parts += list(one["future_covariates"])
    assert len(series) == 3
    assert digest_of(*parts) == "e95933d8eaf5e8a044d47bd111cedadbc114c23be18a770d8079f5266c3686cf"


def test_a_farms_series_are_repeated_to_the_whole_numbers_nearest_its_share() -> None:
    half = {"a": Fraction(1, 2), "b": Fraction(1, 2)}

    assert repeats_of({"a": 430, "b": 430}, half) == {"a": 1, "b": 1}
    assert repeats_of({"a": 180, "b": 528}, half) == {"a": 3, "b": 1}
    # Two thirds of the draws to the farm of 135 series beside one of 528: 8 times 135 of 1,608.
    assert repeats_of({"a": 135, "b": 528}, {"a": Fraction(2, 3), "b": Fraction(1, 3)}) == {
        "a": 8,
        "b": 1,
    }


@pytest.mark.parametrize(
    ("counts", "shares", "refusal"),
    [
        ({"a": 5, "b": 5}, {"a": Fraction(1)}, "shares of"),
        ({"a": 5, "b": 5}, {"a": Fraction(1, 2), "b": Fraction(1, 3)}, "parts of one whole"),
        ({"a": 5, "b": 5}, {"a": Fraction(3, 2), "b": Fraction(-1, 2)}, "parts of one whole"),
        ({"a": 5, "b": 0}, {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "hold no series"),
        ({"a": 1, "b": 1000}, {"a": Fraction(1, 2), "b": Fraction(1, 2)}, "no repeats up to"),
    ],
)
def test_shares_that_cannot_be_met_are_refused(
    counts: dict[str, int], shares: dict[str, Fraction], refusal: str
) -> None:
    with pytest.raises(ValueError, match=refusal):
        repeats_of(counts, shares)


def test_farms_at_declared_shares_hand_the_same_series_again_and_record_the_repeats() -> None:
    first = hour_of(CUT) - 2 * (SPAN + 1)
    farms = {
        "kelmarsh": [turbine("1", first=first)],
        "towie": [turbine("T01", 5.0, first=first - 4 * (SPAN + 1))],
    }
    alike = training_series(farms, left_out=(), until=CUT)

    shared = training_series(
        farms, left_out=(), until=CUT, draws={"kelmarsh": Fraction(1, 2), "towie": Fraction(1, 2)}
    )

    assert alike.farm_series == shared.farm_series == (("kelmarsh", 2), ("towie", 6))
    assert (alike.repeats, len(alike.series)) == ((), 8)
    assert shared.repeats == (("kelmarsh", 3), ("towie", 1))
    assert (len(shared.series), shared.turbine_series) == (12, 12)
    # A repeat is the series itself, so the forecaster's side prepares it once.
    assert len({id(one) for one in shared.series}) == 8
    assert digest(shared.series) != digest(alike.series)
    with pytest.raises(ValueError, match="not beside missions"):
        training_series(
            farms,
            left_out=(),
            until=CUT,
            missions={"M1": np.ones((4 * (SPAN + 1), 3))},
            share=0.5,
            draws={"kelmarsh": Fraction(1, 2), "towie": Fraction(1, 2)},
        )


def test_a_digest_tells_series_apart_by_a_value_a_name_and_their_order() -> None:
    one, other = turbine_series(turbine("1", first=hour_of(CUT) - 2 * (SPAN + 1)), hour_of(CUT))
    moved = {**one, "target": one["target"] + 1.0}
    renamed = {**one, "past_covariates": {f"x{k}": v for k, v in one["past_covariates"].items()}}

    assert digest([one, other]) == digest([dict(one), dict(other)])
    assert (
        len({digest(s) for s in ([one, other], [other, one], [moved, other], [renamed, other])})
        == 4
    )


def test_a_record_keeps_its_shares_and_one_written_before_them_reads_as_drawn_alike(
    tmp_path: Path,
) -> None:
    shared = record(
        draws=(("kelmarsh", "2/3"), ("towie", "1/3")),
        repeats=(("kelmarsh", 8), ("towie", 1)),
        farm_series=(("kelmarsh", 135), ("towie", 528)),
    )
    shared.write(tmp_path)
    assert FitRecord.read(tmp_path) == shared

    earlier = json.loads((tmp_path / "fit.json").read_text())
    for field in ("draws", "repeats", "farm_series"):
        del earlier[field]
    (tmp_path / "fit.json").write_text(json.dumps(earlier))
    assert FitRecord.read(tmp_path) == record()


def test_a_turbine_of_another_layout_is_cut_into_series_by_its_own_channels() -> None:
    cut = hour_of(CUT)
    values = np.full((END, len(ANOTHER.channels)), np.nan)
    values[cut - (SPAN + 1) :] = patterned(END - cut + SPAN + 1, len(ANOTHER.channels))

    (one,) = turbine_series(Turbine("T01", values, ANOTHER), cut)

    held = values[cut - (SPAN + 1) : cut]
    assert np.array_equal(one["target"], held[:, :2].T, equal_nan=True)
    # The conditions in the order the layout knows them: power, speed, outside.
    assert list(one["past_covariates"]) == list(one["future_covariates"]) == ["s3", "s5", "s4"]
    assert np.array_equal(one["past_covariates"]["s5"], held[:, 5], equal_nan=True)
    with pytest.raises(ValueError, match="holds 26 columns, not the 6 channels of another"):
        Turbine("T01", np.zeros((3, len(CHANNELS))), ANOTHER)


def test_shares_are_read_as_fractions_and_a_farm_given_twice_or_no_share_is_refused() -> None:
    assert shares_of(["kelmarsh=2/3", "towie=1/3"]) == {
        "kelmarsh": Fraction(2, 3),
        "towie": Fraction(1, 3),
    }
    for stated in (["kelmarsh=1/2", "kelmarsh=1/2"], ["kelmarsh"], ["=1/2"], ["kelmarsh=half"]):
        with pytest.raises(ValueError, match="not one <farm>=<share>"):
            shares_of(stated)


def test_synthetic_systems_take_their_share_of_the_draws_beside_the_real_series_repeated() -> None:
    farm = [turbine("01"), turbine("02", 5.0)]
    alone = training_series({"penmanshiel": farm}, left_out=(), until=CUT)
    beside = Synthetic("generic", Fraction(1, 8), repeats=3)

    trained = training_series({"penmanshiel": farm}, left_out=(), until=CUT, synthetic=beside)

    own = len(alone.series)
    assert len(trained.real) == own
    assert trained.turbine_series == 3 * own
    assert trained.synthetic_series == round(3 * own / 7)
    assert len(trained.series) == 3 * own + trained.synthetic_series
    assert trained.synthetic_series / len(trained.series) == pytest.approx(1 / 8, abs=0.01)
    assert all(trained.series[n] is trained.series[n % own] for n in range(3 * own))
    assert digest(trained.real) == digest(alone.series)


def operating(name: str, seed: int) -> Turbine:
    """A turbine read for the 90 days before the cut, its conditions as a turbine's run."""
    values = np.full((END, len(CHANNELS)), np.nan)
    hours = slice(hour_of(CUT) - 90 * 24, hour_of(CUT))
    span = spans_of_conditions(seed, 90 * 24)
    for n, column in enumerate(CONDITIONS):
        values[hours, column] = span[:, n]
    values[hours, : len(TARGETS)] = np.random.default_rng(seed).normal(
        0, 1, (90 * 24, len(TARGETS))
    )
    return Turbine(name, values)


def test_the_physics_beside_a_fold_draws_nothing_of_a_turbine_left_out() -> None:
    farm = [operating("01", 1), operating("02", 2)]
    fits = fitted("01")
    leaked = [*fits, *fitted("02", load2=50.0, constant=30.0)]
    drawn = [
        training_series(
            {"penmanshiel": farm},
            left_out={"penmanshiel/02"},
            until=CUT,
            synthetic=Synthetic("physics", Fraction(1, 8), repeats=2, models=tuple(models)),
        )
        for models in (fits, leaked)
    ]

    assert digest(drawn[0].series) == digest(drawn[1].series)
    assert drawn[0].synthetic_series > 0


def test_synthetic_systems_beside_missions_shares_or_two_farms_are_refused() -> None:
    beside = Synthetic("generic", Fraction(1, 8), repeats=1)
    farm = [turbine("01")]
    with pytest.raises(ValueError, match="one farm's turbines alone"):
        training_series(
            {"penmanshiel": farm, "kelmarsh": [turbine("1")]},
            left_out=(),
            until=CUT,
            synthetic=beside,
        )
    with pytest.raises(ValueError, match="one farm's turbines alone"):
        training_series(
            {"penmanshiel": farm},
            left_out=(),
            until=CUT,
            synthetic=beside,
            draws={"penmanshiel": Fraction(1)},
        )
    with pytest.raises(ValueError, match="one farm's turbines alone"):
        training_series(
            {"penmanshiel": farm},
            left_out=(),
            until=CUT,
            synthetic=beside,
            missions={"m": np.ones((2000, 3))},
            share=0.5,
        )
    with pytest.raises(ValueError, match="no real series"):
        training_series(
            {"penmanshiel": farm}, left_out={"penmanshiel/01"}, until=CUT, synthetic=beside
        )


@pytest.mark.parametrize(
    ("response", "share", "repeats", "message"),
    [
        ("ode", Fraction(1, 8), 1, "no response"),
        ("generic", Fraction(0), 1, "cannot take a share"),
        ("generic", Fraction(1), 1, "cannot take a share"),
        ("generic", Fraction(1, 8), 0, "handed 1 to"),
        ("generic", Fraction(1, 8), 17, "handed 1 to"),
    ],
)
def test_synthetic_systems_are_asked_for_by_a_response_a_share_and_repeats_within_bounds(
    response: str, share: Fraction, repeats: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Synthetic(response, share, repeats)


def test_a_record_written_before_the_synthetic_systems_reads_as_reading_none(
    tmp_path: Path,
) -> None:
    written = record(synthetic="physics", synthetic_share="1/8", synthetic_series=9, real_repeats=4)
    written.write(tmp_path)
    assert FitRecord.read(tmp_path) == written
    kept = json.loads((tmp_path / "fit.json").read_text())
    for field in ("synthetic", "synthetic_share", "synthetic_series", "real_repeats"):
        del kept[field]
    for field in ("models_digest", "real_digest"):
        del kept[field]
    (tmp_path / "fit.json").write_text(json.dumps(kept))
    assert FitRecord.read(tmp_path) == record()


def test_only_spans_that_read_every_condition_lend_theirs_to_synthetic_systems() -> None:
    blade = CONDITIONS[SENVION.known.index("Blade angle (pitch position) A")]
    unread = operating("01", 1)
    unread.values[: hour_of(CUT) - 60 * 24, blade] = np.nan
    beside = Synthetic("generic", Fraction(1, 2), repeats=1)

    trained = training_series({"penmanshiel": [unread]}, left_out=(), until=CUT, synthetic=beside)

    drawn = trained.series[trained.turbine_series :]
    assert drawn
    assert all(np.isfinite(s["past_covariates"][f"s{blade}"]).sum() >= LEAST_READ for s in drawn)
    unread.values[:, blade] = np.nan
    with pytest.raises(ValueError, match="reads every condition"):
        training_series({"penmanshiel": [unread]}, left_out=(), until=CUT, synthetic=beside)
