"""A farm's turbines as the cold-start readings load them."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from emblema.catalog.adapters.readers.greenbyte import GreenbyteCorpusReader
from scripts.fleet_hours import (
    CHANNELS,
    HELD_UNREAD,
    LAYOUTS,
    SENVION,
    SIEMENS,
    Turbine,
    another_farm,
    counterparts,
    farm_layout,
    layout_of,
    loaded,
    loaded_farm,
    standing,
)
from scripts.hill_of_towie_hours import TURBINES, held_unread
from scripts.wind_fleet_audit import held_out
from tests.support.layouts import ANOTHER


def test_the_turbines_refused_are_the_audits_draw_and_no_name_is_shared_by_the_farms() -> None:
    farms = (GreenbyteCorpusReader.KELMARSH, GreenbyteCorpusReader.PENMANSHIEL)
    counts = (2, 4)
    drawn = {
        t for f, n in zip(farms, counts, strict=True) for t in held_out(f.name, f.turbines, n, 1)
    }

    assert drawn | held_unread() == HELD_UNREAD
    names = [*farms[0].turbines, *farms[1].turbines, *TURBINES]
    assert len(set(names)) == len(names)


def test_a_layout_orders_its_channels_and_finds_its_conditions_and_power_among_them() -> None:
    for layout in LAYOUTS:
        assert layout.channels[: len(layout.targets)] == layout.targets
        assert len(set(layout.channels)) == len(layout.channels)
        assert sorted(t for _, names in layout.groups for t in names) == sorted(layout.targets)
    assert (len(SENVION.targets), len(SENVION.known), len(SENVION.channels)) == (17, 6, 26)
    assert (SENVION.conditions, SENVION.currents_at, SENVION.power) == (
        (17, 18, 21, 22, 19, 20),
        (23, 24, 25),
        18,
    )
    # Thirty temperatures, then wind, power and ambient, then the shaft's speed and the pitch.
    assert (len(SIEMENS.targets), len(SIEMENS.known), len(SIEMENS.channels)) == (30, 5, 35)
    assert (SIEMENS.conditions, SIEMENS.currents_at, SIEMENS.power) == (
        (30, 31, 33, 34, 32),
        (),
        31,
    )
    assert not set(SENVION.channels) & set(SIEMENS.channels)


def test_a_files_layout_is_the_one_whose_channels_it_holds_whole() -> None:
    assert layout_of([*SIEMENS.channels, "wtc_GenRpm_mean"]) is SIEMENS
    assert layout_of(list(reversed(SENVION.channels))) is SENVION
    with pytest.raises(ValueError, match=r"holds no \['wtc_AcWindSp_mean'"):
        layout_of(SIEMENS.targets)
    with pytest.raises(ValueError, match=r"holds the channels of \['Senvion', 'Siemens'\] alike"):
        layout_of([*SENVION.channels, *SIEMENS.channels])


def test_every_target_has_a_counterpart_on_the_other_makers_farm_and_a_condition_may_not() -> None:
    assert counterparts(SENVION, replace(SENVION)) == {c: c for c in SENVION.channels}
    for answered, source in ((SIEMENS, SENVION), (SENVION, SIEMENS)):
        pairs = counterparts(answered, source)
        # A temperature answers a temperature, a condition a condition, in the same place.
        for channel, other in pairs.items():
            assert (channel in answered.targets) == (other in source.targets)
            if channel in answered.known:
                assert answered.known.index(channel) == source.known.index(other)
    assert "Ambient temperature (converter)" not in counterparts(SENVION, SIEMENS)
    assert set(SIEMENS.known) <= set(counterparts(SIEMENS, SENVION))
    # The side towards the rotor is the front on both makers' shafts, either way.
    assert counterparts(SIEMENS, SENVION)["wtc_HSRotTmp_mean"] == "Front bearing temperature"
    assert counterparts(SENVION, SIEMENS)["Front bearing temperature"] == "wtc_HSRotTmp_mean"


def test_a_pair_of_makers_without_a_whole_table_is_refused() -> None:
    with pytest.raises(ValueError, match="no table pairs another's channels with Senvion's"):
        counterparts(ANOTHER, SENVION)
    fewer = replace(SIEMENS, targets=(*SIEMENS.targets, "wtc_GenAvgTm_mean"))
    with pytest.raises(ValueError, match=r"leaves \['wtc_GenAvgTm_mean'\] without a pair"):
        counterparts(fewer, SENVION)
    narrower = replace(SENVION, targets=tuple(t for t in SENVION.targets if t != "Temp. top box"))
    with pytest.raises(ValueError, match=r"names \['Temp. top box'\]"):
        counterparts(replace(SIEMENS), narrower)


def test_a_farms_layout_is_the_one_its_turbines_share() -> None:
    senvion = Turbine("1", np.zeros((2, len(SENVION.channels))))
    siemens = Turbine("T01", np.zeros((2, len(SIEMENS.channels))), SIEMENS)

    assert farm_layout([siemens, replace(siemens, name="T04")]) is SIEMENS
    with pytest.raises(ValueError, match=r"\['Senvion', 'Siemens'\] are not one farm's"):
        farm_layout([senvion, siemens])
    with pytest.raises(ValueError, match="no turbine was loaded"):
        farm_layout([])


def test_a_turbine_of_another_makers_farm_is_loaded_in_its_own_layouts_order(
    tmp_path: Path,
) -> None:
    held = [*reversed(SIEMENS.channels), "wtc_GenRpm_mean"]
    means = np.arange(3 * len(held), dtype=np.float64).reshape(3, len(held))
    for name in ("T01", "T02"):
        np.savez(
            tmp_path / f"hourly-{name}.npz",
            hours=np.asarray([4, 5, 7]),
            channels=np.asarray(held),
            means=means,
            counts=np.ones_like(means),
        )

    (turbine,) = loaded(tmp_path, ["T01"])

    assert turbine.layout is SIEMENS
    assert turbine.values.shape[1] == len(SIEMENS.channels)
    # The file's columns run backwards, so the layout's first channel is its last but one.
    assert turbine.values[5, 0] == means[1, held.index(SIEMENS.channels[0])]
    assert np.isnan(turbine.values[6]).all()
    with pytest.raises(ValueError, match=r"\['T02'\] are held unread"):
        loaded_farm(tmp_path)
    np.savez(
        tmp_path / "hourly-T04.npz",
        hours=np.asarray([4]),
        channels=np.asarray(held[2:]),
        means=means[:1, 2:],
        counts=np.ones_like(means[:1, 2:]),
    )
    with pytest.raises(ValueError, match="turbine T04 holds no"):
        loaded(tmp_path, ["T04"])


def written(directory: Path, name: str) -> None:
    np.savez(
        directory / f"hourly-{name}.npz",
        hours=np.arange(5),
        channels=np.asarray(CHANNELS),
        means=np.zeros((5, len(CHANNELS))),
        counts=np.ones((5, len(CHANNELS))),
    )


def test_a_turbine_held_unread_is_refused_before_its_file_is_opened(tmp_path: Path) -> None:
    written(tmp_path, "05")
    written(tmp_path, "07")

    with pytest.raises(ValueError, match=r"\['05'\] are held unread"):
        loaded_farm(tmp_path)
    with pytest.raises(ValueError, match="held unread"):
        loaded(tmp_path, ["6"])
    assert [t.name for t in loaded(tmp_path, ["07"])] == ["07"]


def test_the_farm_answered_is_refused_as_another_farm_under_any_path(tmp_path: Path) -> None:
    own, other = tmp_path / "kelmarsh", tmp_path / "penmanshiel"
    own.mkdir()
    other.mkdir()

    assert another_farm(other, own) == []
    with pytest.raises(ValueError, match="is the farm answered"):
        another_farm(tmp_path / "penmanshiel" / ".." / "kelmarsh", own)


def test_the_hours_that_repeat_the_one_before_on_every_channel_stand_still(tmp_path: Path) -> None:
    # Hours 5 to 7 repeat hour 4 whole; hour 9 repeats hour 8 on one channel alone; hour 12
    # equals hour 10, which does not precede it directly.
    hours = np.asarray([3, 4, 5, 6, 7, 8, 9, 10, 12])
    means = np.asarray(
        [
            *([1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [3.0, 4.0], [3.0, 4.0]),
            *([5.0, 6.0], [5.0, 7.0], [8.0, 9.0], [8.0, 9.0]),
        ],
        dtype=np.float32,
    )
    np.savez(tmp_path / "hourly-T05.npz", hours=hours, means=means)

    assert standing(tmp_path, "T05").tolist() == [5, 6, 7]


def test_an_hour_that_holds_a_channel_unread_never_stands_still(tmp_path: Path) -> None:
    # The second channel reads from the third hour on; the third never does, and is not asked.
    means = np.asarray(
        [[1.0, np.nan, np.nan], [1.0, np.nan, np.nan], [1.0, 2.0, np.nan], [1.0, 2.0, np.nan]],
        dtype=np.float32,
    )
    np.savez(tmp_path / "hourly-1.npz", hours=np.arange(4), means=means)

    assert standing(tmp_path, "1").tolist() == [3]
