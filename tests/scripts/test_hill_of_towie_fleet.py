"""How a farm of another maker's turbines move together, on a farm made to a known pattern."""

from datetime import date

import numpy as np
import pytest

from scripts.fleet_hours import READ_UNTIL, SIEMENS, Turbine, hour_of
from scripts.hill_of_towie_fleet import (
    AFTER_RETROFIT,
    fleet_rows,
    independent_rows,
    retrofit_rows,
    shift_rows,
    shifts,
)


def moving_farm(
    names: tuple[str, ...] = ("T01", "T04", "T13"), moved: float = 0.5
) -> list[Turbine]:
    """Three turbines under one weather from September 2020 on.

    Of the thirty temperatures, every third follows the turbine's power, every third one signal
    the farm shares, and every third is the turbine's own noise. The third temperature of the
    turbine retrofitted early lies ``moved`` higher from the first month after its retrofit;
    T17's sixth lies 0.3 higher from then, and T18 is read only from then.
    """
    rng = np.random.default_rng(8)
    end, first = hour_of(READ_UNTIL), hour_of(date(2020, 9, 1))
    hours_read = end - first
    weather = rng.normal(size=(hours_read, len(SIEMENS.known)))
    # The farm runs at a higher power after the retrofit's date: no turbine's shift, since the
    # temperatures that follow the power follow it there too.
    weather[hour_of(AFTER_RETROFIT[0]) - first :, SIEMENS.known.index(SIEMENS.load)] += 1.0
    shared = rng.normal(size=hours_read)
    turbines = []
    for name in names:
        block = np.empty((hours_read, len(SIEMENS.channels)))
        block[:, list(SIEMENS.conditions)] = weather + 0.1 * rng.normal(size=weather.shape)
        power = block[:, SIEMENS.power]
        for column in range(len(SIEMENS.targets)):
            driver = (power, shared, rng.normal(size=hours_read))[column % 3]
            block[:, column] = driver + 0.05 * rng.normal(size=hours_read)
        after = hour_of(AFTER_RETROFIT[0]) - first
        if name == "T13":
            block[after:, 2] += moved
        if name == "T17":
            block[after:, 5] += 0.3
        if name == "T18":
            block[:after] = np.nan
        values = np.full((end, len(SIEMENS.channels)), np.nan)
        values[first:] = block
        turbines.append(Turbine(name, values, SIEMENS))
    return turbines


def test_the_fleet_is_read_by_how_a_channel_moves_with_the_other_turbines_and_the_power() -> None:
    rows = {row["channel"]: row for row in fleet_rows(moving_farm())}

    with_power, with_farm, alone = (rows[SIEMENS.targets[column]] for column in (0, 1, 2))
    assert with_power["change_with_the_power_median"] == pytest.approx(1.0, abs=0.01)
    assert with_power["changes_between_turbines_median"] == pytest.approx(0.98, abs=0.02)
    assert with_farm["change_with_the_power_median"] == pytest.approx(0.0, abs=0.05)
    assert with_farm["changes_between_turbines_median"] == pytest.approx(1.0, abs=0.01)
    assert alone["changes_between_turbines_median"] == pytest.approx(0.0, abs=0.05)
    assert rows[SIEMENS.load]["change_with_the_power_median"] == pytest.approx(1.0)
    # Unit noise on the turbine it spreads least on, and nought for a channel held at a level.
    assert alone["least_spread_on_a_turbine"] == pytest.approx(1.0, abs=0.05)
    assert {row["turbines"] for row in rows.values()} == {3}
    flat = moving_farm()
    flat[1].values[:, 2] = 7.0
    assert fleet_rows(flat)[2]["least_spread_on_a_turbine"] == 0.0


def test_a_turbines_temperatures_behave_as_the_signals_that_drive_them() -> None:
    rows = independent_rows(moving_farm())

    # Ten temperatures on the power, ten on the shared signal, ten alone and the ambient one:
    # 31 squared over ten squared twice and eleven ones.
    assert [row["temperatures"] for row in rows] == [31, 31, 31]
    for row in rows:
        assert row["behave_as"] == pytest.approx(31**2 / (100 + 100 + 11), abs=0.1)


def test_an_early_retrofits_shift_is_read_beside_the_other_turbines_over_the_same_months() -> None:
    farm = moving_farm(names=("T01", "T04", "T13", "T17", "T18"))
    by_turbine = {turbine.name: shifts(turbine) for turbine in farm}

    rows = {row["channel"]: row for row in retrofit_rows(by_turbine)}

    moved = rows[SIEMENS.targets[2]]
    assert moved["shift_less_the_others"] == pytest.approx(0.5, abs=0.05)
    # T18 has no hour before the retrofit to fit a line on, so three turbines stand beside.
    assert np.isnan(by_turbine["T18"]).all()
    assert (moved["others"], moved["others_median"]) == (3, pytest.approx(0.0, abs=0.05))
    # A temperature that follows the power is where its conditions put it, on every turbine.
    assert rows[SIEMENS.targets[0]]["shift"] == pytest.approx(0.0, abs=0.05)
    assert rows[SIEMENS.targets[0]]["others_highest"] == pytest.approx(0.0, abs=0.05)
    # One of the others moved by 0.3: the highest of them, not their median.
    beside = rows[SIEMENS.targets[5]]
    assert beside["others_highest"] == pytest.approx(0.3, abs=0.05)
    assert beside["others_lowest"] == pytest.approx(0.0, abs=0.05)
    assert beside["others_median"] == pytest.approx(0.0, abs=0.05)
    assert beside["shift_less_the_others"] == pytest.approx(0.0, abs=0.05)
    listed = shift_rows(by_turbine)
    assert len(listed) == 5 * len(SIEMENS.targets)
    assert [row["turbine"] for row in listed[:: len(SIEMENS.targets)]] == sorted(by_turbine)
    own = next(r for r in listed if (r["turbine"], r["channel"]) == ("T13", SIEMENS.targets[2]))
    assert own["shift"] == moved["shift"]
    with pytest.raises(ValueError, match="T13, the turbine retrofitted early, is not among"):
        retrofit_rows({"T01": by_turbine["T01"]})
