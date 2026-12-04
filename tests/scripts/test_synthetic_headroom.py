"""The headroom on synthetic systems: held hours, windows, and a reading of known answers."""

import csv
from pathlib import Path

import numpy as np
import pytest

from scripts.fleet_synthetic_systems import RANDOMISED
from scripts.synthetic_headroom import (
    COLUMNS,
    Reading,
    System,
    forecaster_input,
    held_at,
    systems_of,
    windows_of,
)
from scripts.thermal_network import Drivers
from tests.scripts.test_fleet_synthetic_systems import fitted, span


def test_a_held_hour_reads_the_conditions_of_the_hour_before_and_no_change() -> None:
    hours = 5
    sources = {
        "load": np.arange(5.0),
        "pitch_change": np.full(5, 2.0),
        "load_change": np.full(5, 1.0),
    }
    references = {"nacelle": np.arange(5.0) * 10, "converter": np.arange(5.0)}
    drivers = Drivers(sources, references, np.ones(hours, dtype=bool))

    held = held_at(drivers, 3)

    assert held.sources["load"].tolist() == [0, 1, 2, 2, 4]
    assert held.sources["pitch_change"].tolist() == [2, 2, 2, 0, 2]
    assert held.sources["load_change"][3] == 0.0
    assert held.references["nacelle"].tolist() == [0, 10, 20, 20, 40]
    assert drivers.sources["load"][3] == 3.0


def test_held_out_systems_keep_their_spans_conditions_and_what_each_ran_on() -> None:
    models = fitted("3")
    spans = [span(0), span(1)]

    systems = systems_of(spans, models, 3, seed=1000)

    assert [s.span is spans[n % 2] for n, s in enumerate(systems)] == [True, True, True]
    for system in systems:
        assert len(system.used) == system.targets.shape[0]
        assert np.array_equal(np.isnan(system.targets), np.isnan(system.span["target"]))
    assert RANDOMISED.timing >= 1


def test_a_window_holds_a_reading_of_each_temperature_read_at_it_in_the_47_hours_before() -> None:
    targets = np.ones((4, 200))
    targets[1, 60:120] = np.nan
    system = System({"past_covariates": {"s0": np.arange(200.0)}}, targets, [])

    chosen = windows_of(system, 500, np.random.default_rng(1))

    assert chosen == sorted(chosen)
    assert all(h >= 48 for h in chosen)
    # Temperature 1 is read again at 120 with nothing in the 47 hours before; at 121 it has 120.
    assert 120 not in chosen
    assert {119, 121} <= set(chosen)
    # Over 70 hours, 120 reaches back to temperature 1's readings before 60.
    longer = windows_of(system, 500, np.random.default_rng(1), context=70)
    assert min(longer) == 71
    assert 120 in longer
    handed = forecaster_input(system, 150, held=False, context=70)
    assert handed["target"].shape == (4, 70)
    assert handed["past_covariates"]["s0"].tolist() == list(range(80, 150))
    assert handed["future_covariates"]["s0"].tolist() == [150]


def write_answers(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_a_reading_gives_the_ratio_of_window_losses_and_the_response_s_slope(
    tmp_path: Path,
) -> None:
    rows: list[dict[str, float | int | str]] = []
    generator = np.random.default_rng(2)
    for system in range(30):
        for hour in range(5):
            for channel, kind in enumerate(("stator", "pitch")):
                truth = float(generator.normal())
                change = float(generator.normal())
                rows.append(
                    {
                        "system": system,
                        "hour": hour,
                        "channel": channel,
                        "kind": kind,
                        "truth": truth,
                        "scale": 2.0,
                        # The forecaster errs twice the oracle and follows half its change.
                        "oracle": truth + 0.1,
                        "forecaster": truth + 0.2,
                        "oracle_held": truth + 0.1 - change,
                        "forecaster_held": truth + 0.2 - 0.5 * change,
                        "pooled": truth + 0.4,
                    }
                )
    write_answers(tmp_path / "a.csv", rows)

    reading = Reading.of([tmp_path / "a.csv"])

    assert reading.ratio("forecaster", "oracle") == pytest.approx(4.0)
    assert reading.ratio("forecaster", "pooled") == pytest.approx(0.25)
    assert reading.response() == pytest.approx(0.5)
    assert reading.subset("pitch").response() == pytest.approx(0.5)
    assert len(reading.window_loss("oracle")) == 150
    rows[0]["oracle_held"] = float("nan")
    write_answers(tmp_path / "b.csv", rows)
    assert Reading.of([tmp_path / "b.csv"]).response() == pytest.approx(0.5)
