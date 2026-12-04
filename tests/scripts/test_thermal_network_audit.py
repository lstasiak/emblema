"""The model's audit: fitted per turbine and across the other folds, answered after a start."""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from scripts.fleet_hours import (
    CHANNELS,
    CONDITIONS,
    ORIGIN,
    SENVION,
    TARGETS,
    Turbine,
    axis_of,
    hour_of,
)
from scripts.fleet_synthetic_systems import read_models
from scripts.thermal_network import Basis, GreyBox, kinds_of
from scripts.thermal_network_audit import (
    LEAST_EIGENVALUE,
    LEAST_ROWS,
    answer_cells,
    correlation,
    fit_all,
    noise_of,
    reads_of,
    scales_of,
    write_fits,
    write_models,
)
from tests.scripts.test_fleet_synthetic_systems import conditions
from tests.scripts.test_thermal_network import model, shocks

HOURS = 4000
STATOR = TARGETS.index("Stator temperature 1")


def farm(names: tuple[str, ...]) -> list[Turbine]:
    """Turbines whose stator runs one model without noise and whose other temperatures wander."""
    out = []
    for place, name in enumerate(names):
        values = np.full((HOURS, len(CHANNELS)), np.nan)
        values[:, list(CONDITIONS)] = conditions(place, HOURS)
        walk = np.random.default_rng(place).normal(0, 0.1, (HOURS, len(TARGETS)))
        values[:, : len(TARGETS)] = np.cumsum(walk, axis=0)
        out.append(Turbine(name, values))
    reads = reads_of(out, scales_of(out, HOURS))
    first = model("stator", spread=0.005, load2=0.5)
    reach = first.simulated(reads[0].drivers, shocks(reads[0].drivers, 1))
    assert reach is not None
    truth = GreyBox(Basis.of("stator", [reads[0].drivers], [reach]), first.coefficients, 0.0, 0.0)
    for turbine, read in zip(out, reads, strict=True):
        run = truth.simulated(read.drivers, shocks(read.drivers, 2))
        assert run is not None
        turbine.values[:, STATOR] = run
    return out


def test_each_turbine_s_own_model_answers_its_stator_as_the_model_that_ran() -> None:
    turbines = farm(("1", "3", "4", "5"))
    reads = reads_of(turbines, scales_of(turbines, HOURS))

    table, own, fleet = fit_all(reads, kinds_of(SENVION), cut=HOURS, of=2)

    stator = [row for row in table if row["channel"] == STATOR]
    assert [row["turbine"] for row in stator] == ["1", "3", "4", "5"]
    for row in stator:
        assert row["left"] == pytest.approx(0.0, abs=1e-3)
    for read in reads:
        answer = own[read.name, STATOR].answer(read.drivers, read.temperature(STATOR))
        assert np.nanmax(np.abs(answer - read.temperature(STATOR))) < 1e-2
    assert set(own) == set(fleet) == {(t.name, c) for t in turbines for c in range(len(TARGETS))}


def test_a_fleet_model_reads_none_of_its_own_fold() -> None:
    turbines = farm(("1", "3", "4", "5"))
    changed = [Turbine(t.name, t.values.copy()) for t in turbines]
    # Folds of two: ("1", "4") and ("3", "5"); a fold's stator changed leaves its fleet model be.
    changed[2].values[:, STATOR] += np.random.default_rng(9).normal(0, 1, HOURS)
    kinds = kinds_of(SENVION)

    _, _, fleet = fit_all(reads_of(turbines, scales_of(turbines, HOURS)), kinds, HOURS, 2)
    _, _, other = fit_all(reads_of(changed, scales_of(changed, HOURS)), kinds, HOURS, 2)

    assert fleet["1", STATOR] == other["1", STATOR]
    assert fleet["3", STATOR] != other["3", STATOR]


def test_a_cell_is_answered_only_where_its_two_hours_before_lie_after_the_start(
    tmp_path: Path,
) -> None:
    turbines = farm(("1", "3"))
    reads = reads_of(turbines, scales_of(turbines, HOURS))
    table, own, _ = fit_all(reads, kinds_of(SENVION), cut=HOURS, of=2)
    start = ORIGIN + timedelta(days=100)
    first = hour_of(start)
    cells = [(first + n, axis_of("1", start), STATOR) for n in (0, 1, 2, 30)]

    out = answer_cells(cells, {r.name: r for r in reads}, {"physics_own": own})

    assert sorted(out["physics_own"]) == [cells[2], cells[3]]
    truth = turbines[0].values[:, STATOR]
    assert out["physics_own"][cells[3]] == pytest.approx(truth[first + 30], abs=1e-2)

    write_fits(tmp_path / "fits.csv", table)
    header = (tmp_path / "fits.csv").read_text().splitlines()[0].split(",")
    assert header[:4] == ["turbine", "channel", "target", "kind"]
    noise = noise_of(reads, own, HOURS, len(TARGETS))
    write_models(tmp_path / "models.json", own, TARGETS, noise)
    written = json.loads((tmp_path / "models.json").read_text())
    assert len(written["models"]) == len(own)
    read = {one.turbine: one for one in read_models(tmp_path / "models.json")}
    assert read["3"].models[STATOR] == own["3", STATOR]
    assert np.asarray(read["1"].noise) == pytest.approx(noise["1"], abs=1e-6)


def test_a_correlation_of_columns_read_in_part_is_read_over_the_rows_both_read() -> None:
    generator = np.random.default_rng(4)
    rows = 20_000
    common = generator.normal(size=rows)
    left = np.stack(
        [
            common + 0.5 * generator.normal(size=rows),
            common + 0.5 * generator.normal(size=rows),
            generator.normal(size=rows),
            np.zeros(rows),
        ],
        axis=1,
    )
    left[: rows // 2, 0] = np.nan
    left[LEAST_ROWS // 2 :, 2] = np.nan

    found = correlation(left)

    # One and two share a common part of variance 1 in 1.25; three is read with one in too few
    # rows and four never moves: both taken as uncorrelated.
    assert found[0, 1] == pytest.approx(0.8, abs=0.02)
    assert found[0, 2] == pytest.approx(0.0, abs=1e-2)
    assert found[3, :3] == pytest.approx(0.0, abs=1e-2)
    assert np.diag(found) == pytest.approx(1.0)
    assert np.linalg.eigvalsh(found).min() > 0


def test_a_correlation_no_system_could_draw_from_is_brought_to_the_nearest_it_can() -> None:
    # Pairwise over different rows, three columns can read as no matrix of correlations is.
    generator = np.random.default_rng(5)
    base = generator.normal(size=(3 * LEAST_ROWS, 2))
    left = np.full((3 * LEAST_ROWS, 3), np.nan)
    first, second, third = (slice(n * LEAST_ROWS, (n + 1) * LEAST_ROWS) for n in range(3))
    left[first, 0], left[first, 1] = base[first, 0], base[first, 0]
    left[second, 1], left[second, 2] = base[second, 0], base[second, 0]
    left[third, 0], left[third, 2] = base[third, 0], -base[third, 0]
    left[: LEAST_ROWS * 3 : 7] = base[: LEAST_ROWS * 3 : 7, :1]

    found = correlation(left)

    assert np.linalg.eigvalsh(found).min() >= LEAST_EIGENVALUE / 2
    assert np.diag(found) == pytest.approx(1.0)
    np.linalg.cholesky(found)
