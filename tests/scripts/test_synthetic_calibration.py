"""The calibration's statistics and its rule: a width passes only where the systems look real."""

import numpy as np
import pytest

from scripts.synthetic_calibration import (
    compared,
    grid,
    passes,
    statistics,
    system_of_statistics,
)

NAN = float("nan")


def test_a_run_s_statistics_are_its_spread_forgetting_response_and_coherence() -> None:
    generator = np.random.default_rng(1)
    power = np.cumsum(generator.normal(0, 1, 2000))
    run = np.empty(2000)
    run[0] = 0.0
    for hour in range(1, 2000):
        run[hour] = 0.9 * run[hour - 1] + 0.5 * (power[hour] - power[hour - 1])
    sibling = run + generator.normal(0, 0.05, 2000)
    found = statistics(run, power, sibling)
    assert found is not None
    spread, forgetting, response, coherence = found
    assert spread == pytest.approx(np.std(run))
    assert forgetting == pytest.approx(1 - np.corrcoef(run[:-1], run[1:])[0, 1])
    assert response > 0.9
    assert coherence == pytest.approx(np.corrcoef(np.diff(run), np.diff(sibling))[0, 1])
    alone = statistics(run, power, None)
    assert alone is not None
    assert np.isnan(alone[3])
    assert statistics(np.full(2000, np.nan), power, None) is None


def test_a_temperature_s_siblings_are_the_others_of_its_kind_in_the_system() -> None:
    generator = np.random.default_rng(2)
    power = np.cumsum(generator.normal(0, 1, 2000))
    common = np.cumsum(generator.normal(0, 1, 2000))
    targets = np.stack(
        [common + generator.normal(0, 0.01, 2000), common, np.cumsum(generator.normal(0, 1, 2000))]
    )

    found = system_of_statistics(targets, power, ["pitch", "pitch", "stator"])

    assert [kind for kind, _ in found] == ["pitch", "pitch", "stator"]
    assert found[0][1][3] > 0.99
    assert np.isnan(found[2][1][3])


@pytest.mark.parametrize(
    ("statistic", "real", "systems", "low", "high", "expected"),
    [
        ("spread", 1.0, 1.4, 0.5, 2.0, True),
        ("spread", 1.0, 1.6, 0.5, 2.0, False),
        ("forgetting", 0.1, 0.12, 0.05, 0.2, True),
        ("forgetting", 0.1, 0.14, 0.05, 0.2, False),
        ("response", 0.3, 0.2, 0.1, 0.4, False),
        ("response", 0.03, -0.01, -0.1, 0.1, True),
        ("response", 0.3, 0.3, 0.31, 0.5, False),
        ("coherence", 0.9, 0.86, 0.5, 0.95, True),
        ("coherence", 0.9, 0.6, 0.5, 0.95, False),
    ],
    ids=[
        "within",
        "too wide",
        "forgets alike",
        "forgets too fast",
        "responds too weakly",
        "near nought by margin",
        "real outside the systems' range",
        "coheres by margin",
        "coheres too little",
    ],
)
def test_a_width_passes_where_the_median_is_near_and_the_real_one_is_covered(
    statistic: str, real: float, systems: float, low: float, high: float, expected: bool
) -> None:
    assert passes(statistic, real, systems, low, high) is expected


def test_systems_are_held_to_the_reference_and_must_cover_the_real_spans() -> None:
    spread = [float(x) for x in np.linspace(0.5, 2.6, 11)]
    real: dict[str, list[tuple[float, ...]]] = {
        "stator": [(1.0, 0.1, 0.3, NAN)] * 5,
        "pitch": [(1.0, 0.1, 0.3, 0.9)] * 5,
    }
    # The reference's runs cover the real medians, and its coherence lies near the real one.
    reference: dict[str, list[tuple[float, ...]]] = {
        kind: [(x, x / 10, x * 0.3, coherent) for x in spread]
        for kind, coherent in (("stator", NAN), ("pitch", 0.92))
    }
    rows = compared(real, reference, reference)
    assert [(r["kind"], r["statistic"], r["passes"]) for r in rows] == [
        ("pitch", "spread", True),
        ("pitch", "forgetting", True),
        ("pitch", "response", True),
        ("pitch", "coherence", True),
        ("stator", "spread", True),
        ("stator", "forgetting", True),
        ("stator", "response", True),
    ]
    # Systems near the reference's median but too narrow to cover the real one fail it.
    narrow: dict[str, list[tuple[float, ...]]] = {"stator": [(1.4, 0.14, 0.42, NAN)] * 11}
    rows = compared({"stator": real["stator"]}, narrow, {"stator": reference["stator"]})
    assert [r["passes"] for r in rows] == [False, False, False]


def test_a_statistic_the_reference_itself_misses_holds_the_systems_to_the_reference_alone() -> None:
    real: dict[str, list[tuple[float, ...]]] = {"pitch": [(1.0, 0.1, 0.3, 0.98)] * 5}
    # The models run free never reach the real coherence; a width that keeps it passes, one
    # that moves it away does not.
    reference: dict[str, list[tuple[float, ...]]] = {
        "pitch": [(x, x / 10, x * 0.3, 0.6) for x in np.linspace(0.5, 1.5, 11)]
    }
    kept = compared(real, reference, reference)
    moved: dict[str, list[tuple[float, ...]]] = {
        "pitch": [(x, x / 10, x * 0.3, 0.3) for x in np.linspace(0.5, 1.5, 11)]
    }
    assert [r["passes"] for r in kept] == [True, True, True, True]
    assert [r["passes"] for r in compared(real, moved, reference)] == [True, True, True, False]


def test_a_comparison_fails_a_kind_with_no_run_in_bounds() -> None:
    real: dict[str, list[tuple[float, ...]]] = {"stator": [(1.0, 0.1, 0.3, NAN)] * 5}
    rows = compared(real, {"stator": []})
    assert [r["passes"] for r in rows] == [False, False, False]


def test_the_grid_runs_from_the_widest_randomisation() -> None:
    points = grid()
    first, last = points[0], points[-1]
    assert (first.timing, first.sources, first.narrow, first.noise, first.hidden) == (
        1.25,
        2.0,
        1.1,
        1.5,
        1.0,
    )
    assert (last.timing, last.sources, last.narrow, last.noise, last.hidden) == (1, 1, 1, 1, 0)
