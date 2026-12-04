"""The fidelity scores on cases of known truth: alike reads near nought, apart near the most."""

import numpy as np
import pytest

from scripts.fleet_hours import SENVION
from scripts.synthetic_fidelity import (
    WEEK,
    changes_correlation,
    correlation_scores,
    discriminative_score,
    window_features,
)

KINDS = ["pitch", "pitch", "stator"]


def turbine(generator: np.random.Generator, together: float, hours: int = 4 * WEEK) -> np.ndarray:
    """Three temperatures: two siblings whose changes share ``together`` of a common walk."""
    common = generator.normal(size=hours)
    first = together * common + (1 - together) * generator.normal(size=hours)
    second = together * common + (1 - together) * generator.normal(size=hours)
    return np.cumsum(np.stack([first, second, generator.normal(size=hours)]), axis=1)


def span(generator: np.random.Generator, hours: int = 4 * WEEK) -> dict[str, object]:
    power = np.cumsum(generator.normal(size=hours))
    return {"past_covariates": {f"s{SENVION.power}": power}}


def test_a_changes_correlation_is_read_over_the_hours_both_read() -> None:
    generator = np.random.default_rng(1)
    targets = turbine(generator, 1.0)
    targets[1, :100] = np.nan

    found = changes_correlation(targets)

    assert found[0, 1] == pytest.approx(1.0)
    assert abs(found[0, 2]) < 0.15
    assert np.isnan(changes_correlation(targets[:, :20])).all()


def test_the_correlation_score_is_nought_for_alike_and_names_siblings_that_drift_apart() -> None:
    generator = np.random.default_rng(2)
    real = [turbine(generator, 0.9) for _ in range(20)]
    alike = [turbine(generator, 0.9) for _ in range(20)]
    apart = [turbine(generator, 0.0) for _ in range(20)]

    near = correlation_scores(real, alike, KINDS)
    far = correlation_scores(real, apart, KINDS)

    assert near["correlation"] < 0.05
    assert far["correlation_within_kinds"] > 0.9
    assert far["correlation_across_kinds"] < 0.1


def test_a_window_s_features_are_three_a_temperature_and_one_a_pair() -> None:
    generator = np.random.default_rng(3)
    targets = turbine(generator, 0.5, WEEK)
    power = np.cumsum(generator.normal(size=WEEK))
    targets[2] += 0.5 * power

    features = window_features(targets, power)

    assert features.shape == (3 * 3 + 3,)
    assert features[3 * 2 + 2] > 0.3
    assert features[0] == pytest.approx(np.std(np.diff(targets[0])))


def test_the_discriminative_score_is_near_nought_for_alike_and_near_a_half_for_apart() -> None:
    generator = np.random.default_rng(4)
    spans = [span(generator) for _ in range(30)]
    real = [turbine(generator, 0.9) for _ in spans]
    alike = [turbine(generator, 0.9) for _ in spans]
    apart = [turbine(generator, 0.0) for _ in spans]

    assert discriminative_score(spans, real, alike, seed=1) < 0.15
    assert discriminative_score(spans, real, apart, seed=1) > 0.4
