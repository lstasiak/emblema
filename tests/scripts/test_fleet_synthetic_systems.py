"""Synthetic systems: the real conditions kept, the temperatures drawn, unread turbines kept out."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.fleet_adaptation import digest
from scripts.fleet_hours import SENVION, TARGETS
from scripts.fleet_synthetic_systems import (
    RANDOMISED,
    TRIES,
    Series,
    TurbineModels,
    coupled,
    drawn_system,
    generic_targets,
    latent,
    of_turbines,
    persistent_noise,
    perturbed,
    physics_system,
    read_models,
    retimed,
    scales_of,
    synthetic_series,
)
from scripts.thermal_network import Drivers, kinds_of, regressors
from tests.scripts.test_thermal_network import model

HOURS = 721


def conditions(seed: int, hours: int) -> np.ndarray:
    """A turbine's six known conditions, ``[hours, known]``: wind and power that saturate."""
    generator = np.random.default_rng(seed)
    wind = np.clip(8 + np.cumsum(generator.normal(0, 0.5, hours)), 0, 25)
    daily = np.sin(np.arange(hours) / 24 * 2 * np.pi)
    known = {
        "Wind speed": wind,
        "Power": np.clip(wind / 12, 0, 1) ** 3 * 2000,
        "Rotor speed": np.clip(wind / 10, 0.3, 1.0) * 15,
        "Blade angle (pitch position) A": np.where(wind > 12, wind - 12, 0.0),
        "Nacelle ambient temperature": 1 + daily,
        "Ambient temperature (converter)": 1.2 + daily,
    }
    return np.stack([known[name] for name in SENVION.known], axis=1)


def span(seed: int = 0, hours: int = HOURS) -> Series:
    """A span of a Senvion turbine: wind and power that saturate, a few hours unread."""
    known = conditions(seed, hours)
    target = np.random.default_rng(seed + 100).normal(0, 1, (len(TARGETS), hours))
    target[:, 100:110] = np.nan
    target[3, 300:] = np.nan
    return {
        "target": target,
        "past_covariates": {f"s{i}": known[:, n] for n, i in enumerate(SENVION.conditions)},
        "future_covariates": {f"s{i}": None for i in SENVION.conditions},
    }


KINDS = kinds_of(SENVION)


def fitted(
    *turbines: str, spread: float = 0.005, noise: float = 0.0, **named: float
) -> list[TurbineModels]:
    """A model of each temperature for each turbine, as the audit writes them.

    ``named`` weights are set where the kind has them; ``noise`` is the correlation of every two
    temperatures' innovations.
    """
    shared = np.full((len(KINDS), len(KINDS)), noise)
    np.fill_diagonal(shared, 1.0)
    return [
        TurbineModels(
            turbine,
            tuple(
                model(
                    kind,
                    spread=spread,
                    left=0.05,
                    **{n: v for n, v in named.items() if n in regressors(kind)},
                )
                for kind in KINDS
            ),
            tuple(tuple(float(v) for v in row) for row in shared),
        )
        for turbine in turbines
    ]


def test_the_models_drawn_from_are_those_of_the_turbines_read_alone() -> None:
    models = [*fitted("3"), *fitted("1", lag1=0.9)]

    chosen = of_turbines(models, ["3", "4"])

    assert [one.turbine for one in chosen] == ["3"]
    assert all(m.coefficients[0] == 0.6 for m in chosen[0].models)
    with pytest.raises(ValueError, match="no models of"):
        of_turbines(models, ["5"])


def test_models_read_back_by_turbine_in_the_temperatures_order_and_a_gap_is_refused(
    tmp_path: Path,
) -> None:
    (one,) = fitted("3", noise=0.3)
    records = [
        {"turbine": "3", "channel": c, "target": "t", **m.to_json()}
        for c, m in reversed(list(enumerate(one.models)))
    ]
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": records, "noise": {"3": one.noise}}))

    (read,) = read_models(path)

    assert read == one
    path.write_text(json.dumps({"models": records[1:], "noise": {"3": one.noise}}))
    with pytest.raises(ValueError, match=f"no model of temperatures \\[{len(KINDS) - 1}\\]"):
        read_models(path)


def test_a_turbine_s_noise_must_be_a_correlation_it_can_draw_from() -> None:
    (one,) = fitted("3")
    with pytest.raises(ValueError, match="no correlation"):
        TurbineModels("3", one.models, tuple(r[:-1] for r in one.noise))
    singular = np.ones((len(KINDS), len(KINDS))) * 1.0
    singular[0, 1] = singular[1, 0] = -1.0
    with pytest.raises(ValueError, match="cannot be drawn from"):
        TurbineModels("3", one.models, tuple(tuple(r) for r in singular))


def test_a_turbine_s_shocks_are_correlated_as_its_noise() -> None:
    (one,) = fitted("3", noise=0.6)

    shocks = one.shocks(50_000, np.random.default_rng(2))

    assert shocks.shape == (len(KINDS), 50_000)
    assert np.corrcoef(shocks) == pytest.approx(np.asarray(one.noise), abs=0.02)
    assert shocks.std(axis=1) == pytest.approx(1.0, abs=0.02)


def test_a_system_s_temperatures_of_a_kind_share_their_draw_and_move_together() -> None:
    drivers = Drivers.of(conditions(4, 2000), scales_of([span(4, 2000)]))
    pitch = [c for c, kind in enumerate(KINDS) if kind == "pitch"]
    together = {}
    for noise in (0.95, 0.0):
        (turbine,) = fitted("3", noise=noise, above_rated=0.2, pitch_change=0.2)

        targets, used = physics_system(
            drivers, KINDS, turbine, RANDOMISED, np.random.default_rng(1)
        )

        drawn = {used[c][0].coefficients for c in pitch}
        assert len(drawn) == 1
        changes = np.atleast_2d(np.corrcoef(np.diff(targets[pitch], axis=1)))[
            np.triu_indices(len(pitch), 1)
        ]
        together[noise] = changes
    # The drivers alone move them together in part; the shared innovations nearly as one.
    assert together[0.95].min() > 0.9
    assert together[0.95].min() > together[0.0].max() + 0.3


def test_a_retimed_model_s_roots_are_the_roots_raised_to_one_over_the_scale() -> None:
    # Roots 0.9 and 0.5: lag1 is their sum, lag2 minus their product.
    first, second = retimed(1.4, -0.45, 2.0)
    roots = sorted(np.roots([1.0, -first, -second]).real)
    assert roots == pytest.approx(sorted([0.5**0.5, 0.9**0.5]))
    assert retimed(1.4, -0.45, 1.0) == pytest.approx((1.4, -0.45))


def test_a_perturbed_model_moves_its_temperature_knots_together_and_keeps_its_sources() -> None:
    base = model("stator", left=0.05)
    for seed in range(5):
        moved = perturbed(base, RANDOMISED, np.random.default_rng(seed))
        assert moved.basis.knots == base.basis.knots
        assert np.diff(moved.basis.temperature) == pytest.approx(np.diff(base.basis.temperature))
        assert len(moved.coefficients) == len(base.coefficients)
        assert 0.05 / 2 <= moved.left <= 0.05 * 2


def test_systems_keep_the_real_conditions_and_where_the_real_temperatures_are_missing() -> None:
    spans = [span(0), span(1)]
    models = fitted("3")
    for response, drawn in (("physics", models), ("generic", None)):
        made = synthetic_series(spans, response=response, count=3, seed=7, models=drawn)

        assert len(made) == 3
        for n, system in enumerate(made):
            real = spans[n % 2]
            assert system["target"].shape == (len(TARGETS), HOURS)
            assert np.array_equal(np.isnan(system["target"]), np.isnan(real["target"]))
            for name, values in real["past_covariates"].items():
                assert np.array_equal(system["past_covariates"][name], values)
                assert system["past_covariates"][name] is not values
            assert system["future_covariates"] == real["future_covariates"]
            assert np.isfinite(system["target"][~np.isnan(real["target"])]).all()


def test_the_same_seed_draws_the_same_systems_and_another_seed_others() -> None:
    models = fitted("3")
    spans = [span(0)]
    for response in ("physics", "generic"):
        drawn = {
            seed: digest(
                synthetic_series(spans, response=response, count=2, seed=seed, models=models)
            )
            for seed in (1, 1, 2)
        }
        assert len(drawn) == 2


def test_a_physical_stator_heats_with_its_load_and_a_drifting_model_is_given_up() -> None:
    hot = fitted("3", spread=0.0, load2=0.5)
    (system,) = synthetic_series([span(3, 3000)], response="physics", count=1, seed=1, models=hot)
    stator = system["target"][TARGETS.index("Stator temperature 1")]
    power = system["past_covariates"][f"s{SENVION.power}"]
    read = np.isfinite(stator)
    assert np.corrcoef(stator[read], power[read])[0, 1] > 0.3

    drifting = fitted("4", lag1=1.5, lag2=0.0, constant=1.0)
    with pytest.raises(ValueError, match=f"no turbine drawn in {TRIES} stays in bounds"):
        synthetic_series([span(3)], response="physics", count=1, seed=1, models=drifting)
    # Beside a turbine that stays in bounds, every system is that turbine's, whole.
    drivers = Drivers.of(conditions(3, HOURS), scales_of([span(3)]))
    for seed in range(5):
        _, used = drawn_system(
            drivers, KINDS, [*drifting, *fitted("3")], RANDOMISED, np.random.default_rng(seed)
        )
        assert all(model.coefficients[0] < 1 for model, _ in used)


def test_a_noise_persists_by_a_fraction_below_one_and_has_its_spread() -> None:
    noise = persistent_noise(200_000, 2.0, np.random.default_rng(3))
    innovations = noise[1:] - np.corrcoef(noise[1:], noise[:-1])[0, 1] * noise[:-1]
    assert np.std(innovations) == pytest.approx(2.0, rel=0.02)


def test_a_latent_series_is_standardised_and_a_generic_one_reads_the_conditions() -> None:
    generator = np.random.default_rng(5)
    drawn = latent(300, generator)
    assert drawn.mean() == pytest.approx(0.0, abs=1e-9)
    assert drawn.std() == pytest.approx(1.0)
    conditions = np.random.default_rng(6).normal(size=(500, 6))
    out = generic_targets(conditions, 17, np.random.default_rng(7))
    assert out.shape == (17, 500)
    assert np.isfinite(out).all()


def test_coupled_series_keep_their_level_and_spread_and_move_together() -> None:
    generator = np.random.default_rng(8)
    series = generator.normal(size=(17, 2000)) * np.arange(1, 18)[:, None] + 5.0
    independent = np.abs(
        np.atleast_2d(np.corrcoef(np.diff(series, axis=1)))[np.triu_indices(17, 1)]
    ).mean()
    strongest = 0.0
    for seed in range(20):
        out = coupled(series, np.random.default_rng(seed))
        assert out.mean(axis=1) == pytest.approx(series.mean(axis=1))
        assert out.std(axis=1) == pytest.approx(series.std(axis=1))
        changes = np.atleast_2d(np.corrcoef(np.diff(out, axis=1)))[np.triu_indices(17, 1)]
        strongest = max(strongest, float(np.abs(changes).max()))
    assert independent < 0.03
    assert strongest > 0.5
    assert np.array_equal(
        coupled(series, np.random.default_rng(1)), coupled(series, np.random.default_rng(1))
    )


def test_a_response_other_than_the_two_no_models_for_the_physics_or_no_span_is_refused() -> None:
    with pytest.raises(ValueError, match="no response"):
        synthetic_series([span()], response="ode", count=1, seed=1)
    with pytest.raises(ValueError, match="fitted models"):
        synthetic_series([span()], response="physics", count=1, seed=1)
    with pytest.raises(ValueError, match="no span"):
        synthetic_series([], response="generic", count=1, seed=1)


def test_a_hidden_activity_that_drives_the_pitch_out_of_bounds_is_drawn_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.fleet_synthetic_systems as systems
    from scripts.thermal_network import Drivers

    drawn: list[float] = []
    original = systems.with_hidden_activity

    def extreme_first(drivers: Drivers, widest: float, generator: np.random.Generator) -> Drivers:
        drawn.append(widest)
        if len(drawn) > 1:
            return original(drivers, widest, generator)
        swamped = {n: v * (1e9 if n in systems.ACTIVITY else 1) for n, v in drivers.sources.items()}
        return Drivers(swamped, drivers.references, drivers.read)

    monkeypatch.setattr(systems, "with_hidden_activity", extreme_first)
    models = fitted("3", spread=0.0, above_rated=0.5, pitch_change=0.5)

    (system,) = synthetic_series([span(3)], response="physics", count=1, seed=1, models=models)

    assert len(drawn) == 2
    assert np.isfinite(system["target"][~np.isnan(span(3)["target"])]).all()
