"""The grey-box thermal model: fitted, it recovers the model that ran; run free, it is bounded."""

import numpy as np
import pytest

from scripts.fleet_hours import SENVION
from scripts.thermal_network import (
    BOUND,
    KNOTS,
    REFERENCES,
    SOURCES,
    TEMPERATURE_KNOTS,
    Basis,
    Drivers,
    GreyBox,
    Scales,
    filled,
    kinds_of,
    modulators,
    regressors,
    rows,
)
from tests.support.layouts import ANOTHER

SCALES = Scales(power=(0.0, 1.0), speed=(0.0, 1.0), wind=(0.0, 1.0), rated=0.5)


def drivers(hours: int, seed: int = 1) -> Drivers:
    """Every source wandering in [0, 1] and held through stretches, every hour read."""
    generator = np.random.default_rng(seed)
    names = sorted({name for kind in SOURCES.values() for name in kind})
    sources = {
        name: np.repeat(generator.uniform(0, 1, hours // 3 + 1), 3)[:hours] for name in names
    }
    references = {name: np.sin(np.arange(hours) / (20 + n)) for n, name in enumerate(REFERENCES)}
    return Drivers(sources, references, np.ones(hours, dtype=bool))


def shocks(drivers: Drivers, seed: int) -> np.ndarray:
    """An hour's innovation each, independent."""
    return np.random.default_rng(seed).standard_normal(drivers.hours)


def basis(kind: str = "stator") -> Basis:
    return Basis(
        kind,
        dict.fromkeys(modulators(kind), (0.25, 0.5, 0.75, 0.9)),
        tuple(float(k) for k in np.linspace(-1.0, 1.0, len(TEMPERATURE_KNOTS))),
    )


def model(
    kind: str = "stator", /, *, spread: float = 0.02, left: float = 0.0, **named: float
) -> GreyBox:
    """A stable model: settling weights on the two lags, small random weights elsewhere."""
    names = regressors(kind)
    weights = np.random.default_rng(3).normal(0, spread, len(names))
    weights[names.index("lag1")], weights[names.index("lag2")] = 0.6, 0.1
    for name, value in named.items():
        weights[names.index(name)] = value
    return GreyBox(basis(kind), tuple(float(w) for w in weights), left, 0.0)


def truth_and_run(left: float) -> tuple[GreyBox, Drivers, np.ndarray]:
    """A model with its bends where its temperature runs, as a fit places them, and its run."""
    shown = drivers(6000)
    first = model(left=left)
    reach = first.simulated(shown, shocks(shown, 4))
    assert reach is not None
    truth = GreyBox(Basis.of("stator", [shown], [reach]), first.coefficients, left, 0.0)
    temperature = truth.simulated(shown, shocks(shown, 5))
    assert temperature is not None
    return truth, shown, temperature


def test_a_fit_of_a_run_without_noise_recovers_every_coefficient_that_ran() -> None:
    truth, shown, temperature = truth_and_run(0.0)

    found = GreyBox.fitted(truth.basis, [(shown, temperature)], penalty=1e-12)

    assert np.asarray(found.coefficients) == pytest.approx(np.asarray(truth.coefficients), abs=1e-6)
    assert found.left == pytest.approx(0.0, abs=1e-8)


def test_a_fit_of_a_noisy_run_answers_as_the_model_that_ran_and_leaves_its_noise() -> None:
    truth, shown, temperature = truth_and_run(0.05)

    found = GreyBox.fitted(truth.basis, [(shown, temperature)])

    clean = GreyBox(truth.basis, truth.coefficients, 0.0, 0.0)
    apart = found.answer(shown, temperature) - clean.answer(shown, temperature)
    # A least-squares answer errs by about the noise times the root of coefficients over rows.
    expected = 0.05 * np.sqrt(len(truth.coefficients) / len(temperature))
    assert np.sqrt(np.nanmean(apart**2)) < 1.5 * expected
    assert found.left == pytest.approx(0.05, rel=0.05)


def test_the_rate_of_cooling_follows_the_state_that_sets_it() -> None:
    shown = drivers(50)
    plain = model(spread=0.0)
    set_by = model(spread=0.0, **{"lag1*speed": 0.2, "lag1*wind@1": -0.1})
    wind_before = np.r_[shown.sources["wind"][:1], shown.sources["wind"][:-1]]

    assert plain.rates(shown) == pytest.approx(np.full(50, 0.6))
    assert set_by.rates(shown) == pytest.approx(
        0.6 + 0.2 * shown.sources["speed"] - 0.1 * wind_before
    )


def test_a_run_moves_by_its_shocks_in_units_of_what_the_model_leaves() -> None:
    hours, noisy = drivers(50), model(left=0.5)
    quiet = noisy.simulated(hours, np.zeros(50))
    moved = noisy.simulated(hours, np.eye(50)[10])
    assert quiet is not None
    assert moved is not None
    assert np.allclose(moved[:10], quiet[:10])
    assert moved[10] - quiet[10] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="49 shocks for 50 hours"):
        model().simulated(hours, np.zeros(49))


def test_a_run_that_leaves_the_bound_is_no_run() -> None:
    drifting = model(spread=0.0, lag1=1.2, lag2=0.0, constant=1.0)
    assert drifting.simulated(drivers(500), shocks(drivers(500), 1)) is None
    run = model().simulated(drivers(500), shocks(drivers(500), 1))
    assert run is not None
    assert np.abs(run).max() < BOUND


def test_a_run_settles_where_its_steady_state_lies() -> None:
    held = drivers(400)
    for name in held.sources:
        held.sources[name][:] = 0.5
    for name in held.references:
        held.references[name][:] = 0.0
    settled = model(spread=0.0, constant=0.3, load2=1.0)
    run = settled.simulated(held, shocks(held, 1))
    assert run is not None
    # Steady state: (0.3 + 1.0 * 0.5) / (1 - 0.6 - 0.1), above no temperature knot's reach
    # since the knots' weights are nought.
    assert run[-1] == pytest.approx(0.8 / 0.3)


def test_the_lags_time_constants_are_read_where_their_roots_are_real_within_one() -> None:
    # Roots 0.9 and 0.5: lag1 is their sum, lag2 minus their product.
    assert model(lag1=1.4, lag2=-0.45).time_constants() == pytest.approx(
        (-1 / np.log(0.5), -1 / np.log(0.9))
    )
    assert model(lag1=0.2, lag2=-0.5).time_constants() is None
    assert model(lag1=-0.1, lag2=0.3).time_constants() is None


def test_an_hour_is_fitted_only_where_its_two_hours_before_and_its_conditions_are_read() -> None:
    shown = drivers(8)
    shown.read[5] = False
    temperature = np.arange(8.0)
    temperature[2] = np.nan
    _, _, usable = rows(basis("transformer"), shown, temperature)
    # 0 and 1 lack two hours before, 3 and 4 the temperature 2, 5 and 6 the conditions of 5;
    # 2 may be answered though its own temperature is missing.
    assert np.flatnonzero(usable).tolist() == [2, 7]


def test_a_basis_bends_at_the_quantiles_of_the_hours_it_is_fitted_on() -> None:
    shown = drivers(1000)
    temperature = np.linspace(0, 10, 1000)
    found = Basis.of("transformer", [shown], [temperature])
    assert found.temperature == pytest.approx(tuple(10 * q for q in TEMPERATURE_KNOTS), rel=1e-3)
    assert found.knots["load2"] == pytest.approx(tuple(np.quantile(shown.sources["load2"], KNOTS)))
    with pytest.raises(ValueError, match="no transformer temperature"):
        Basis.of("transformer", [shown], [np.full(1000, np.nan)])
    with pytest.raises(ValueError, match="do not rise"):
        Basis("transformer", basis("transformer").knots, (1.0, 0.0, 2.0, 3.0, 4.0))
    with pytest.raises(ValueError, match="knots"):
        Basis("transformer", {"load2": (0.5,)}, basis("transformer").temperature)


def test_a_model_holds_its_invariants_and_reads_back_as_written() -> None:
    with pytest.raises(ValueError, match="coefficients"):
        GreyBox(basis(), (0.5,), 0.1, 0.0)
    with pytest.raises(ValueError, match="spread"):
        GreyBox(basis(), model().coefficients, -1.0, 0.0)
    written = model("pitch", left=0.3)
    assert GreyBox.from_json(written.to_json()) == written


def test_conditions_are_read_as_fractions_and_gaps_are_held_from_the_hour_before() -> None:
    nan = np.nan
    conditions = np.array(
        [
            [0.2, 0.5, 0.5, 1.0, 3.0, 4.0],
            [0.6, nan, 1.5, 30.0, 3.0, 4.0],
            [0.9, 2.0, 0.5, -1.0, 3.0, 4.0],
        ]
    )
    scales = Scales(power=(0.0, 1.0), speed=(0.5, 1.5), wind=(0.0, 1.0), rated=0.5)
    read = Drivers.of(conditions, scales)
    assert read.read.tolist() == [True, False, True]
    assert read.sources["load"].tolist() == [0.5, 0.5, 1.0]
    assert read.sources["speed"].tolist() == [0.0, 1.0, 0.0]
    assert read.sources["above_rated"] == pytest.approx([0.0, 0.1, 0.4])
    assert read.sources["blade"].tolist() == [1.0, 20.0, -1.0]
    assert read.sources["pitch_change"].tolist() == [0.0, 19.0, 21.0]


def test_a_gap_before_the_first_reading_takes_that_reading() -> None:
    assert filled(np.array([np.nan, np.nan, 2.0, np.nan, 3.0])).tolist() == [2, 2, 2, 2, 3]
    with pytest.raises(ValueError, match="read in no hour"):
        filled(np.full(3, np.nan))


def test_the_wind_is_rated_where_the_load_saturates() -> None:
    wind = np.linspace(0, 20, 2001)
    power = np.clip(wind / 12, 0, 1) ** 3 * 2000
    scales = Scales.of(power, np.linspace(5, 15, 2001), wind)
    assert scales.fraction(np.array([12.0]), "wind")[0] < scales.rated + 0.01
    unread = np.where(power > 1000, np.nan, wind)
    with pytest.raises(ValueError, match="never saturates"):
        Scales.of(power, np.arange(2001.0), unread)
    with pytest.raises(ValueError, match="no range"):
        Scales.of(power, np.ones(2001), wind)


def test_every_senvion_temperature_is_a_kind_of_component_and_another_maker_s_is_not() -> None:
    kinds = kinds_of(SENVION)
    assert len(kinds) == 17
    assert kinds.count("pitch") == 3
    with pytest.raises(ValueError, match="no kind"):
        kinds_of(ANOTHER)
    with pytest.raises(ValueError, match="six conditions"):
        Drivers.of(np.zeros((2, 3)), SCALES, ANOTHER)


def test_a_free_run_s_sensitivities_are_its_errors_derivatives() -> None:
    from scripts.thermal_network import _FreeRuns

    truth, shown, temperature = truth_and_run(0.05)
    runs = _FreeRuns.of(truth.basis, shown, temperature)
    weights = np.asarray(truth.coefficients)
    errors, jacobian = runs.errors(weights)
    for column in (0, 5, len(weights) - 1):
        moved = weights.copy()
        moved[column] += 1e-6
        changed, _ = runs.errors(moved)
        assert (changed - errors) / 1e-6 == pytest.approx(jacobian[:, column], abs=1e-4)


def test_a_refined_model_runs_free_closer_to_a_system_measured_with_noise() -> None:
    # Slow dynamics measured with noise: a fit an hour ahead then splits the lags wrongly and
    # runs free far from the system; the refinement on free runs mends that.
    from scripts.thermal_network import _FreeRuns

    shown = drivers(6000)
    first = model(spread=0.0, lag1=0.85, lag2=0.05, load2=0.3)
    reach = first.simulated(shown, shocks(shown, 4))
    assert reach is not None
    truth = GreyBox(Basis.of("stator", [shown], [reach]), first.coefficients, 0.0, 0.0)
    clean = truth.simulated(shown, shocks(shown, 6))
    assert clean is not None
    measured = clean + np.random.default_rng(7).normal(0, 0.1, len(clean))
    fit = GreyBox.fitted(truth.basis, [(shown, measured)])

    refined = fit.refined([(shown, measured)])

    def run_error(model: GreyBox) -> float:
        runs = _FreeRuns.of(truth.basis, shown, clean)
        errors, _ = runs.errors(np.asarray(model.coefficients))
        return float(np.mean(errors**2))

    assert run_error(refined) < 0.2 * run_error(fit)


def test_a_model_with_a_bend_its_hours_never_cross_is_refined_all_the_same() -> None:
    shown = drivers(3000)
    quiet = model(spread=0.0)
    run = quiet.simulated(shown, shocks(shown, 1))
    assert run is not None
    # Knots far below every reading: the low bends never act, their columns hold nought.
    far = Basis(quiet.basis.kind, quiet.basis.knots, (-90.0, -80.0, 0.0, 1.0, 2.0))
    fit = GreyBox.fitted(far, [(shown, run)])

    refined = fit.refined([(shown, run)])

    assert np.isfinite(refined.coefficients).all()
