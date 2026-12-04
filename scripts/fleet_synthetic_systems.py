r"""Synthetic systems the published forecaster is fine-tuned on beside a farm's turbines.

A synthetic system keeps a real span's operating conditions — the wind, the power, the rotor's
speed, a blade's angle and the two ambient temperatures, hour by hour as a turbine of the farm
read them — and replaces its seventeen temperatures with ones drawn as a turbine's might respond
to those conditions. The conditions come from the spans the fit reads anyway, so a system holds
nothing of a turbine the fit must not read, and the forecaster meets the farm's own mix of
conditions; only the response is new. Each temperature is missing where the real one was. Two
kinds of response, at the same share of the draws:

- ``physics``: one turbine the fit reads, each of its temperatures a free run of its own
  grey-box thermal model (``thermal_network.py``, fitted by ``thermal_network_audit.py``) with
  the parameters randomised around the fitted values, as simulators are randomised around an
  identified system so that what is learnt holds for the family, not for one fit: the time
  constants, the gains of each source and of the references, the bends in the temperature and
  the rate of cooling each scaled by a drawn factor, the temperature's bends moved, the noise
  rescaled; a run that drifts out of bounds is drawn again. The temperatures of a kind share
  their draw, and the hours' innovations are drawn together, correlated as the turbine's own
  models leave them: a system's temperatures move together as one turbine's do, its pitch
  motors almost as one. A pitch motor's heat comes from how much the blades move, which an
  hourly mean of their angle carries only in part: the pitch's sources are scaled by a hidden
  activity shared by the system's motors and its hub.
- ``generic``: each temperature a random mix of the conditions, each passed through a random
  shape and smoothed or delayed by a random number of hours, and of a few latent series drawn
  from Gaussian processes of random kernels, with a noise that persists; then the temperatures
  coupled by a drawn mixing matrix, dense or sparse, at the hour or across a few hours, as the
  published forecaster's own synthetic multivariate data are (its instantaneous and sequential
  multivariatizers). It controls whether any learnt response to covariates, not the physics, is
  what a fit gains.

The conditions are read as fractions of the range of the spans handed, not of the farm's, so
nothing of a turbine left out enters a system through its scales either.
A system is drawn by the fit's seed and its own index, so the same fit draws the same systems.
Only numpy and the standard library are imported, so the forecaster's own environment builds the
same systems the tests check.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from scripts.fleet_hours import SENVION, Layout
from scripts.thermal_network import (
    REFERENCES,
    SOURCES,
    Basis,
    Drivers,
    GreyBox,
    Scales,
    filled,
    kinds_of,
    regressors,
)

Floats = NDArray[np.float64]
# A series of the forecaster's training inputs, as ``fleet_adaptation.Series``: the target, and
# covariates by name.
Series = dict[str, Any]
RESPONSES = ("physics", "generic")
# A steady state is kept through a change of time constants only where both lags leave this
# much of the hour's input to settle by.
HELD_LEAST = 0.02
# Draws of a kind's model before a span is given up on.
TRIES = 20
# The kinds whose heat follows the blades' movement, part of it hidden, and the sources of that
# movement.
HIDDEN_KINDS = ("pitch", "hub")
ACTIVITY = ("above_rated", "pitch_change", "load_change", "wind_change")


@dataclass(frozen=True)
class Randomisation:
    """How far a fitted model is randomised: each the widest factor drawn, on a log scale.

    Invariant: every width is at least one, the hidden activity's at least nought.

    Attributes:
        timing: The time constants'.
        sources: Each source's gains'.
        narrow: The references', the temperature's bends' and the rate of cooling's: they hold
            a component near the air around it and set its dynamics, and moved far make the run
            drift.
        noise: The noise's.
        hidden: How far the pitch's hidden activity may scale its sources.
    """

    timing: float
    sources: float
    narrow: float
    noise: float
    hidden: float

    def __post_init__(self) -> None:
        widths = (self.timing, self.sources, self.narrow, self.noise)
        if min(widths) < 1 or self.hidden < 0:
            raise ValueError(f"widths {widths} and hidden activity {self.hidden} cannot be drawn")


# The noise's persistence from one hour to the next is drawn up to this.
MOST_PERSISTENCE = 0.9
# A generic temperature reads up to this many conditions, smoothed over up to this many hours or
# delayed by up to this many; each system draws this many latent series.
MOST_INPUTS = 3
LONGEST_SMOOTHING = 24.0
LONGEST_DELAY = 3
LATENTS = 3
SHAPES: dict[str, Callable[[Floats], Floats]] = {
    "identity": lambda x: x,
    "square": lambda x: x**2,
    "absolute": np.abs,
    "tanh": np.tanh,
    "positive": lambda x: np.maximum(x, 0.0),
}


# The widths the systems are drawn with: the widest on the calibration's grid whose systems keep
# every kind's spread, forgetting, response to the power and coherence near the fitted models'
# and cover the real spans' on both farms (``synthetic_calibration.py``). The sources' gains and
# the dynamics' terms are left as fitted, and the pitch's activity unscaled: any of them drawn
# spreads the cabinets past the fleet or parts a turbine's pitch motors further than real ones.
RANDOMISED = Randomisation(timing=1.25, sources=1.0, narrow=1.0, noise=1.5, hidden=0.0)


@dataclass(frozen=True)
class TurbineModels:
    """One turbine's own models, one a temperature in the layout's order, and their noise's.

    Invariant: the noise's correlation is square over the models, with a unit diagonal, and can
    be drawn from (positive definite).

    Attributes:
        turbine: The turbine's name.
        models: Each temperature's model.
        noise: The correlation of what the models leave an hour ahead, temperature by temperature.
    """

    turbine: str
    models: tuple[GreyBox, ...]
    noise: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        matrix = np.asarray(self.noise, dtype=np.float64)
        count = len(self.models)
        if matrix.shape != (count, count) or not np.allclose(np.diag(matrix), 1.0):
            raise ValueError(f"turbine {self.turbine}'s noise is no correlation of {count}")
        try:
            np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(f"turbine {self.turbine}'s noise cannot be drawn from") from error

    def shocks(self, hours: int, generator: np.random.Generator) -> Floats:
        """Each temperature's innovations, ``[temperatures, hours]``, correlated as its own."""
        lower = np.linalg.cholesky(np.asarray(self.noise, dtype=np.float64))
        return np.asarray(lower @ generator.standard_normal((len(self.models), hours)))


def read_models(path: Path) -> list[TurbineModels]:
    """The turbines' own models and noise ``thermal_network_audit.py`` wrote.

    Raises:
        ValueError: If a turbine lacks the model of a temperature.
    """
    data = json.loads(path.read_text())
    by_turbine: dict[str, dict[int, GreyBox]] = {}
    for record in data["models"]:
        by_turbine.setdefault(record["turbine"], {})[int(record["channel"])] = GreyBox.from_json(
            record
        )
    out = []
    for name, models in sorted(by_turbine.items()):
        noise = data["noise"][name]
        missing = sorted(set(range(len(noise))) - set(models))
        if missing:
            raise ValueError(f"turbine {name} has no model of temperatures {missing}")
        out.append(
            TurbineModels(
                name,
                tuple(models[channel] for channel in range(len(noise))),
                tuple(tuple(float(v) for v in row) for row in noise),
            )
        )
    return out


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def of_turbines(fitted: Sequence[TurbineModels], turbines: Sequence[str]) -> list[TurbineModels]:
    """The models of ``turbines`` alone.

    Raises:
        ValueError: If none of them has models.
    """
    out = [one for one in fitted if one.turbine in turbines]
    if not out:
        raise ValueError(f"no models of the turbines {sorted(turbines)}")
    return out


def conditions_of(series: Series, layout: Layout = SENVION) -> Floats:
    """A series' known conditions, ``[hours, known]`` in the layout's order of ``known``."""
    covariates = series["past_covariates"]
    return np.stack([covariates[f"s{i}"] for i in layout.conditions], axis=1)


def conditions_read(span: Series, least: int, layout: Layout = SENVION) -> bool:
    """Whether every condition of the span is read in at least ``least`` hours."""
    read = np.isfinite(conditions_of(span, layout)).sum(axis=0)
    return bool((read >= least).all())


def scales_of(spans: Sequence[Series], layout: Layout = SENVION) -> Scales:
    """The scales of the spans' conditions together."""
    stacked = np.concatenate([conditions_of(s, layout) for s in spans])
    known = {name: n for n, name in enumerate(layout.known)}
    return Scales.of(
        stacked[:, known["Power"]],
        stacked[:, known["Rotor speed"]],
        stacked[:, known["Wind speed"]],
    )


def persistent_noise(hours: int, spread: float, generator: np.random.Generator) -> Floats:
    """A noise whose innovations have ``spread`` and that persists by a drawn fraction an hour."""
    persistence = generator.uniform(0.0, MOST_PERSISTENCE)
    shocks = generator.normal(0.0, spread, hours)
    out = np.empty(hours)
    out[0] = shocks[0] / np.sqrt(1 - persistence**2)
    for hour in range(1, hours):
        out[hour] = persistence * out[hour - 1] + shocks[hour]
    return out


def factor(generator: np.random.Generator, widest: float) -> float:
    """A factor drawn evenly on a log scale between ``1 / widest`` and ``widest``."""
    return float(np.exp(generator.uniform(-np.log(widest), np.log(widest))))


def retimed(first: float, second: float, scale: float) -> tuple[float, float]:
    """The two lags whose roots are the given lags' with every time constant ``scale`` times."""
    roots = np.roots([1.0, -first, -second]).astype(np.complex128)
    moved = np.abs(roots) ** (1 / scale) * np.exp(1j * np.angle(roots))
    return float(np.real(moved.sum())), float(-np.real(moved.prod()))


def perturbed(model: GreyBox, widths: Randomisation, generator: np.random.Generator) -> GreyBox:
    """The model randomised around its fitted values.

    Its time constants are scaled by one drawn factor, and its inputs' coefficients by the change
    that keeps their steady-state effect; then each source's terms, the references', those of the
    temperature's bends and those of the state's rate of cooling by a factor of their own, as
    wide as ``widths`` names. The temperature's knots move together by up to a quarter of their
    span, and the noise is rescaled.
    """
    names = regressors(model.kind)
    weights = np.asarray(model.coefficients, dtype=np.float64)
    first, second = retimed(weights[0], weights[1], factor(generator, widths.timing))
    held, kept = 1 - weights[0] - weights[1], 1 - first - second
    # The inputs and the constant carry the steady state; the bends and the state's terms belong
    # to the dynamics the lags set, and are left to their own factor.
    driven = [n for n, c in enumerate(names) if not c.startswith(("lag1", "lag2"))]
    if held > HELD_LEAST and kept > HELD_LEAST:
        weights[driven] *= kept / held
    weights[:2] = first, second
    groups = {
        **{
            s: [n for n, c in enumerate(names) if c.split("@")[0].split(">")[0] == s]
            for s in SOURCES[model.kind]
        },
        "references": [n for n, c in enumerate(names) if c.split("@")[0] in REFERENCES],
        "temperature": [n for n, c in enumerate(names) if c.startswith(("lag1>", "lag2>"))],
        "state": [n for n, c in enumerate(names) if c.startswith("lag1*")],
    }
    for group, columns in groups.items():
        widest = widths.sources if group in SOURCES[model.kind] else widths.narrow
        weights[columns] *= factor(generator, widest)
    knots = np.asarray(model.basis.temperature)
    moved = knots + generator.uniform(-0.25, 0.25) * (knots[-1] - knots[0])
    basis = Basis(model.kind, model.basis.knots, tuple(float(k) for k in moved))
    left = model.left * factor(generator, widths.noise)
    return GreyBox(basis, tuple(float(w) for w in weights), left, model.level)


def with_hidden_activity(
    drivers: Drivers, widest: float, generator: np.random.Generator
) -> Drivers:
    """The drivers with the pitch's activity scaled by a hidden activity that persists."""
    scale = generator.uniform(0.0, widest)
    wander = persistent_noise(drivers.hours, 1.0, generator)
    activity = np.exp(scale * wander / max(float(np.std(wander)), 1e-9))
    sources = dict(drivers.sources)
    for name in ACTIVITY:
        sources[name] = drivers.sources[name] * activity
    return Drivers(sources, drivers.references, drivers.read)


def physics_system(
    drivers: Drivers,
    kinds: Sequence[str],
    turbine: TurbineModels,
    widths: Randomisation,
    generator: np.random.Generator,
) -> tuple[Floats, list[tuple[GreyBox, Drivers]]]:
    """One turbine's temperatures, each a free run of its own model randomised.

    The temperatures of a kind are randomised by one draw, as one turbine's pitch motors are of
    one design, and drawn again together where one drifts; the hours' innovations are drawn once
    for them all, correlated as the turbine's own models leave them, so that its temperatures move
    together as the real ones do. The pitch motors and the hub share one hidden activity, the
    blades' movement; where one of them drifts under every draw, the activity is drawn again for
    them all. Returned with the model and the drivers each temperature ran on.

    Raises:
        ValueError: If the turbine's models are not of the kinds, or no draw of a kind, or of the
            hidden activity, stays in bounds.
    """
    if tuple(m.kind for m in turbine.models) != tuple(kinds):
        raise ValueError(f"turbine {turbine.turbine}'s models are not of the kinds {kinds}")
    shocks = turbine.shocks(drivers.hours, generator)
    out: dict[int, tuple[Floats, tuple[GreyBox, Drivers]]] = {}
    for kind in dict.fromkeys(k for k in kinds if k not in HIDDEN_KINDS):
        out.update(drawn_kind(turbine, kind, drivers, shocks, widths, generator))
    for _ in range(TRIES):
        hidden = with_hidden_activity(drivers, widths.hidden, generator)
        try:
            runs: dict[int, tuple[Floats, tuple[GreyBox, Drivers]]] = {}
            for kind in dict.fromkeys(k for k in kinds if k in HIDDEN_KINDS):
                runs.update(drawn_kind(turbine, kind, hidden, shocks, widths, generator))
        except ValueError:
            continue
        out.update(runs)
        break
    else:
        raise ValueError(f"no draw of the hidden activity in {TRIES} keeps the pitch in bounds")
    order = range(len(kinds))
    return np.stack([out[c][0] for c in order]), [out[c][1] for c in order]


def drawn_system(
    drivers: Drivers,
    kinds: Sequence[str],
    models: Sequence[TurbineModels],
    widths: Randomisation,
    generator: np.random.Generator,
) -> tuple[Floats, list[tuple[GreyBox, Drivers]]]:
    """A physical system of a turbine drawn among ``models`` (``physics_system``).

    A turbine one of whose kinds drifts on these conditions under every draw gives way to another
    drawn: a system stays one turbine whole.

    Raises:
        ValueError: If no turbine drawn in ``TRIES`` stays in bounds.
    """
    for _ in range(TRIES):
        turbine = models[int(generator.integers(len(models)))]
        try:
            return physics_system(drivers, kinds, turbine, widths, generator)
        except ValueError:
            continue
    raise ValueError(f"no turbine drawn in {TRIES} stays in bounds on these conditions")


def kind_run(
    turbine: TurbineModels,
    kind: str,
    drivers: Drivers,
    shocks: Floats,
    widths: Randomisation,
    seed: int,
) -> dict[int, tuple[Floats, tuple[GreyBox, Drivers]]] | None:
    """The turbine's temperatures of a kind randomised by one draw, or None if one drifts."""
    runs = {}
    for channel, model in enumerate(turbine.models):
        if model.kind != kind:
            continue
        chosen = perturbed(model, widths, np.random.default_rng(seed))
        run = chosen.simulated(drivers, shocks[channel])
        if run is None:
            return None
        runs[channel] = (run, (chosen, drivers))
    return runs


def drawn_kind(
    turbine: TurbineModels,
    kind: str,
    drivers: Drivers,
    shocks: Floats,
    widths: Randomisation,
    generator: np.random.Generator,
) -> dict[int, tuple[Floats, tuple[GreyBox, Drivers]]]:
    """Free runs of the turbine's temperatures of a kind, randomised by one draw, all in bounds.

    Raises:
        ValueError: If no draw in ``TRIES`` keeps them all in bounds.
    """
    for _ in range(TRIES):
        runs = kind_run(turbine, kind, drivers, shocks, widths, int(generator.integers(2**63)))
        if runs is not None:
            return runs
    raise ValueError(f"no draw of turbine {turbine.turbine}'s {kind} in {TRIES} stays in bounds")


def kernel(name: str, hours: int, generator: np.random.Generator) -> Floats:
    """A covariance over ``hours`` hourly steps from the kernel bank, its scale drawn."""
    t = np.arange(hours, dtype=np.float64)
    apart = t[:, None] - t[None, :]
    if name == "linear":
        centred = t - generator.uniform(0, hours)
        return np.outer(centred, centred) / hours**2
    if name == "smooth":
        length = float(np.exp(generator.uniform(np.log(2.0), np.log(hours))))
        return np.exp(-0.5 * (apart / length) ** 2)
    if name == "periodic":
        period = float(generator.choice([6.0, 8.0, 12.0, 24.0, 168.0]))
        length = generator.uniform(0.5, 2.0)
        return np.exp(-2 * np.sin(np.pi * np.abs(apart) / period) ** 2 / length**2)
    if name == "rational":
        length = float(np.exp(generator.uniform(np.log(2.0), np.log(hours))))
        alpha = float(generator.choice([0.1, 1.0, 10.0]))
        return (1 + apart**2 / (2 * alpha * length**2)) ** -alpha
    raise ValueError(f"no kernel {name}")


KERNELS = ("linear", "smooth", "periodic", "rational")


def latent(hours: int, generator: np.random.Generator) -> Floats:
    """A Gaussian process drawn from a sum or product of up to three kernels of the bank."""
    names = generator.choice(KERNELS, size=int(generator.integers(1, 4)))
    covariance = kernel(str(names[0]), hours, generator)
    for name in names[1:]:
        other = kernel(str(name), hours, generator)
        covariance = covariance + other if generator.uniform() < 0.5 else covariance * other
    covariance += 1e-6 * np.eye(hours)
    root = np.linalg.cholesky(covariance)
    out = root @ generator.normal(size=hours)
    return np.asarray((out - out.mean()) / max(float(out.std()), 1e-9))


def smoothed(values: Floats, hours: float) -> Floats:
    keep = np.exp(-1.0 / hours)
    out = np.empty_like(values)
    out[0] = values[0]
    for hour in range(1, len(values)):
        out[hour] = keep * out[hour - 1] + (1 - keep) * values[hour]
    return out


def generic_targets(conditions: Floats, count: int, generator: np.random.Generator) -> Floats:
    """``count`` temperatures each mixing shaped, smoothed or delayed conditions and latents."""
    hours = conditions.shape[0]
    scored = (conditions - conditions.mean(axis=0)) / np.maximum(conditions.std(axis=0), 1e-9)
    latents = [latent(hours, generator) for _ in range(LATENTS)]
    out = []
    for _ in range(count):
        mixed = np.zeros(hours)
        for column in generator.choice(conditions.shape[1], int(generator.integers(1, 4)), False):
            shape = SHAPES[str(generator.choice(list(SHAPES)))]
            values = shape(scored[:, column])
            if generator.uniform() < 0.5:
                values = smoothed(
                    values, float(np.exp(generator.uniform(0, np.log(LONGEST_SMOOTHING))))
                )
            else:
                values = np.roll(values, int(generator.integers(0, LONGEST_DELAY + 1)))
            mixed += generator.normal() * values
        for series in latents:
            mixed += generator.normal(0.0, 0.5) * series
        spread = float(np.exp(generator.uniform(np.log(0.01), np.log(0.3))))
        out.append(
            mixed + persistent_noise(hours, spread * max(float(mixed.std()), 1e-6), generator)
        )
    return coupled(np.stack(out), generator)


def coupled(series: Floats, generator: np.random.Generator) -> Floats:
    """The series mixed by a drawn matrix, each keeping its own level and spread.

    Each series becomes itself and, by a drawn strength, a mix of the others: all of them
    (dense) or about two (sparse), each at the hour or, sequentially, up to ``LONGEST_DELAY``
    hours before.
    """
    count = series.shape[0]
    middle, spread = series.mean(axis=1, keepdims=True), series.std(axis=1, keepdims=True)
    scored = (series - middle) / np.maximum(spread, 1e-9)
    mixing = generator.normal(size=(count, count))
    if generator.uniform() < 0.5:
        mixing *= generator.uniform(size=(count, count)) < 2 / max(count - 1, 1)
    np.fill_diagonal(mixing, 0.0)
    strength = generator.uniform(0.0, 1.0)
    out = scored.copy()
    lags = generator.integers(0, LONGEST_DELAY + 1, size=(count, count))
    for one in range(count):
        for other in np.flatnonzero(mixing[one]):
            out[one] += strength * mixing[one, other] * np.roll(scored[other], lags[one, other])
    out = (out - out.mean(axis=1, keepdims=True)) / np.maximum(out.std(axis=1, keepdims=True), 1e-9)
    return np.asarray(middle + spread * out)


def filled_conditions(conditions: Floats) -> Floats:
    """Each condition's gaps held from the hour before; one read in no hour at nought."""
    return np.column_stack(
        [
            filled(column) if np.isfinite(column).any() else np.zeros(len(column))
            for column in conditions.T
        ]
    )


def synthetic_series(
    spans: Sequence[Series],
    *,
    response: str,
    count: int,
    seed: int,
    models: Sequence[TurbineModels] | None = None,
    widths: Randomisation | None = None,
    layout: Layout = SENVION,
) -> list[Series]:
    """``count`` synthetic systems on the spans' conditions in turn, each with its own draw.

    Each span must read every condition in some hour (``conditions_read``): a turbine whose
    blade angle went unread for a span has no pitch to respond to.

    Raises:
        ValueError: If the response is neither kind, the physics is asked for without models,
            no span is handed, or a span reads a condition in no hour.
    """
    if response not in RESPONSES:
        raise ValueError(f"no response {response!r}; one of {RESPONSES}")
    if not spans:
        raise ValueError("no span to take the conditions from")
    kinds = kinds_of(layout)
    targets_of: Callable[[Floats, np.random.Generator], Floats]
    if response == "physics":
        if models is None:
            raise ValueError("the physics draws its systems from the fitted models")
        scales, drawn, width = scales_of(spans, layout), models, widths or RANDOMISED

        def targets_of(conditions: Floats, generator: np.random.Generator) -> Floats:
            drivers = Drivers.of(conditions, scales, layout)
            return drawn_system(drivers, kinds, drawn, width, generator)[0]

    else:

        def targets_of(conditions: Floats, generator: np.random.Generator) -> Floats:
            return generic_targets(filled_conditions(conditions), len(kinds), generator)

    out: list[Series] = []
    for index in range(count):
        span = spans[index % len(spans)]
        targets = targets_of(conditions_of(span, layout), np.random.default_rng([seed, index]))
        targets[~np.isfinite(span["target"])] = np.nan
        covariates = span["past_covariates"]
        out.append(
            {
                "target": targets,
                "past_covariates": {name: np.copy(v) for name, v in covariates.items()},
                "future_covariates": dict.fromkeys(covariates),
            }
        )
    return out
