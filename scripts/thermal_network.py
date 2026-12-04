r"""A turbine's component temperatures as a grey-box thermal model driven by its conditions.

Each component's hourly temperature follows the two hours before it, as two thermal masses in a
cascade do under conditions held through each hour (a lumped network sampled hourly is exactly a
regression of order two), plus three kinds of terms, each a known piece of a turbine's physics:

- heat from sources, by the component's kind: the stator's and the transformer's grow with the
  load squared, the bearings' with the rotor's speed, a pitch motor's with how much the blades
  move — each source read through bends at its quartiles and ninth decile, so a loss may bend,
  and times the air flows, as the flow carries the heat away — and the two ambient temperatures
  it settles towards;
- a rate of cooling that depends on the operating state: how fast the component settles towards
  its surroundings follows its own sources and the air flow (the rotor's speed and the wind) in
  the hour and the hour before, each bent at its knots, as forced ventilation switches with the
  rotor and a parked turbine cools by itself (a model linear in its parameters that vary);
- cooling and heating that depend on the temperature itself, the two hours before bent at the
  temperature's deciles, as fans, coolers and anti-condensation heaters hold a component in a band.

The audit of the farms (``thermal_network_audit.py``) found that a cascade linear in its sources
explains the transformer and the cabinets as well as the farm's trees but trails them four to
six times on the stator and the pitch motors, that trees of depth two on the same inputs hold
nearly all of the trees' lead, and that the pairs they read are the last hour's temperature with
the operating state: the rate of cooling. A model is fitted by least squares
(``GreyBox.fitted``); it answers an hour from the two before (``answer``) or runs free from its
level with its own one-step noise (``simulated``), which is how the synthetic systems the
forecaster is fine-tuned on beside the fleet are drawn (``fleet_synthetic_systems.py``).

The conditions are published scored, not in watts or degrees; the load, the rotor's speed and the
wind are read as fractions of a farm's range (``Scales``), the ambient signals as published. A
reading too extreme for a source, as a blade feathered at a stop, is held at a bound. Only numpy
and the standard library are imported, so the forecaster's own environment draws the same
synthetic systems the tests check.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from scripts.fleet_hours import SENVION, Layout

Floats = NDArray[np.float64]
Mask = NDArray[np.bool_]

# The sources a component's heat comes from, by kind. ``load`` is the active power as a fraction
# of the farm's range, ``speed`` the rotor's, ``wind`` the wind's; ``above_rated`` how far the
# wind is past where the power saturates, which is where the pitch regulates; ``pitch_change``
# the blade angle's change from the hour before and ``blade`` its level, both as published;
# ``load_change`` and ``wind_change`` how far the load and the wind moved from the hour before,
# which is when the pitch regulates most.
SOURCES: dict[str, tuple[str, ...]] = {
    "stator": ("load2", "speed", "wind"),
    "transformer": ("load2",),
    "generator bearing": ("speed", "load2"),
    "main bearing": ("speed", "load"),
    "gear oil": ("load", "speed"),
    "pitch": ("above_rated", "pitch_change", "blade", "load_change", "wind_change"),
    "hub": ("above_rated", "pitch_change", "wind", "load_change", "wind_change"),
    "cabinet": ("load", "load2", "wind"),
}
REFERENCES = ("nacelle", "converter")
# The air flows that cool every kind of component, beside its own sources.
FLOWS = ("speed", "wind")
# Each Senvion temperature by the kind of component it measures.
KIND_OF: dict[str, str] = {
    "CPU temperature": "cabinet",
    "Front bearing temperature": "main bearing",
    "Gear oil inlet temperature": "gear oil",
    "Gear oil temperature": "gear oil",
    "Generator bearing front temperature": "generator bearing",
    "Generator bearing rear temperature": "generator bearing",
    "Hub temperature": "hub",
    "Nacelle temperature": "cabinet",
    "Rear bearing temperature": "main bearing",
    "Rotor bearing temp": "main bearing",
    "Stator temperature 1": "stator",
    "Temp. top box": "cabinet",
    "Temperature motor axis 1": "pitch",
    "Temperature motor axis 2": "pitch",
    "Temperature motor axis 3": "pitch",
    "Transformer cell temperature": "cabinet",
    "Transformer temperature": "transformer",
}
# A farm's range of a condition runs between these quantiles of its hours read.
LOW, HIGH = 0.005, 0.995
# The load past which the power is taken as saturated, for where the wind is rated.
SATURATED = 0.95
# A blade's published angle is held within this, so that a feathered stop does not swamp a fit.
BLADE_BOUND = 20.0
# Where a source or a flow bends, as quantiles of its hours fitted on; where the temperature
# bends, as quantiles of the temperature.
KNOTS = (0.25, 0.5, 0.75, 0.9)
TEMPERATURE_KNOTS = (0.1, 0.25, 0.5, 0.75, 0.9)
# The ridge's penalties a fit chooses among, per row on columns scaled to unit spread, by how
# well a fit on the earlier hours answers the last share of them.
PENALTIES = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
HELD_SHARE = 0.2
# A free run that leaves the publication's scored bound has drifted from any temperature.
BOUND = 100.0
# A model refined for running free answers this many hours from each observed start, starts
# this many hours apart; the refinement takes at most this many steps, held near the fit it
# starts from by this much.
HORIZON = 24
START_EVERY = 12
REFINE_STEPS = 12
HELD_NEAR = 1e-3


def kinds_of(layout: Layout) -> tuple[str, ...]:
    """The kind of each of the layout's temperatures, in order.

    Raises:
        ValueError: If a temperature has no kind: the model is drawn for Senvion's turbines.
    """
    bare = [t for t in layout.targets if t not in KIND_OF]
    if bare:
        raise ValueError(f"{layout.maker}'s temperatures {bare} have no kind of component")
    return tuple(KIND_OF[t] for t in layout.targets)


def filled(values: Floats) -> Floats:
    """The values with each gap taken from the hour before it, and leading gaps from the first read.

    Raises:
        ValueError: If nothing is read.
    """
    read = np.flatnonzero(np.isfinite(values))
    if not len(read):
        raise ValueError("a condition is read in no hour")
    index = np.maximum.accumulate(np.where(np.isfinite(values), np.arange(len(values)), 0))
    out = values[index]
    out[: read[0]] = values[read[0]]
    return out


@dataclass(frozen=True)
class Scales:
    """Where a farm's load, rotor speed and wind run, to read each as a fraction of its range.

    Attributes:
        power: The power's low and high quantiles, as published.
        speed: The rotor speed's.
        wind: The wind's.
        rated: The wind, as a fraction, at which the load saturates.
    """

    power: tuple[float, float]
    speed: tuple[float, float]
    wind: tuple[float, float]
    rated: float

    @classmethod
    def of(cls, power: Floats, speed: Floats, wind: Floats) -> Scales:
        """The scales of hours read, each condition's NaN left out.

        Raises:
            ValueError: If a condition has no range, or the load never saturates.
        """

        def bounds(values: Floats, name: str) -> tuple[float, float]:
            read = values[np.isfinite(values)]
            low, high = (float(q) for q in np.quantile(read, (LOW, HIGH))) if len(read) else (0, 0)
            if not high > low:
                raise ValueError(f"the {name} has no range to scale")
            return low, high

        scales = cls(
            bounds(power, "power"), bounds(speed, "rotor speed"), bounds(wind, "wind"), 0.0
        )
        both = np.isfinite(power) & np.isfinite(wind)
        saturated = scales.fraction(power[both], "power") > SATURATED
        if not saturated.any():
            raise ValueError("the load never saturates, so no wind is rated")
        rated = float(np.median(scales.fraction(wind[both][saturated], "wind")))
        return cls(scales.power, scales.speed, scales.wind, rated)

    def fraction(self, values: Floats, condition: str) -> Floats:
        low, high = {"power": self.power, "speed": self.speed, "wind": self.wind}[condition]
        return np.asarray((values - low) / (high - low), dtype=np.float64)


@dataclass(frozen=True)
class Drivers:
    """A span's operating conditions as the model reads them, every gap filled.

    Attributes:
        sources: Each source's value per hour, as ``SOURCES`` names them.
        references: Each ambient reference's value per hour.
        read: The hours whose every condition was read, not filled.
    """

    sources: Mapping[str, Floats]
    references: Mapping[str, Floats]
    read: Mask

    @classmethod
    def of(cls, conditions: Floats, scales: Scales, layout: Layout = SENVION) -> Drivers:
        """The drivers of ``conditions``, ``[hours, known]`` in the layout's order of ``known``.

        Raises:
            ValueError: If the layout's known conditions are not Senvion's six, or one is read
                in no hour.
        """
        if layout.known != SENVION.known:
            raise ValueError(f"the model reads Senvion's six conditions, not {layout.known}")
        read = np.isfinite(conditions).all(axis=1)
        wind_in, power, speed, blade_in, nacelle, converter = (
            filled(conditions[:, n]) for n in range(conditions.shape[1])
        )
        load = np.clip(scales.fraction(power, "power"), 0.0, 1.0)
        wind = np.clip(scales.fraction(wind_in, "wind"), 0.0, None)
        blade = np.clip(blade_in, -BLADE_BOUND, BLADE_BOUND)
        sources = {
            "load": load,
            "load2": load**2,
            "speed": np.clip(scales.fraction(speed, "speed"), 0.0, 1.0),
            "wind": wind,
            "above_rated": np.maximum(wind - scales.rated, 0.0),
            "pitch_change": np.abs(np.diff(blade, prepend=blade[0])),
            "blade": blade,
            "load_change": np.abs(np.diff(load, prepend=load[0])),
            "wind_change": np.abs(np.diff(wind, prepend=wind[0])),
        }
        return cls(sources, {"nacelle": nacelle, "converter": converter}, read)

    @property
    def hours(self) -> int:
        return len(self.read)


def modulators(kind: str) -> tuple[str, ...]:
    """What sets a kind's rate of cooling: its own sources and the air flows."""
    return tuple(dict.fromkeys((*SOURCES[kind], *FLOWS)))


@dataclass(frozen=True)
class Basis:
    """Where a component's terms bend: each source's and flow's knots and the temperature's.

    Invariant: every source and flow of the kind has ``len(KNOTS)`` knots and the temperature
    ``len(TEMPERATURE_KNOTS)``, rising.
    """

    kind: str
    knots: Mapping[str, tuple[float, ...]]
    temperature: tuple[float, ...]

    def __post_init__(self) -> None:
        if set(self.knots) != set(modulators(self.kind)) or any(
            len(k) != len(KNOTS) for k in self.knots.values()
        ):
            raise ValueError(f"a {self.kind}'s knots {dict(self.knots)} are not {len(KNOTS)} each")
        if len(self.temperature) != len(TEMPERATURE_KNOTS) or any(
            b < a for a, b in zip(self.temperature, self.temperature[1:], strict=False)
        ):
            raise ValueError(f"the temperature's knots {self.temperature} do not rise")

    @classmethod
    def of(cls, kind: str, drivers: Sequence[Drivers], temperatures: Sequence[Floats]) -> Basis:
        """The basis of the hours fitted on: each source's, flow's and the temperature's quantiles.

        Raises:
            ValueError: If no temperature is read.
        """
        read = np.concatenate([t[np.isfinite(t)] for t in temperatures])
        if not len(read):
            raise ValueError(f"no {kind} temperature is read to place its bends")
        knots = {
            m: tuple(
                float(q)
                for q in np.quantile(np.concatenate([d.sources[m] for d in drivers]), KNOTS)
            )
            for m in modulators(kind)
        }
        return cls(kind, knots, tuple(float(q) for q in np.quantile(read, TEMPERATURE_KNOTS)))


def products(kind: str) -> tuple[tuple[str, str], ...]:
    """Each of a kind's heat sources with each air flow: heat that the flow carries away.

    Neither a flow with a flow nor a source with another source: the audit found the first
    adding noise where the pitch is idle and the second adding nothing.
    """
    heat = [s for s in SOURCES[kind] if s not in FLOWS]
    return tuple((s, f) for s in heat for f in FLOWS)


def inputs(kind: str) -> tuple[str, ...]:
    """A kind's exogenous inputs: its sources, their bends, heat times flow, the references."""
    bends = [f"{s}>{n}" for s in SOURCES[kind] for n in range(len(KNOTS))]
    return (*SOURCES[kind], *bends, *(f"{a}*{b}" for a, b in products(kind)), *REFERENCES)


def states(kind: str) -> tuple[str, ...]:
    """What multiplies the last hour's temperature: each modulator and its bends, now and before."""
    out = []
    for m in modulators(kind):
        for suffix in ("", "@1"):
            out += [f"{m}{suffix}", *(f"{m}>{n}{suffix}" for n in range(len(KNOTS)))]
    return tuple(out)


def regressors(kind: str) -> tuple[str, ...]:
    """The columns of a kind's model, in order."""
    exogenous = inputs(kind)
    return (
        "lag1",
        "lag2",
        *exogenous,
        *(f"{name}@1" for name in exogenous),
        "constant",
        *(f"lag{lag}>{n}" for lag in (1, 2) for n in range(len(TEMPERATURE_KNOTS))),
        *(f"lag1*{name}" for name in states(kind)),
    )


def exogenous(basis: Basis, drivers: Drivers) -> Floats:
    """The kind's inputs per hour, ``[hours, inputs]``, in the order of ``inputs``."""
    columns = [drivers.sources[s] for s in SOURCES[basis.kind]]
    columns += [
        np.maximum(drivers.sources[s] - knot, 0.0)
        for s in SOURCES[basis.kind]
        for knot in basis.knots[s]
    ]
    columns += [drivers.sources[a] * drivers.sources[b] for a, b in products(basis.kind)]
    columns += [drivers.references[r] for r in REFERENCES]
    return np.stack(columns, axis=1)


def modulation(basis: Basis, drivers: Drivers) -> Floats:
    """The state that sets the rate of cooling per hour, ``[hours, states]``."""
    columns = []
    for m in modulators(basis.kind):
        now = drivers.sources[m]
        for values in (now, np.concatenate([now[:1], now[:-1]])):
            columns += [values, *(np.maximum(values - knot, 0.0) for knot in basis.knots[m])]
    return np.stack(columns, axis=1)


def temperature_bends(knots: Sequence[float], values: Floats) -> Floats:
    """How far the temperature lies past each knot, outward from the middle.

    Below the knots under the median, as heating holds a component up, and above the others, as
    cooling holds it down: each bend acts in its own tail, not beside the lag itself.
    """
    sides = np.where(np.asarray(TEMPERATURE_KNOTS) < 0.5, -1.0, 1.0)
    apart = sides * (np.asarray(values)[..., None] - np.asarray(knots))
    return np.asarray(np.maximum(apart, 0.0), dtype=np.float64)


def rows(basis: Basis, drivers: Drivers, temperature: Floats) -> tuple[Floats, Floats, Mask]:
    """The model's rows for each hour, its targets and which hours may be fitted or answered.

    An hour is usable where its two hours before read the temperature and it and the hour before
    read every condition; its own temperature is the target and may be missing where answered.
    """
    now = exogenous(basis, drivers)
    lag1, lag2 = np.roll(temperature, 1), np.roll(temperature, 2)
    matrix = np.column_stack(
        [
            lag1,
            lag2,
            now,
            np.roll(now, 1, axis=0),
            np.ones(len(temperature)),
            temperature_bends(basis.temperature, lag1),
            temperature_bends(basis.temperature, lag2),
            lag1[:, None] * modulation(basis, drivers),
        ]
    )
    usable = (
        np.isfinite(lag1)
        & np.isfinite(lag2)
        & drivers.read
        & np.roll(drivers.read, 1)
        & (np.arange(len(temperature)) >= 2)
    )
    return matrix, temperature, usable


def least_squares(matrix: Floats, target: Floats, penalty: float, free: int) -> Floats:
    """Coefficients by ridge regression on columns scaled to unit spread.

    Column ``free``, the constant, is left unpenalised; a column that never moves is penalised as
    it stands, so that it holds nought.

    Raises:
        ValueError: If fewer rows are given than coefficients.
    """
    if len(target) < matrix.shape[1]:
        raise ValueError(f"{len(target)} rows cannot fit {matrix.shape[1]} coefficients")
    scale = matrix.std(axis=0)
    scale[scale == 0] = 1.0
    scaled = matrix / scale
    shrunk = np.full(matrix.shape[1], penalty * len(target))
    shrunk[free] = 0.0
    solved = np.linalg.solve(scaled.T @ scaled + np.diag(shrunk), scaled.T @ target)
    return np.asarray(solved / scale)


@dataclass(frozen=True)
class GreyBox:
    """One component's fitted model.

    Invariant: one coefficient per column of the kind's model, and a non-negative spread.

    Attributes:
        basis: The kind and where its terms bend.
        coefficients: One per ``regressors(kind)``, in order.
        left: The spread of what the model leaves an hour ahead.
        level: The mean temperature it was fitted on, where a free run starts.
    """

    basis: Basis
    coefficients: tuple[float, ...]
    left: float
    level: float

    def __post_init__(self) -> None:
        if len(self.coefficients) != len(regressors(self.kind)):
            raise ValueError(
                f"a {self.kind} has {len(regressors(self.kind))} coefficients, "
                f"not {len(self.coefficients)}"
            )
        if not self.left >= 0:
            raise ValueError(f"a spread of {self.left} is not one")

    @property
    def kind(self) -> str:
        return self.basis.kind

    @classmethod
    def fitted(
        cls, basis: Basis, pairs: Sequence[tuple[Drivers, Floats]], penalty: float | None = None
    ) -> GreyBox:
        """The model fitted on every usable hour of each (drivers, temperature) pair.

        Without a ``penalty``, the ridge's is the one of ``PENALTIES`` whose fit on the earlier
        hours of each pair answers its last ``HELD_SHARE`` best; terms the hours barely
        determine are then held near nought instead of trading against each other.

        Raises:
            ValueError: If the pairs hold fewer usable hours than coefficients.
        """
        matrices, targets, later = [], [], []
        for drivers, temperature in pairs:
            matrix, target, usable = rows(basis, drivers, temperature)
            kept = np.flatnonzero(usable & np.isfinite(target))
            matrices.append(matrix[kept])
            targets.append(target[kept])
            later.append(np.arange(len(kept)) >= (1 - HELD_SHARE) * len(kept))
        matrix, target = np.concatenate(matrices), np.concatenate(targets)
        free = regressors(basis.kind).index("constant")
        if penalty is None:
            held = np.concatenate(later)
            penalty = min(
                PENALTIES,
                key=lambda p: float(
                    np.mean(
                        (
                            target[held]
                            - matrix[held] @ least_squares(matrix[~held], target[~held], p, free)
                        )
                        ** 2
                    )
                ),
            )
        coefficients = least_squares(matrix, target, penalty, free)
        left = float(np.std(target - matrix @ coefficients))
        return cls(basis, tuple(float(c) for c in coefficients), left, float(np.mean(target)))

    def refined(self, pairs: Sequence[tuple[Drivers, Floats]]) -> GreyBox:
        """The model refined to answer ``HORIZON`` hours running free from each observed start.

        A fit an hour ahead leans on the hours before and may answer a change of conditions too
        weakly once it runs on its own answers, which is how a synthetic system is drawn. The
        coefficients are moved by damped Gauss-Newton steps (Levenberg-Marquardt) on the error
        of free runs from every start ``START_EVERY`` hours apart, the runs' sensitivities to
        each coefficient carried forward hour by hour; a step is kept only where it lowers that
        error, and the coefficients are held near the fit's by ``HELD_NEAR`` on columns scaled
        to unit spread. What the refined model leaves an hour ahead is its new spread.
        """
        runs = [_FreeRuns.of(self.basis, drivers, temperature) for drivers, temperature in pairs]
        runs = [r for r in runs if r.starts.size]
        if not runs:
            return self
        start = np.asarray(self.coefficients, dtype=np.float64)
        scale = np.concatenate([r.scales for r in runs]).max(axis=0)
        # A column that never moves, the constant among them, is held as it stands.
        scale[scale == 0] = 1.0
        held = HELD_NEAR * sum(r.count for r in runs) * scale**2

        def loss(weights: Floats) -> float:
            return sum(r.squared(weights) for r in runs) + float(held @ (weights - start) ** 2)

        weights, current, damping = start, loss(start), 1e-3
        for _ in range(REFINE_STEPS):
            gram = np.diag(held)
            slope = held * (weights - start)
            for r in runs:
                errors, jacobian = r.errors(weights)
                gram = gram + jacobian.T @ jacobian
                slope = slope + jacobian.T @ errors
            step = np.linalg.solve(gram + damping * np.diag(np.diag(gram)), -slope)
            proposed = weights + step
            tried = loss(proposed)
            if tried < current:
                weights, current, damping = proposed, tried, damping / 3
            else:
                damping *= 3
        moved = GreyBox(self.basis, tuple(float(w) for w in weights), self.left, self.level)
        left = [moved.answer(drivers, temperature) - temperature for drivers, temperature in pairs]
        spread = float(np.nanstd(np.concatenate(left)))
        return GreyBox(self.basis, moved.coefficients, spread, self.level)

    def answer(self, drivers: Drivers, temperature: Floats) -> Floats:
        """Each hour's temperature an hour ahead from the two before, NaN where unusable."""
        matrix, _, usable = rows(self.basis, drivers, temperature)
        out = np.full(len(temperature), np.nan)
        out[usable] = matrix[usable] @ np.asarray(self.coefficients)
        return out

    def simulated(self, drivers: Drivers, shocks: Floats) -> Floats | None:
        """A free run from the model's level under the drivers, each hour moved by its shock.

        ``shocks`` are the hours' innovations in units of what the model leaves an hour ahead, so
        that the temperatures of one system may share them.

        Returns None where the run leaves ``BOUND``: the model drifts under these conditions.

        Raises:
            ValueError: If there is not one shock an hour.
        """
        if len(shocks) != drivers.hours:
            raise ValueError(f"{len(shocks)} shocks for {drivers.hours} hours")
        weights = np.asarray(self.coefficients)
        width = len(inputs(self.kind))
        bent = len(TEMPERATURE_KNOTS)
        now = exogenous(self.basis, drivers)
        # The first hour reads its own inputs as the hour before's: none is known before it.
        previous = np.concatenate([now[:1], now[:-1]])
        at = 2 + 2 * width
        driven = now @ weights[2 : 2 + width] + previous @ weights[2 + width : at] + weights[at]
        first_bends = weights[at + 1 : at + 1 + bent]
        second_bends = weights[at + 1 + bent : at + 1 + 2 * bent]
        rate = self.rates(drivers)
        knots = self.basis.temperature
        moved = self.left * np.asarray(shocks, dtype=np.float64)
        second = weights[1]
        out = np.empty(drivers.hours)
        last = before = self.level
        for hour in range(drivers.hours):
            value = (
                rate[hour] * last
                + second * before
                + float(first_bends @ temperature_bends(knots, np.asarray(last)))
                + float(second_bends @ temperature_bends(knots, np.asarray(before)))
                + driven[hour]
                + moved[hour]
            )
            if not abs(value) < BOUND:
                return None
            out[hour] = value
            before, last = last, value
        return out

    def rates(self, drivers: Drivers) -> Floats:
        """The coefficient of the last hour's temperature in each hour, as the state sets it."""
        states_at = len(regressors(self.kind)) - len(states(self.kind))
        weights = np.asarray(self.coefficients)
        return np.asarray(weights[0] + modulation(self.basis, drivers) @ weights[states_at:])

    def time_constants(self) -> tuple[float, float] | None:
        """The hours of the two lags' roots, fast first, or None where they are not real in (0, 1).

        A description of the model's linear part; the state terms change how fast it settles.
        """
        first, second = self.coefficients[0], self.coefficients[1]
        discriminant = first**2 + 4 * second
        if discriminant < 0:
            return None
        roots = sorted(((first - np.sqrt(discriminant)) / 2, (first + np.sqrt(discriminant)) / 2))
        if not (roots[0] > 0 and roots[1] < 1):
            return None
        return float(-1 / np.log(roots[0])), float(-1 / np.log(roots[1]))

    def to_json(self) -> dict[str, Any]:
        # Any: the record's fields are of several types.
        return {
            "kind": self.kind,
            "knots": {s: list(k) for s, k in self.basis.knots.items()},
            "temperature": list(self.basis.temperature),
            "coefficients": list(self.coefficients),
            "left": self.left,
            "level": self.level,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> GreyBox:
        # Any: as ``to_json`` wrote it.
        basis = Basis(
            data["kind"],
            {s: tuple(k) for s, k in data["knots"].items()},
            tuple(data["temperature"]),
        )
        return cls(basis, tuple(data["coefficients"]), float(data["left"]), float(data["level"]))


@dataclass(frozen=True)
class _FreeRuns:
    """The free runs of one pair a model is refined on: from each start, ``HORIZON`` hours.

    Attributes:
        basis: Where the model's terms bend.
        starts: The hours each run starts at; the two before are read, as is every condition
            from the hour before to the run's end.
        temperature: The pair's temperatures.
        inputs: The exogenous inputs per hour, in the hour and the hour before.
        states: The state that sets the rate of cooling per hour.
        scales: Each column's spread over the hours a fit an hour ahead reads, ``[1, columns]``.
        count: How many run hours read a temperature.
    """

    basis: Basis
    starts: NDArray[np.int64]
    temperature: Floats
    inputs: Floats
    states: Floats
    scales: Floats
    count: int

    @classmethod
    def of(cls, basis: Basis, drivers: Drivers, temperature: Floats) -> _FreeRuns:
        matrix, target, usable = rows(basis, drivers, temperature)
        now = exogenous(basis, drivers)
        inputs = np.column_stack([now, np.roll(now, 1, axis=0), np.ones(len(temperature))])
        read = drivers.read & np.roll(drivers.read, 1)
        whole = np.convolve(read.astype(float), np.ones(HORIZON), mode="full")[HORIZON - 1 :]
        candidates = np.arange(2, max(len(temperature) - HORIZON, 2), START_EVERY)
        starts = (
            candidates[usable[candidates] & (whole[candidates] == HORIZON)]
            if len(temperature) > HORIZON + 2
            else np.zeros(0, dtype=np.int64)
        )
        hours = starts[:, None] + np.arange(HORIZON)[None, :]
        count = int(np.isfinite(temperature[hours]).sum()) if starts.size else 0
        fitted = usable & np.isfinite(target)
        scales = (
            matrix[fitted].std(axis=0)[None, :] if fitted.any() else np.ones((1, matrix.shape[1]))
        )
        return cls(
            basis,
            starts.astype(np.int64),
            temperature,
            inputs,
            modulation(basis, drivers),
            scales,
            count,
        )

    def errors(self, weights: Floats) -> tuple[Floats, Floats]:
        """Each run hour's error and its sensitivity to each coefficient, where it is read."""
        names = regressors(self.basis.kind)
        width = self.inputs.shape[1] - 1
        bent = len(TEMPERATURE_KNOTS)
        # After the two lags, the inputs in the hour and before it, and the constant.
        at = 2 + width + 1
        sides = np.where(np.asarray(TEMPERATURE_KNOTS) < 0.5, -1.0, 1.0)
        knots = np.asarray(self.basis.temperature)
        last = self.temperature[self.starts - 1].copy()
        before = self.temperature[self.starts - 2].copy()
        size = len(names)
        sense_last = np.zeros((len(self.starts), size))
        sense_before = np.zeros((len(self.starts), size))
        errors, rows_out = [], []
        for hour in range(HORIZON):
            at_hour = self.starts + hour
            bends_last = np.maximum(sides * (last[:, None] - knots), 0.0)
            bends_before = np.maximum(sides * (before[:, None] - knots), 0.0)
            states = self.states[at_hour]
            row = np.column_stack(
                [
                    last,
                    before,
                    self.inputs[at_hour, :width],
                    self.inputs[at_hour, width:],
                    bends_last,
                    bends_before,
                    last[:, None] * states,
                ]
            )
            value = row @ weights
            active_last = (sides * (last[:, None] - knots) > 0) * sides
            active_before = (sides * (before[:, None] - knots) > 0) * sides
            by_last = (
                weights[0]
                + active_last @ weights[at : at + bent]
                + states @ weights[at + 2 * bent :]
            )
            by_before = weights[1] + active_before @ weights[at + bent : at + 2 * bent]
            sense = row + by_last[:, None] * sense_last + by_before[:, None] * sense_before
            observed = self.temperature[at_hour]
            read = np.isfinite(observed)
            errors.append(np.where(read, value - observed, 0.0))
            rows_out.append(np.where(read[:, None], sense, 0.0))
            before, last = last, value
            sense_before, sense_last = sense_last, sense
        return np.concatenate(errors), np.concatenate(rows_out)

    def squared(self, weights: Floats) -> float:
        errors, _ = self.errors(weights)
        return float(errors @ errors)
