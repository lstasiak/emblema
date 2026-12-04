r"""How much of a farm's temperatures a grey-box thermal model explains, beside the farm's trees.

The synthetic systems the forecaster is fine-tuned on are drawn from a grey-box thermal model
(``thermal_network.py``); they can only teach what that model renders. Before any is drawn, the
model is fitted on every turbine's hours before a cut and asked for the cells of turbines read
as new after it (``fleet_cold_start_cells.py``), the forecast hour's conditions known, as the
farm's trees answer them (``fleet_tree_answers.py``):

- ``physics_fleet``: one model per temperature over the farm's other turbines, those of the new
  turbine's fold left out, as the trees are fitted;
- ``physics_own``: the turbine's own model over its hours before the cut, beside: the most the
  model says of that turbine, read with its own history, which no new turbine has.

Each answer forecasts the hour from the two before and the conditions of both, so a cell is
answered where those two hours lie after the start. The comparisons are read as every cell
reading is (``fleet_adaptation_reading.py``), within each group of temperatures. Each turbine's
own model is also written whole (``models-<farm>.json``), refined for running free
(``GreyBox.refined``), as the synthetic systems' starting points, each fit drawing only from the
turbines it reads; and described, as fitted an hour ahead (``fits-<farm>.csv``):
the hours it read, the spread of the temperature and of what the model leaves, its lags' time
constants where they are real, and how far the state moves the weight of the last hour (the
rate's fifth and ninety-fifth percentiles over its hours). Beside its models, each turbine's
correlation of what they leave an hour ahead over the same hours: the disturbances its
temperatures share (a pitch motor's with its siblings', every one's with the nacelle's air), which
a synthetic system draws its temperatures' noise with, so that they move together as the real
ones do.

    uv run scripts/thermal_network_audit.py --farm kelmarsh --hourly DIR --cells DIR \\
        --folds 4 --fit-until 2019-01-01 --out DIR

Reads ``answers-<farm>-N<days>.csv`` from ``--cells`` and writes ``physics-<farm>-N<days>.csv``
beside them, and ``fits-<farm>.csv`` and ``models-<farm>.json`` to ``--out``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_ladder import read_cells, write  # noqa: E402
from scripts.fleet_adaptation import folds  # noqa: E402
from scripts.fleet_cold_start_cells import VERDICT_DAYS  # noqa: E402
from scripts.fleet_hours import (  # noqa: E402
    Turbine,
    farm_layout,
    hour_of,
    loaded_farm,
    parsed_axis,
)
from scripts.thermal_network import (  # noqa: E402
    Basis,
    Drivers,
    GreyBox,
    Scales,
    kinds_of,
    rows,
)

Floats = NDArray[np.float64]
Key = tuple[int, str, int]
ANSWERS = ("physics_fleet", "physics_own")
# A fit reads at least this many hours, a month's worth, or stands for nothing; so does a
# correlation of two temperatures' innovations.
LEAST_ROWS = 720
# The least eigenvalue a correlation of innovations keeps, so that a system can draw from it.
LEAST_EIGENVALUE = 1e-3
FIT_COLUMNS = (
    "turbine",
    "channel",
    "target",
    "kind",
    "rows",
    "spread",
    "left",
    "fast",
    "slow",
    "rate_low",
    "rate_high",
)


@dataclass(frozen=True)
class Read:
    """A turbine's drivers and its temperatures, on the farm's axis."""

    turbine: Turbine
    drivers: Drivers

    @property
    def name(self) -> str:
        return self.turbine.name

    def temperature(self, channel: int, cut: int | None = None) -> Floats:
        """One temperature, unknown from ``cut`` on where given."""
        values = self.turbine.values[:, channel].copy()
        if cut is not None:
            values[cut:] = np.nan
        return values


def scales_of(turbines: Sequence[Turbine], cut: int) -> Scales:
    """The farm's scales from every turbine's hours before ``cut``."""
    layout = farm_layout(turbines)
    stacked = np.concatenate([t.values[:cut] for t in turbines])
    channel = {name: layout.channels.index(name) for name in ("Power", "Rotor speed", "Wind speed")}
    return Scales.of(
        stacked[:, channel["Power"]],
        stacked[:, channel["Rotor speed"]],
        stacked[:, channel["Wind speed"]],
    )


def reads_of(turbines: Sequence[Turbine], scales: Scales) -> list[Read]:
    layout = farm_layout(turbines)
    return [
        Read(t, Drivers.of(t.values[:, list(layout.conditions)], scales, layout)) for t in turbines
    ]


def usable_rows(model: GreyBox, pairs: Sequence[tuple[Drivers, Floats]]) -> int:
    total = 0
    for drivers, temperature in pairs:
        _, target, usable = rows(model.basis, drivers, temperature)
        total += int((usable & np.isfinite(target)).sum())
    return total


def fitted_on(kind: str, pairs: Sequence[tuple[Drivers, Floats]]) -> GreyBox | None:
    """The kind's model on the pairs' hours, or None where they hold fewer than ``LEAST_ROWS``."""
    basis = Basis.of(kind, [d for d, _ in pairs], [t for _, t in pairs])
    model = GreyBox.fitted(basis, pairs)
    return model if usable_rows(model, pairs) >= LEAST_ROWS else None


def described(
    read: Read, channel: int, target: str, model: GreyBox, rows_read: int, spread: float
) -> dict[str, object]:
    constants = model.time_constants()
    rates = model.rates(read.drivers)[read.drivers.read]
    return {
        "turbine": read.name,
        "channel": channel,
        "target": target,
        "kind": model.kind,
        "rows": rows_read,
        "spread": spread,
        "left": model.left,
        "fast": constants[0] if constants else "",
        "slow": constants[1] if constants else "",
        "rate_low": float(np.quantile(rates, 0.05)),
        "rate_high": float(np.quantile(rates, 0.95)),
    }


Fits = dict[tuple[str, int], GreyBox]


def fit_all(
    reads: Sequence[Read], kinds: Sequence[str], cut: int, of: int
) -> tuple[list[dict[str, object]], Fits, Fits]:
    """Each turbine's own model per temperature and its fleet model, by (turbine, channel).

    The fleet model of a turbine reads the turbines of every fold but its own.
    """
    dealt = folds([r.name for r in reads], of)
    fold_of = {name: n for n, fold in enumerate(dealt) for name in fold}
    targets = farm_layout([r.turbine for r in reads]).targets
    own: Fits = {}
    fleet: Fits = {}
    table: list[dict[str, object]] = []
    for channel, kind in enumerate(kinds):
        pairs = {r.name: (r.drivers, r.temperature(channel, cut)) for r in reads}
        for read in reads:
            model = fitted_on(kind, [pairs[read.name]])
            if model is None:
                continue
            own[read.name, channel] = model
            spread = float(np.nanstd(pairs[read.name][1]))
            rows_read = usable_rows(model, [pairs[read.name]])
            table.append(described(read, channel, targets[channel], model, rows_read, spread))
        for read in reads:
            others = [pairs[r.name] for r in reads if fold_of[r.name] != fold_of[read.name]]
            model = fitted_on(kind, others)
            if model is not None:
                fleet[read.name, channel] = model
    return table, own, fleet


def answer_cells(
    cells: Sequence[Key], reads: Mapping[str, Read], fits: Mapping[str, Fits]
) -> dict[str, dict[Key, float]]:
    """Each answer for each cell whose two hours before lie after its turbine's start."""
    out: dict[str, dict[Key, float]] = {name: {} for name in fits}
    by_series: dict[tuple[str, int], list[Key]] = {}
    for key in cells:
        by_series.setdefault((key[1], key[2]), []).append(key)
    for (axis, channel), keys in by_series.items():
        name, start = parsed_axis(axis)
        read = reads[name]
        temperature = read.turbine.before(hour_of(start)).values[:, channel]
        for answer, fit in fits.items():
            if (name, channel) not in fit:
                continue
            forecast = fit[name, channel].answer(read.drivers, temperature)
            for key in keys:
                if np.isfinite(forecast[key[0]]):
                    out[answer][key] = float(forecast[key[0]])
    return out


def write_fits(path: Path, table: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIT_COLUMNS)
        writer.writeheader()
        for row in table:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def refined_all(reads: Sequence[Read], own: Fits, cut: int) -> Fits:
    """Each turbine's own models refined for running free on its hours before ``cut``."""
    by_name = {r.name: r for r in reads}
    return {
        (name, channel): model.refined(
            [(by_name[name].drivers, by_name[name].temperature(channel, cut))]
        )
        for (name, channel), model in own.items()
    }


def correlation(left: Floats) -> Floats:
    """The correlation of columns read in part, each pair over the rows both read.

    A pair read together in fewer than ``LEAST_ROWS`` rows, or a column that never moves, is
    taken as uncorrelated; the matrix is then brought to the nearest with every eigenvalue at
    least ``LEAST_EIGENVALUE`` and a unit diagonal, so that it can be drawn from.
    """
    count = left.shape[1]
    out = np.eye(count)
    for one in range(count):
        for other in range(one + 1, count):
            both = np.isfinite(left[:, one]) & np.isfinite(left[:, other])
            if both.sum() < LEAST_ROWS:
                continue
            first, second = left[both, one], left[both, other]
            if first.std() > 0 and second.std() > 0:
                out[one, other] = out[other, one] = float(np.corrcoef(first, second)[0, 1])
    values, vectors = np.linalg.eigh(out)
    kept = (vectors * np.maximum(values, LEAST_EIGENVALUE)) @ vectors.T
    scale = np.sqrt(np.diag(kept))
    return np.asarray(kept / np.outer(scale, scale))


def noise_of(reads: Sequence[Read], own: Fits, cut: int, channels: int) -> dict[str, Floats]:
    """Each turbine's correlation of what its own models leave an hour ahead before ``cut``."""
    by_name = {r.name: r for r in reads}
    out = {}
    for name in sorted({name for name, _ in own}):
        read = by_name[name]
        left = np.full((read.drivers.hours, channels), np.nan)
        for channel in range(channels):
            if (name, channel) in own:
                truth = read.temperature(channel, cut)
                left[:, channel] = own[name, channel].answer(read.drivers, truth) - truth
        out[name] = correlation(left)
    return out


def write_models(
    path: Path, own: Fits, targets: Sequence[str], noise: Mapping[str, Floats]
) -> None:
    """Each turbine's own models, with what they measure, and their noise's correlation.

    Written as ``fleet_synthetic_systems.read_models`` takes them.
    """
    records = [
        {"turbine": name, "channel": channel, "target": targets[channel], **model.to_json()}
        for (name, channel), model in sorted(own.items())
    ]
    shared = {name: [[round(float(v), 6) for v in row] for row in m] for name, m in noise.items()}
    path.write_text(json.dumps({"models": records, "noise": shared}, indent=1) + "\n")


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the data
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", required=True)
    parser.add_argument("--hourly", type=Path, required=True, help="telemetry_hourly_means's")
    parser.add_argument("--cells", type=Path, required=True, help="fleet_cold_start_cells's")
    parser.add_argument("--folds", type=int, required=True, help="as the trees leave folds out")
    parser.add_argument("--fit-until", type=date.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    turbines = loaded_farm(arguments.hourly)
    layout = farm_layout(turbines)
    kinds = kinds_of(layout)
    cut = hour_of(arguments.fit_until)
    reads = reads_of(turbines, scales_of(turbines, cut))
    table, own, fleet = fit_all(reads, kinds, cut, arguments.folds)
    arguments.out.mkdir(parents=True, exist_ok=True)
    write_fits(arguments.out / f"fits-{arguments.farm}.csv", table)
    refined = refined_all(reads, own, cut)
    noise = noise_of(reads, refined, cut, len(kinds))
    write_models(arguments.out / f"models-{arguments.farm}.json", refined, layout.targets, noise)
    by_name = {r.name: r for r in reads}
    for days in VERDICT_DAYS:
        source = arguments.cells / f"answers-{arguments.farm}-N{days}.csv"
        if not source.exists():
            continue
        cells = read_cells(source)
        out = answer_cells(cells, by_name, {"physics_fleet": fleet, "physics_own": own})
        write(arguments.cells / f"physics-{arguments.farm}-N{days}.csv", cells, out, ANSWERS)
        print(f"{source.name}: {len(cells)} cells, {len(out['physics_fleet'])} answered")


if __name__ == "__main__":  # pragma: no cover
    main()
