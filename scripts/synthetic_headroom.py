r"""How far the published forecaster is from the physics of synthetic systems it has never read.

Synthetic systems teach the forecaster only what it does not already know. Before any is used to
fine-tune it, held-out systems are drawn (``fleet_synthetic_systems.py``, a seed no fit uses) on
the spans of the turbines a fit reads, and the forecaster answers windows of them as it answers a
turbine's cells: the 47 hours before (or ``--context``), every temperature as its target, the
six conditions as covariates and, known, in the forecast hour
(``fleet_chronos2_answers.nbm_input``). Beside it:

- ``oracle``: the model each temperature ran on, an hour ahead — its error is the system's own
  noise, the least any answer can leave;
- ``pooled``: the grey-box model of the temperature's kind fitted on the other half of the
  systems, as the farm's trees are fitted on the other turbines;
- each answer again with the last hour's conditions handed for the forecast hour's (``held``), so
  that how far an answer follows the hour's change is read against how far the oracle's does.

``answer`` runs in the forecaster's environment and writes one row per window and temperature;
``read`` needs no model and reads them, per kind of component and over all: the geometric mean
over windows of the forecaster's window loss over the oracle's and over the pooled model's (each
temperature's error scaled by its spread over its span, the window's loss their mean square),
and the response — the slope, through nought, of the forecaster's change between the plain and
held answers on the oracle's. ``--fits`` answers with adapters instead of the published model,
so that the same read tells what a fit learnt.

    uv run --isolated --no-project --python 3.12 --with chronos-forecasting==2.3.2 \\
        --with peft==0.18.1 python -I scripts/synthetic_headroom.py answer --farm F \\
        --hourly DIR --folds K --models JSON --out CSV [--fits DIR --checkpoint NAME]
    uv run scripts/synthetic_headroom.py read --answers CSV... --out DIR
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run in the forecaster's own environment: only the sibling scripts are reached from the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_ladder import CONTEXT, Input  # noqa: E402
from scripts.fleet_adaptation import LEAST_READ, scope_of, training_series  # noqa: E402
from scripts.fleet_hours import SENVION, loaded_farm  # noqa: E402
from scripts.fleet_synthetic_systems import (  # noqa: E402
    RANDOMISED,
    Series,
    TurbineModels,
    conditions_of,
    conditions_read,
    drawn_system,
    of_turbines,
    read_models,
    scales_of,
)
from scripts.thermal_network import Basis, Drivers, GreyBox, kinds_of  # noqa: E402

Floats = NDArray[np.float64]
# Held-out systems are drawn with seeds no fit uses: a fit draws its systems with its own seed.
SEED = 1000
# The sources that measure a change from the hour before: held at the hour before, nought.
CHANGES = ("pitch_change", "load_change", "wind_change")
COLUMNS = (
    "system",
    "hour",
    "channel",
    "kind",
    "truth",
    "scale",
    "forecaster",
    "forecaster_held",
    "oracle",
    "oracle_held",
    "pooled",
)


@dataclass(frozen=True)
class System:
    """A held-out synthetic system: its span, its temperatures, and what each ran on."""

    span: Series
    targets: Floats
    used: list[tuple[GreyBox, Drivers]]


def held_at(drivers: Drivers, hour: int) -> Drivers:
    """The drivers with the hour's conditions those of the hour before: no change in the hour."""
    sources = {name: values.copy() for name, values in drivers.sources.items()}
    references = {name: values.copy() for name, values in drivers.references.items()}
    for name, values in sources.items():
        values[hour] = 0.0 if name in CHANGES else values[hour - 1]
    for values in references.values():
        values[hour] = values[hour - 1]
    return Drivers(sources, references, drivers.read)


def systems_of(
    spans: Sequence[Series], models: Sequence[TurbineModels], count: int, seed: int
) -> list[System]:
    scales = scales_of(spans)
    kinds = kinds_of(SENVION)
    out = []
    for index in range(count):
        span = spans[index % len(spans)]
        drivers = Drivers.of(conditions_of(span), scales)
        targets, used = drawn_system(
            drivers, kinds, models, RANDOMISED, np.random.default_rng([seed, index])
        )
        targets[~np.isfinite(span["target"])] = np.nan
        out.append(System(span, targets, used))
    return out


def windows_of(
    system: System, count: int, generator: np.random.Generator, context: int = CONTEXT
) -> list[int]:
    """Up to ``count`` hours whose ``context`` before hold a reading of every temperature read."""
    hours = []
    for hour in range(context + 1, system.targets.shape[1]):
        read = np.isfinite(system.targets[:, hour])
        before = np.isfinite(system.targets[:, hour - context : hour]).any(axis=1)
        if read.sum() >= len(read) // 2 and (before | ~read).all():
            hours.append(hour)
    if not hours:
        return []
    chosen = generator.choice(len(hours), min(count, len(hours)), replace=False)
    return sorted(hours[n] for n in chosen)


def forecaster_input(system: System, hour: int, held: bool, context: int = CONTEXT) -> Input:
    covariates = system.span["past_covariates"]
    known = hour - 1 if held else hour
    return {
        "target": system.targets[:, hour - context : hour],
        "past_covariates": {k: v[hour - context : hour] for k, v in covariates.items()},
        "future_covariates": {k: v[known : known + 1] for k, v in covariates.items()},
    }


def pooled_models(systems: Sequence[System], kinds: Sequence[str]) -> dict[str, GreyBox]:
    """Each kind's grey-box model fitted on every temperature of that kind of the systems.

    A kind the systems read too little of for a fit has none.
    """
    out = {}
    for kind in sorted(set(kinds)):
        pairs = [
            (system.used[channel][1], system.targets[channel])
            for system in systems
            for channel, of in enumerate(kinds)
            if of == kind
        ]
        try:
            basis = Basis.of(kind, [d for d, _ in pairs], [t for _, t in pairs])
            out[kind] = GreyBox.fitted(basis, pairs)
        except ValueError:
            continue
    return out


def answer(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    import chronos  # type: ignore[import-not-found,unused-ignore]  # ty: ignore[unresolved-import]
    import torch  # type: ignore[import-not-found,unused-ignore]

    from scripts.chronos2_answers import median_index
    from scripts.fleet_chronos2_adapted import predicting

    turbines = loaded_farm(arguments.hourly)
    _, left_out = scope_of(arguments.farm, [t.name for t in turbines], fold=0, of=arguments.folds)
    trained = training_series({arguments.farm: turbines}, left_out=left_out, until=arguments.until)
    lending = [s for s in trained.real if conditions_read(s, LEAST_READ)]
    names = [t.partition("/")[2] for t in trained.turbines]
    models = of_turbines(read_models(arguments.models), names)
    systems = systems_of(lending, models, arguments.systems, arguments.seed)
    kinds = kinds_of(SENVION)
    half = len(systems) // 2
    pooled = [pooled_models(systems[half:], kinds), pooled_models(systems[:half], kinds)]
    source = str(arguments.fits / arguments.checkpoint) if arguments.fits else arguments.model
    pipeline = chronos.Chronos2Pipeline.from_pretrained(
        source, device_map=arguments.device, dtype=torch.float32
    )
    predict = predicting(pipeline, int(pipeline.model_context_length))
    median = median_index(pipeline.quantiles)
    generator = np.random.default_rng(arguments.seed)
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    for index, system in enumerate(systems):
        hours = windows_of(system, arguments.windows, generator, arguments.context)
        if not hours:
            continue
        plain = predict([forecaster_input(system, h, False, arguments.context) for h in hours])
        held = predict([forecaster_input(system, h, True, arguments.context) for h in hours])
        reference = pooled[0] if index < half else pooled[1]
        for n, hour in enumerate(hours):
            for channel, kind in enumerate(kinds):
                truth = system.targets[channel, hour]
                if not np.isfinite(truth):
                    continue
                model, drivers = system.used[channel]
                temperature = system.targets[channel]
                rows.append(
                    {
                        "system": index,
                        "hour": hour,
                        "channel": channel,
                        "kind": kind,
                        "truth": truth,
                        "scale": float(np.nanstd(temperature)),
                        "forecaster": float(plain[n][channel, median, 0]),
                        "forecaster_held": float(held[n][channel, median, 0]),
                        "oracle": model.answer(drivers, temperature)[hour],
                        "oracle_held": model.answer(held_at(drivers, hour), temperature)[hour],
                        "pooled": (
                            reference[kind].answer(drivers, temperature)[hour]
                            if kind in reference
                            else np.nan
                        ),
                    }
                )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    with arguments.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(
            {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
    print(f"{len(systems)} systems, {len(rows)} rows in {time.monotonic() - started:.0f} s")


@dataclass(frozen=True)
class Reading:
    """A set of answers read: its rows as columns, by name."""

    columns: Mapping[str, Floats]
    kinds: NDArray[np.str_]
    windows: NDArray[np.int64]

    @classmethod
    def of(cls, paths: Sequence[Path]) -> Reading:
        rows: list[dict[str, str]] = []
        for number, path in enumerate(paths):
            with path.open(newline="") as handle:
                rows += [{**r, "system": f"{number}/{r['system']}"} for r in csv.DictReader(handle)]
        numeric = [c for c in COLUMNS if c not in ("system", "kind")]
        columns = {c: np.array([float(r[c]) for r in rows]) for c in numeric}
        keys = [(r["system"], r["hour"]) for r in rows]
        index = {key: n for n, key in enumerate(dict.fromkeys(keys))}
        return cls(columns, np.array([r["kind"] for r in rows]), np.array([index[k] for k in keys]))

    def subset(self, kind: str | None) -> Reading:
        return self if kind is None else self.where(self.kinds == kind)

    def where(self, chosen: NDArray[np.bool_]) -> Reading:
        return replace(
            self,
            columns={k: v[chosen] for k, v in self.columns.items()},
            kinds=self.kinds[chosen],
            windows=self.windows[chosen],
        )

    def window_loss(self, answer: str) -> Floats:
        """Each window's mean over its temperatures of the scaled squared error."""
        scaled = ((self.columns[answer] - self.columns["truth"]) / self.columns["scale"]) ** 2
        total = np.bincount(self.windows, weights=scaled)
        count = np.bincount(self.windows, minlength=len(total))
        kept = count > 0
        return np.asarray(total[kept] / count[kept])

    def ratio(self, answer: str, against: str) -> float:
        """The geometric mean over windows of one answer's window loss over another's.

        Only rows both answer are read, so a window's two losses are over the same temperatures.
        """
        both = np.isfinite(self.columns[answer]) & np.isfinite(self.columns[against])
        part = self.where(both)
        mine, theirs = part.window_loss(answer), part.window_loss(against)
        both = (mine > 0) & (theirs > 0)
        return float(np.exp(np.mean(np.log(mine[both] / theirs[both]))))

    def response(self) -> float:
        """The slope through nought of the forecaster's hour's change on the oracle's.

        Read where both answered the hour plain and held.
        """
        theirs = (self.columns["oracle"] - self.columns["oracle_held"]) / self.columns["scale"]
        mine = (self.columns["forecaster"] - self.columns["forecaster_held"]) / self.columns[
            "scale"
        ]
        both = np.isfinite(theirs) & np.isfinite(mine)
        return float(np.sum(mine[both] * theirs[both]) / np.sum(theirs[both] ** 2))


def read(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads the answers
    reading = Reading.of(arguments.answers)
    arguments.out.mkdir(parents=True, exist_ok=True)
    columns = ("kind", "against_oracle", "against_pooled", "pooled_against_oracle", "response")
    with (arguments.out / "headroom.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for kind in (None, *sorted(set(reading.kinds))):
            part = reading.subset(kind)
            row = (
                kind or "all",
                part.ratio("forecaster", "oracle"),
                part.ratio("forecaster", "pooled"),
                part.ratio("pooled", "oracle"),
                part.response(),
            )
            writer.writerow((row[0], *(f"{v:.4g}" for v in row[1:])))
            print(" ".join(f"{v:.3f}" if isinstance(v, float) else f"{v:18s}" for v in row))


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs the model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    answering = commands.add_parser("answer")
    answering.add_argument("--farm", required=True)
    answering.add_argument("--hourly", type=Path, required=True)
    answering.add_argument("--folds", type=int, required=True, help="fold 0 of these is left out")
    answering.add_argument("--models", type=Path, required=True, help="thermal_network_audit's")
    answering.add_argument("--until", type=date.fromisoformat, default=date(2020, 1, 1))
    answering.add_argument("--systems", type=int, default=200)
    answering.add_argument("--windows", type=int, default=8, help="per system")
    # A fit on long contexts is read on them too: the cells' 47 hours are another question.
    answering.add_argument("--context", type=int, default=CONTEXT, help="hours handed")
    answering.add_argument("--seed", type=int, default=SEED)
    answering.add_argument("--model", default="amazon/chronos-2")
    answering.add_argument("--fits", type=Path, help="a fit's directory, to answer with it")
    answering.add_argument("--checkpoint", default="checkpoint")
    answering.add_argument("--device", default="mps")
    answering.add_argument("--out", type=Path, required=True)
    reading = commands.add_parser("read")
    reading.add_argument("--answers", type=Path, nargs="+", required=True)
    reading.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    {"answer": answer, "read": read}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
