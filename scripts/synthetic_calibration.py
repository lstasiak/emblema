r"""How far the synthetic systems' models may be randomised and still look like the real spans.

A physical synthetic system is a free run of a turbine's own grey-box models, randomised around
their fitted values (``fleet_synthetic_systems.py``). Randomised too little, the systems repeat
the fleet; too much, they stop looking like turbines: a time constant stretched twice slows every
hourly response, and a run that drifts out of bounds is drawn again, which favours the slow ones.
The widths are read here as a predictive check on the spans a fit reads, before any fit: for each
width on a grid, a system is drawn on each span and, per kind of component, four statistics of
each temperature — its spread, how fast it forgets the hour before (one less its lag-one
autocorrelation), how its hourly change follows the power's (their correlation) and how it follows
the mean change of the system's other temperatures of its kind (``coherence``: a turbine's three
pitch motors move almost as one) — set against the real spans'. The fitted models run free with
no randomisation are the reference: a width passes where, for every kind on every farm, the
systems' median of each statistic stays within ``TOLERANCE`` of that reference's (the
correlations by an absolute margin where it is wider) —
the randomisation spreads the systems without shifting them — and the real median lies within
the systems' tenth to ninetieth percentiles — they cover the fleet. How near the reference itself
lies to the real spans is the models' own fidelity, written beside as the row of no width. The
widest grid point that passes is taken; how often draws drift is printed beside.

    uv run scripts/synthetic_calibration.py --farm kelmarsh --hourly DIR --folds 4 \\
        --models DIR/models-kelmarsh.json --out DIR

Writes ``statistics-<farm>.csv``: one row per width, kind and statistic — the real and the
systems' median and percentiles, the share of draws drifting and whether it passes.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import warnings
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.fleet_adaptation import LEAST_READ, scope_of, training_series  # noqa: E402
from scripts.fleet_hours import SENVION, loaded_farm  # noqa: E402
from scripts.fleet_synthetic_systems import (  # noqa: E402
    HIDDEN_KINDS,
    Randomisation,
    Series,
    TurbineModels,
    conditions_of,
    conditions_read,
    drawn_system,
    kind_run,
    of_turbines,
    read_models,
    scales_of,
    with_hidden_activity,
)
from scripts.thermal_network import Drivers, kinds_of  # noqa: E402

Floats = NDArray[np.float64]
STATISTICS = ("spread", "forgetting", "response", "coherence")
# How far the systems' median may move from the anchor: by a factor, or for the correlations by a
# factor or an absolute margin, whichever is wider.
TOLERANCE = {"spread": 1.5, "forgetting": 1.3, "response": 1.33, "coherence": 1.25}
MARGIN = {"response": 0.05, "coherence": 0.05}
GRID = {
    "timing": (1.0, 1.25),
    "sources": (1.0, 1.25, 1.5, 2.0),
    "narrow": (1.0, 1.1),
    "noise": (1.0, 1.5),
    "hidden": (0.0, 0.5, 1.0),
}
COLUMNS = (
    "farm",
    "timing",
    "sources",
    "narrow",
    "noise",
    "hidden",
    "kind",
    "statistic",
    "real",
    "reference",
    "systems",
    "systems_low",
    "systems_high",
    "drifted",
    "passes",
)


def correlation_of_changes(first: Floats, second: Floats) -> float | None:
    """The correlation of two series' hourly changes over the hours both read, or None."""
    one, other = np.diff(first), np.diff(second)
    both = np.isfinite(one) & np.isfinite(other)
    if both.sum() < LEAST_READ:
        return None
    if not one[both].std() or not other[both].std():
        return 0.0
    return float(np.corrcoef(one[both], other[both])[0, 1])


def statistics(run: Floats, power: Floats, siblings: Floats | None) -> tuple[float, ...] | None:
    """A run's spread, forgetting, response and coherence, or None where too few hours are read.

    The coherence is NaN for a temperature with no other of its kind in the system.
    """
    both = np.isfinite(run[:-1]) & np.isfinite(run[1:]) & np.isfinite(power[:-1])
    both &= np.isfinite(power[1:])
    if both.sum() < LEAST_READ:
        return None
    forgetting = 1 - float(np.corrcoef(run[:-1][both], run[1:][both])[0, 1])
    response = correlation_of_changes(run, power)
    coherence = None if siblings is None else correlation_of_changes(run, siblings)
    return (
        float(np.nanstd(run)),
        forgetting,
        response if response is not None else 0.0,
        coherence if coherence is not None else np.nan,
    )


def system_of_statistics(
    targets: Floats, power: Floats, kinds: Sequence[str]
) -> list[tuple[str, tuple[float, ...]]]:
    """Each temperature's kind and statistics, its siblings those of its kind in the system."""
    out = []
    for channel, kind in enumerate(kinds):
        others = [c for c, k in enumerate(kinds) if k == kind and c != channel]
        siblings = None
        if others:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                siblings = np.nanmean(targets[others], axis=0)
        found = statistics(targets[channel], power, siblings)
        if found is not None:
            out.append((kind, found))
    return out


def real_statistics(
    spans: Sequence[Series], kinds: Sequence[str]
) -> dict[str, list[tuple[float, ...]]]:
    out: dict[str, list[tuple[float, ...]]] = {kind: [] for kind in set(kinds)}
    for span in spans:
        power = span["past_covariates"][f"s{SENVION.power}"]
        for kind, found in system_of_statistics(span["target"], power, kinds):
            out[kind].append(found)
    return out


def system_statistics(
    spans: Sequence[Series],
    kinds: Sequence[str],
    models: Sequence[TurbineModels],
    widths: Randomisation,
    seed: int,
) -> tuple[dict[str, list[tuple[float, ...]]], dict[str, float]]:
    """Each kind's statistics of one system per span, and the share of first draws drifting.

    The share drifting is read on one draw of each kind of one turbine, without the redraws that
    favour slow systems; the statistics are of the systems as drawn, redraws and all.
    """
    generator = np.random.default_rng(seed)
    scales = scales_of(spans)
    out: dict[str, list[tuple[float, ...]]] = {kind: [] for kind in set(kinds)}
    drawn: dict[str, list[bool]] = {kind: [] for kind in set(kinds)}
    for span in spans:
        drivers = Drivers.of(conditions_of(span), scales)
        turbine = models[int(generator.integers(len(models)))]
        shocks = turbine.shocks(drivers.hours, generator)
        hidden = with_hidden_activity(drivers, widths.hidden, generator)
        for kind in dict.fromkeys(kinds):
            read = hidden if kind in HIDDEN_KINDS else drivers
            seed_of = int(generator.integers(2**63))
            drawn[kind].append(kind_run(turbine, kind, read, shocks, widths, seed_of) is None)
        try:
            targets, _ = drawn_system(drivers, kinds, models, widths, generator)
        except ValueError:
            continue
        targets[~np.isfinite(span["target"])] = np.nan
        power = span["past_covariates"][f"s{SENVION.power}"]
        for kind, found in system_of_statistics(targets, power, kinds):
            out[kind].append(found)
    return out, {kind: float(np.mean(flags)) for kind, flags in drawn.items()}


def compared(
    real: Mapping[str, list[tuple[float, ...]]],
    systems: Mapping[str, list[tuple[float, ...]]],
    reference: Mapping[str, list[tuple[float, ...]]] | None = None,
) -> list[dict[str, object]]:
    """One row per kind and statistic: the medians, the systems' percentiles, whether it passes.

    The systems' median is held to the ``reference``'s, the models run free with no
    randomisation; with none, to the real one, which reads the models' own fidelity. The systems
    must also cover the real median, but for a statistic the reference itself misses: a model's
    own infidelity is no width's to mend, and holding every width to it would pass none.
    """
    rows: list[dict[str, object]] = []
    for kind in sorted(real):
        truth, drawn = np.asarray(real[kind]), np.asarray(systems[kind])
        held = np.asarray((reference or real)[kind])
        for column, name in enumerate(STATISTICS):
            if np.isnan(truth[:, column]).all():
                continue
            middle = float(np.nanmedian(truth[:, column]))
            anchor = float(np.nanmedian(held[:, column])) if len(held) else np.nan
            theirs, low, high = spread_of(drawn, column)
            faithful = True
            if reference is not None:
                _, held_low, held_high = spread_of(held, column)
                faithful = passes(name, middle, anchor, held_low, held_high) and bool(
                    held_low <= middle <= held_high
                )
            rows.append(
                {
                    "kind": kind,
                    "statistic": name,
                    "real": middle,
                    "systems": theirs,
                    "systems_low": low,
                    "systems_high": high,
                    "reference": anchor,
                    "passes": passes(name, anchor, theirs, low, high)
                    and (bool(low <= middle <= high) or not faithful),
                }
            )
    return rows


def spread_of(drawn: Floats, column: int) -> tuple[float, float, float]:
    """A statistic's median and tenth and ninetieth percentiles over runs, NaN where none."""
    if not len(drawn) or not np.isfinite(drawn[:, column]).any():
        return np.nan, np.nan, np.nan
    low, high = (float(q) for q in np.nanquantile(drawn[:, column], (0.1, 0.9)))
    return float(np.nanmedian(drawn[:, column])), low, high


def passes(statistic: str, anchor: float, systems: float, low: float, high: float) -> bool:
    """Whether the systems' median keeps within tolerance of ``anchor`` and their range holds it."""
    if not np.isfinite(systems) or not np.isfinite(anchor) or not low <= anchor <= high:
        return False
    widest = TOLERANCE[statistic]
    if abs(systems - anchor) <= MARGIN.get(statistic, 0.0):
        return True
    if anchor == 0 or systems / anchor <= 0:
        return False
    return 1 / widest <= systems / anchor <= widest


def grid() -> list[Randomisation]:
    """Every width on the grid, the widest first."""
    points = [
        Randomisation(timing=t, sources=s, narrow=n, noise=e, hidden=h)
        for t, s, n, e, h in itertools.product(*(GRID[k] for k in GRID))
    ]
    return sorted(
        points,
        key=lambda w: (w.timing * w.sources * w.narrow * w.noise, w.hidden),
        reverse=True,
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the data
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--folds", type=int, required=True, help="fold 0 of these is left out")
    parser.add_argument("--models", type=Path, required=True, help="thermal_network_audit's")
    parser.add_argument("--until", type=date.fromisoformat, default=date(2020, 1, 1))
    parser.add_argument("--spans", type=int, default=60, help="spans read, spread over all")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    turbines = loaded_farm(arguments.hourly)
    _, left_out = scope_of(arguments.farm, [t.name for t in turbines], fold=0, of=arguments.folds)
    trained = training_series({arguments.farm: turbines}, left_out=left_out, until=arguments.until)
    lending = [s for s in trained.real if conditions_read(s, LEAST_READ)]
    spans = lending[:: max(len(lending) // arguments.spans, 1)]
    names = [t.partition("/")[2] for t in trained.turbines]
    models = of_turbines(read_models(arguments.models), names)
    kinds = kinds_of(SENVION)
    real = real_statistics(spans, kinds)
    none = Randomisation(timing=1.0, sources=1.0, narrow=1.0, noise=1.0, hidden=0.0)
    reference, _ = system_statistics(spans, kinds, models, none, arguments.seed)
    arguments.out.mkdir(parents=True, exist_ok=True)
    path = arguments.out / f"statistics-{arguments.farm}.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        for widths in (none, *grid()):
            systems, drifted = system_statistics(spans, kinds, models, widths, arguments.seed)
            rows = compared(real, systems, None if widths == none else reference)
            for row in rows:
                writer.writerow(
                    {
                        "farm": arguments.farm,
                        "timing": widths.timing,
                        "sources": widths.sources,
                        "narrow": widths.narrow,
                        "noise": widths.noise,
                        "hidden": widths.hidden,
                        "drifted": f"{drifted[str(row['kind'])]:.3f}",
                        **{k: f"{v:.4g}" if isinstance(v, float) else v for k, v in row.items()},
                    }
                )
            failing = [f"{r['kind']}/{r['statistic']}" for r in rows if not r["passes"]]
            print(
                f"{arguments.farm} {widths}: drifted {max(drifted.values()):.2f}, "
                f"failing {failing}",
                flush=True,
            )


if __name__ == "__main__":  # pragma: no cover
    main()
