r"""How far synthetic systems are told from the real spans they take their conditions from.

Before a fit reads synthetic systems, they are held to the real spans as synthetic time series
are judged: on the same spans, one system drawn on each (``fleet_synthetic_systems.py``), both
cut into windows of a week.

- ``correlation``: the mean over every two temperatures of the absolute difference between the
  correlation of their hourly changes in the real spans and in the systems, each the median over
  spans (the correlational score of synthetic-series benchmarks, on changes, since the levels of
  every temperature follow the seasons together). Read also within kinds, where a real turbine's
  siblings move almost as one, and across them.
- ``discriminative``: a boosted classifier told real windows from synthetic ones on each
  window's features — every temperature's spread of change, lag-one autocorrelation of change
  and correlation of change with the power's, and every two temperatures' correlation of change
  — trained on half of the spans and tested on the other half; the score is how far its
  accuracy lies from a half (nought: not told apart; a half: told apart every time).

    uv run scripts/synthetic_fidelity.py --farm kelmarsh --hourly DIR --folds 4 \\
        --models DIR/models-kelmarsh.json --until 2019-01-01 --out DIR

Writes ``fidelity-<farm>.csv``: one row per response and score.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections.abc import Sequence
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
    RESPONSES,
    Series,
    conditions_read,
    of_turbines,
    read_models,
    synthetic_series,
)
from scripts.thermal_network import kinds_of  # noqa: E402

Floats = NDArray[np.float64]
WEEK = 168
# A window's correlation is read where both temperatures change in this many of its hours.
LEAST_PAIRED = 48
SEED = 2000
COLUMNS = ("farm", "response", "score", "value")


def changes_correlation(targets: Floats) -> Floats:
    """The correlation of every two temperatures' hourly changes over the hours both read."""
    changes = np.diff(targets, axis=1)
    count = len(changes)
    out = np.full((count, count), np.nan)
    for one in range(count):
        for other in range(count):
            both = np.isfinite(changes[one]) & np.isfinite(changes[other])
            if both.sum() < LEAST_PAIRED:
                continue
            first, second = changes[one, both], changes[other, both]
            if first.std() and second.std():
                out[one, other] = np.corrcoef(first, second)[0, 1]
    return out


def median_correlation(spans: Sequence[Floats]) -> Floats:
    """The median over spans of their changes' correlation."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.asarray(np.nanmedian(np.stack([changes_correlation(s) for s in spans]), axis=0))


def correlation_scores(
    real: Sequence[Floats], systems: Sequence[Floats], kinds: Sequence[str]
) -> dict[str, float]:
    """The mean absolute difference of the median correlations, all, within and across kinds."""
    difference = np.abs(median_correlation(real) - median_correlation(systems))
    upper = np.triu_indices(len(kinds), 1)
    same = np.array([kinds[int(i)] == kinds[int(j)] for i, j in zip(*upper, strict=True)])
    pairs = difference[upper]
    return {
        "correlation": float(np.nanmean(pairs)),
        "correlation_within_kinds": float(np.nanmean(pairs[same])),
        "correlation_across_kinds": float(np.nanmean(pairs[~same])),
    }


def window_features(targets: Floats, power: Floats) -> Floats:
    """A window's features: each temperature's spread, persistence and response, and its pairs."""
    changes = np.diff(targets, axis=1)
    moved = np.diff(power)
    own = []
    for change in changes:
        read = np.isfinite(change)
        with_power = read & np.isfinite(moved)
        spread = float(np.std(change[read])) if read.sum() > 2 else np.nan
        later = read[1:] & read[:-1]
        persistence = (
            float(np.corrcoef(change[1:][later], change[:-1][later])[0, 1])
            if later.sum() > 2 and change[read].std()
            else np.nan
        )
        response = (
            float(np.corrcoef(change[with_power], moved[with_power])[0, 1])
            if with_power.sum() > 2 and change[with_power].std() and moved[with_power].std()
            else np.nan
        )
        own += [spread, persistence, response]
    pairs = changes_correlation(targets)[np.triu_indices(len(targets), 1)]
    return np.concatenate([own, pairs])


def windows(spans: Sequence[Series], targets: Sequence[Floats]) -> tuple[Floats, NDArray[np.int64]]:
    """Each week of each span's temperatures as features, with the span it is of."""
    features, owners = [], []
    for number, (span, values) in enumerate(zip(spans, targets, strict=True)):
        power = span["past_covariates"][f"s{SENVION.power}"]
        for start in range(0, values.shape[1] - WEEK + 1, WEEK):
            week = slice(start, start + WEEK)
            features.append(window_features(values[:, week], power[week]))
            owners.append(number)
    return np.stack(features), np.asarray(owners)


def discriminative_score(
    spans: Sequence[Series], real: Sequence[Floats], systems: Sequence[Floats], seed: int
) -> float:
    """How far from a half a classifier's accuracy lies, real against synthetic, on unseen spans."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    truth, owners = windows(spans, real)
    drawn, drawn_owners = windows(spans, systems)
    features = np.concatenate([truth, drawn])
    labels = np.concatenate([np.zeros(len(truth)), np.ones(len(drawn))])
    owner = np.concatenate([owners, drawn_owners])
    # A span's real and synthetic windows fall on the same side, so no span is read on both.
    tested = np.random.default_rng(seed).permutation(len(spans))[: len(spans) // 2]
    held = np.isin(owner, tested)
    classifier = HistGradientBoostingClassifier(random_state=seed)
    classifier.fit(features[~held], labels[~held])
    accuracy = float((classifier.predict(features[held]) == labels[held]).mean())
    return abs(accuracy - 0.5)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the data
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--folds", type=int, required=True, help="fold 0 of these is left out")
    parser.add_argument("--models", type=Path, required=True, help="thermal_network_audit's")
    parser.add_argument("--until", type=date.fromisoformat, default=date(2019, 1, 1))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    turbines = loaded_farm(arguments.hourly)
    _, left_out = scope_of(arguments.farm, [t.name for t in turbines], fold=0, of=arguments.folds)
    trained = training_series({arguments.farm: turbines}, left_out=left_out, until=arguments.until)
    spans = [s for s in trained.real if conditions_read(s, LEAST_READ)]
    names = [t.partition("/")[2] for t in trained.turbines]
    models = of_turbines(read_models(arguments.models), names)
    kinds = kinds_of(SENVION)
    real = [s["target"] for s in spans]
    rows = []
    for response in RESPONSES:
        drawn = []
        for number, span in enumerate(spans):
            (system,) = synthetic_series(
                [span],
                response=response,
                count=1,
                seed=arguments.seed + number,
                models=models if response == "physics" else None,
            )
            drawn.append(system["target"])
        scores = correlation_scores(real, drawn, kinds)
        scores["discriminative"] = discriminative_score(spans, real, drawn, arguments.seed)
        for name, value in scores.items():
            rows.append(
                {"farm": arguments.farm, "response": response, "score": name, "value": value}
            )
            print(f"{arguments.farm} {response:8s} {name:26s} {value:.3f}", flush=True)
    arguments.out.mkdir(parents=True, exist_ok=True)
    with (arguments.out / f"fidelity-{arguments.farm}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows({**r, "value": f"{r['value']:.4g}"} for r in rows)


if __name__ == "__main__":  # pragma: no cover
    main()
