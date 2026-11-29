r"""The farm's trees' answer for every hour a fine-tuned forecaster handed the trees reads.

A fit of the forecaster reads the farm's turbines outside one fold and answers the cells of those
in it (``fleet_chronos2_adapted.py``). A hybrid fit reads beside each hour the farm's
normal-behaviour trees' answer for it (``--hybrid``), so every hour it reads or answers needs one,
from trees that never read that hour:

- a turbine the fit reads (``read/<name>``): every hour before the cut, answered by trees fitted
  on the farm's other turbines outside the fold;
- a start the fit answers (``answered/<axis>``): the hours from the start to the end of its first
  span, as the new turbine has them (``Turbine.before``), answered by the trees its cells were
  answered by, fitted on the turbines outside the fold: wherever those answered a cell, this is
  their answer at its hour.

Every tree is fitted before the cut as ``fleet_tree_answers.py`` fits it, on the same rows, draws
and seeds; with ``--gaps`` as its ``gaps`` trees are, on the rows whose conditions are not all read
too, and then it answers such hours as well, which a fit reads where a farm's early years lack a
condition. The trees run in a process without torch, whose OpenMP runtime clashes with XGBoost's
on macOS:

    uv run scripts/fleet_tree_hours.py --farm kelmarsh --hourly DIR \\
        --cells DIR/answers-kelmarsh-all.csv --fit-until 2020-01-01 --folds 4 --fold 0 \\
        --out FILE.npz

Writes one array per turbine read (``[hours before the cut, temperatures]``) and per start
answered (``[SPAN + 1 hours from the start, temperatures]``), NaN where the trees answer not, and
``about``, as JSON: the farm, the fold and its turbines, the cut, the seed, the trees' form
(``gaps``, ``most_rows``) and the manifest the hourly means were read from, which a hybrid fit's
record keeps and its answers are held to.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_ladder import read_cells  # noqa: E402
from scripts.cold_start_cells import CONTEXT  # noqa: E402
from scripts.fleet_adaptation import SPAN, folds  # noqa: E402
from scripts.fleet_cold_start_cells import Rows, latest, scorable  # noqa: E402
from scripts.fleet_hours import (  # noqa: E402
    TARGETS,
    Turbine,
    hour_of,
    hourly_manifest,
    loaded_farm,
    parsed_axis,
)
from scripts.fleet_tree_answers import (  # noqa: E402
    MOST_ROWS,
    ROWS,
    Fit,
    fitted_without,
    fleet_rows,
    xgboost_fit,
)

Floats = NDArray[np.float64]
TREE = "fleet_nbm_trees"


def answered_hours(
    values: Floats,
    kind: Rows,
    channel: int,
    hours: NDArray[np.int64],
    model: Callable[[Floats], Floats],
    *,
    gaps: bool = False,
) -> Floats:
    """The trees' answer for each of ``hours``, NaN where it has none.

    An hour none of whose 47 before read the channel has no row to fill, and no answer. Other
    readings missing leave it unanswered too, or with ``gaps`` answered as the trees were fitted
    — so then it answers hours the cells' trees, which keep only whole rows, leave blank.
    """
    out = np.full(len(hours), np.nan)
    counts = np.concatenate([[0], np.cumsum(np.isfinite(values[:, channel]))])
    at = np.flatnonzero(counts[hours] - counts[hours - CONTEXT] > 0)
    if not len(at):
        return out
    rows = kind.of(values, latest(values), hours[at], channel)
    kept = np.ones(len(rows), dtype=np.bool_) if gaps else np.isfinite(rows).all(axis=1)
    if kept.any():
        out[at[kept]] = model(rows[kept])
    return out


def fold_hours(
    turbines: Sequence[Turbine],
    fold: Sequence[str],
    starts: Sequence[str],
    fit: Fit,
    *,
    cut: date,
    seed: int = 1,
    most: int = MOST_ROWS,
    gaps: bool = False,
) -> dict[str, Floats]:
    """Every array the fold's hybrid fits read: ``read/<name>`` and ``answered/<axis>``.

    ``starts`` are the axes of the fold's cells.

    Raises:
        ValueError: If a start's turbine is outside the fold, or a start lies before the cut.
    """
    for axis in starts:
        name, day = parsed_axis(axis)
        if name not in fold:
            raise ValueError(f"{axis} is no start of the fold {sorted(fold)}")
        if day < cut:
            raise ValueError(f"{axis} starts before the trees' cut {cut}")
    kind = ROWS[TREE]
    until = hour_of(cut)
    reading = [t for t in turbines if t.name not in fold]
    by_name = {t.name: t for t in turbines}
    read = {t.name: (scorable(t.values), latest(t.values)) for t in turbines}
    out = {f"read/{t.name}": np.full((until, len(TARGETS)), np.nan) for t in reading}
    news = {}
    for axis in starts:
        name, day = parsed_axis(axis)
        start = hour_of(day)
        values = by_name[name].before(start).values
        end = min(start + SPAN + 1, len(values))
        news[axis] = (values, np.arange(start, end, dtype=np.int64))
        out[f"answered/{axis}"] = np.full((SPAN + 1, len(TARGETS)), np.nan)
    own = np.arange(CONTEXT, until, dtype=np.int64)
    for channel in range(len(TARGETS)):
        rows_of = fleet_rows(turbines, read, kind, channel, until, gaps=gaps)
        for turbine in reading:
            model = fitted_without(
                rows_of, {turbine.name, *fold}, fit, seed=seed, channel=channel, most=most
            )
            if model is not None:
                out[f"read/{turbine.name}"][CONTEXT:, channel] = answered_hours(
                    turbine.values, kind, channel, own, model, gaps=gaps
                )
        model = fitted_without(rows_of, set(fold), fit, seed=seed, channel=channel, most=most)
        if model is None:
            continue
        for axis, (values, hours) in news.items():
            out[f"answered/{axis}"][: len(hours), channel] = answered_hours(
                values, kind, channel, hours, model, gaps=gaps
            )
    return out


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs XGBoost
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", required=True)
    parser.add_argument("--hourly", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True, help="the cells the fold answers")
    parser.add_argument("--fit-until", type=date.fromisoformat, required=True)
    parser.add_argument("--folds", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument(
        "--gaps", action="store_true", help="fit and answer rows lacking a condition"
    )
    parser.add_argument("--most-rows", type=int, default=MOST_ROWS, help="0: every row")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if "torch" in sys.modules:
        raise SystemExit("torch is loaded: XGBoost's OpenMP must not share its process")
    try:
        manifest = hourly_manifest(arguments.hourly)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    turbines = loaded_farm(arguments.hourly)
    fold = folds([t.name for t in turbines], arguments.folds)[arguments.fold]
    starts = sorted({a for _, a, _ in read_cells(arguments.cells) if parsed_axis(a)[0] in fold})
    out = fold_hours(
        turbines,
        fold,
        starts,
        xgboost_fit(arguments.jobs),
        cut=arguments.fit_until,
        seed=arguments.seed,
        most=arguments.most_rows,
        gaps=arguments.gaps,
    )
    stated = {
        "manifest": manifest,
        "farm": arguments.farm,
        "fold": arguments.fold,
        "folds": arguments.folds,
        "turbines": list(fold),
        "until": arguments.fit_until.isoformat(),
        "seed": arguments.seed,
        "gaps": arguments.gaps,
        "most_rows": arguments.most_rows,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    # Every array by its name; typed loosely, as numpy's own keywords share the namespace.
    arrays: dict[str, Any] = {k: v.astype(np.float32) for k, v in out.items()}
    np.savez_compressed(arguments.out, about=np.array(json.dumps(stated)), **arrays)
    read = sum(k.startswith("read/") for k in out)
    print(f"{arguments.out}: {read} turbines read, {len(starts)} starts")


if __name__ == "__main__":  # pragma: no cover
    main()
