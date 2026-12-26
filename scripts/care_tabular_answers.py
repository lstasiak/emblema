r"""A tabular foundation model's answer for every hour of a planned year, in the farm's trees' seat.

The farm's trees answer a component temperature of a turbine they never read from the operating
conditions of the hour and the loads before it, having been fitted on the farm's other turbines.
Here a tabular foundation model is handed the same: as its context, rows of the other turbines'
hours (the table ``care_known_truth_turns.py tables`` writes for the excerpt), each the trees'
inputs and the temperature; then the excerpt's hours, to answer. It is handed no temperature of
the turbine it answers, so a fault growing in one is in nothing it reads.

The model is not a dependency of this package, so this runs in its own environment:

    uv run --isolated --no-project --python 3.12 --with tabpfn==10.5.0 --with torch==2.15.0 \\
        python -I scripts/care_tabular_answers.py fetch --weights DIR
    ... answer --hourly DIR --tables DIR --plan DIR --weights DIR --out DIR \\
        [--event FARM NUMBER]... [--trial] [--device mps]
    uv run scripts/care_tabular_answers.py answer --model ridge_table \\
        --hourly DIR --tables DIR --plan DIR --out DIR [--event FARM NUMBER]... [--trial]

``fetch`` downloads the weights of TabPFN v2's regressor once. ``--model ridge_table`` puts a
ridge in the model's seat, on the same rows by the same path: the cheapest model of what the
tabular one is handed, which it must lead. ``answer`` writes
``answers-<farm>-<event>.npz`` per planned excerpt: ``answers`` ``[hours, temperatures]`` over the
fitted year for the temperatures of the first chunk, missing where an hour's conditions are not
whole, with what they were answered from (``Provenance``). It refuses a tree with changes but
under ``--trial``, and passes over a file already written only if this very run would write the
same from the same. Built with PriorLabs-TabPFN.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run in the model's own environment: only the sibling scripts are reached from the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.care_chronos2_answers import (  # noqa: E402
    Provenance,
    chunks_of,
    clean_source,
    kept,
    planned_rows,
    saved,
)

Floats = NDArray[np.float64]
# A model fitted on a table's rows and the temperature in them, then asked for other rows.
Fit = Callable[[Floats, Floats], Callable[[Floats], Floats]]

FORM = "tabpfn-v2"
CONTROL = "ridge_table"
# The fewest rows of its table a temperature must be scored in to be answered.
LEAST_ROWS = 12
WEIGHTS = "tabpfn-v2-regressor.ckpt"
# One pass over the table: averaging eight changed the error by under a hundredth of it.
ESTIMATORS = 1


def year_answers(
    features: Floats, values: Floats, hours: Floats, fitted: int, conditions: int, fit: Fit
) -> Floats:
    """``[hours, temperatures]``: each temperature of the first chunk over the fitted year.

    Args:
        features: The table's rows, ``[rows, inputs]``.
        values: The temperatures in them, ``[rows, temperatures]``, missing where not scored.
        hours: The excerpt's hours, ``[hours, inputs]``.
        fitted: How many hours, from the first, are the fitted year.
        conditions: How many conditions the farm's forecaster is handed, which sets the chunk.
        fit: The model.

    Returns:
        The answers, missing after the fitted year, where an hour's inputs are not whole and
        for a temperature scored in too few of the table's rows.
    """
    answers = np.full((len(hours), values.shape[1]), np.nan)
    whole = np.isfinite(hours).all(axis=1)
    whole[fitted:] = False
    for t in chunks_of(values.shape[1], conditions)[0]:
        known = np.isfinite(values[:, t])
        if known.sum() >= LEAST_ROWS and whole.any():
            answers[whole, t] = fit(features[known], values[known, t])(hours[whole])
    return answers


def write_answers(
    rows: Sequence[Mapping[str, str]],
    hourly: Path,
    tables: Path,
    out: Path,
    fit: Fit,
    *,
    source: tuple[str, bool],
    form: str = FORM,
    runtime: str = "",
) -> None:
    """The model's answers over each planned excerpt's fitted year.

    Raises:
        SystemExit: If a file found was answered from other hours, another table or source, or
            by another model.
    """
    for row in rows:
        label = row["label"]
        hours_path, table_path = hourly / f"hourly-{label}.npz", tables / f"table-{label}.npz"
        digest = hashlib.sha256(hours_path.read_bytes() + table_path.read_bytes()).hexdigest()
        wanted = Provenance(digest, form, *source, runtime=runtime)
        target = out / f"answers-{label}.npz"
        if target.exists():
            kept(target, wanted)
            continue
        started = time.monotonic()
        held, table = np.load(hours_path), np.load(table_path)
        answers = year_answers(
            table["features"],
            table["values"],
            held["features"],
            int(held["fitted"]),
            len(held["conditions"]),
            fit,
        )
        saved(target, wanted, answers=answers)
        print(f"{label}: answered in {time.monotonic() - started:.0f} s", flush=True)


def tabpfn_fit(weights: Path, device: str) -> Fit:  # pragma: no cover
    """TabPFN v2's regressor, its mean answer, from weights kept on disk."""
    from tabpfn import TabPFNRegressor  # ty: ignore[unresolved-import]

    def fit(rows: Floats, values: Floats) -> Callable[[Floats], Floats]:
        model = TabPFNRegressor(
            model_path=str(weights / WEIGHTS),
            device=device,
            n_estimators=ESTIMATORS,
            random_state=0,
        ).fit(rows, values)

        def answer(new: Floats) -> Floats:
            return np.asarray(model.predict(new, output_type="mean"), dtype=np.float64)

        return answer

    return fit


def ridge(rows: Floats, values: Floats) -> Callable[[Floats], Floats]:  # pragma: no cover
    """The reading's ridge: rows standardised, its penalty chosen on halves of them."""
    from scripts.care_normal_behaviour_scores import ridge_fit

    return ridge_fit(rows, values, 0)


def runtime_of(weights: Path, device: str) -> str:  # pragma: no cover
    """The library, the weights by the start of their digest, the device and the estimators."""
    from importlib.metadata import version

    held = hashlib.sha256((weights / WEIGHTS).read_bytes()).hexdigest()[:12]
    return f"tabpfn {version('tabpfn')} v2 {held} torch {version('torch')} {device} x{ESTIMATORS}"


def fetched(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads the network
    from tabpfn.model_loading import (  # ty: ignore[unresolved-import]
        ModelVersion,
        download_model,
    )

    arguments.weights.mkdir(parents=True, exist_ok=True)
    done: Any = download_model(
        arguments.weights / WEIGHTS, version=ModelVersion.V2, which="regressor", model_name=WEIGHTS
    )
    if done != "ok":
        raise SystemExit(f"the weights were not fetched: {done}")
    print(f"{WEIGHTS} in {arguments.weights}", flush=True)


def answered(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    source = clean_source(arguments.trial)
    rows = planned_rows(arguments.plan, arguments.event)
    arguments.out.mkdir(parents=True, exist_ok=True)
    fit: Fit = ridge
    runtime = CONTROL
    if arguments.model == FORM:
        if arguments.weights is None:
            raise SystemExit(f"{FORM} needs its --weights")
        fit = tabpfn_fit(arguments.weights, arguments.device)
        runtime = runtime_of(arguments.weights, arguments.device)
    write_answers(
        rows,
        arguments.hourly,
        arguments.tables,
        arguments.out,
        fit,
        source=source,
        form=arguments.model,
        runtime=runtime,
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs the model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").add_argument("--weights", type=Path, required=True)
    answer = commands.add_parser("answer")
    answer.add_argument("--model", choices=(FORM, CONTROL), default=FORM)
    answer.add_argument("--weights", type=Path)
    for name in ("--hourly", "--tables", "--plan", "--out"):
        answer.add_argument(name, type=Path, required=True)
    answer.add_argument("--event", nargs=2, action="append", default=[])
    answer.add_argument("--trial", action="store_true", help="answer with tracked changes")
    answer.add_argument("--device", default="mps")
    arguments = parser.parse_args(argv)
    {"fetch": fetched, "answer": answered}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
