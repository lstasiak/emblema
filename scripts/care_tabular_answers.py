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
        [--event FARM NUMBER]... [--trial] [--device mps] [--estimators 1]
    uv run scripts/care_tabular_answers.py answer \\
        --model ridge_table | ridge-outside | ridge-unclipped | ridge-two | trees-small \\
        --hourly DIR --tables DIR --plan DIR --out DIR [--event FARM NUMBER]... [--trial]

``fetch`` downloads the weights of TabPFN v2's regressor once. ``--model ridge_table`` puts a
ridge in the model's seat, on the same rows by the same path: the cheapest model of what the
tabular one is handed, which it must lead. ``answer`` writes
``answers-<farm>-<event>.npz`` per planned excerpt: ``answers`` ``[hours, temperatures]`` over the
fitted year for the temperatures of the first chunk, missing where an hour's conditions are not
whole, with what they were answered from (``Provenance``). It refuses a tree with changes but
under ``--trial``, and passes over a file already written only if this very run would write the
same from the same. Built with PriorLabs-TabPFN.

Handed instead the tables ``care_known_truth_turns.py stretches`` writes, the model stands in
the seat of a turbine's own first hours: each 30-day segment is answered from the rows of the
turbine's own stretch that ends a week before it, the rows the reading's ridge of that stretch
is fitted on. ``--model ridge-outside``, ``ridge-unclipped``, ``ridge-two`` and ``trees-small``
put the cheaper models of a stretch in the same seat by the same path (``OF_STRETCH``), in the
project's environment. The file then says the segments it answers and its form is the model
with the stretch's hours, as ``tabpfn-v2_168``.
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
    GAP,
    SEGMENT,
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
# The cheaper models of a turbine's own stretch, read beside the tabular one on the same rows: the
# reading's ridge by this path, which must read as the reading's own does; the ridge answering
# beyond the stretch's span unclipped; a ridge on the power and the temperature outside alone;
# and small trees.
OF_STRETCH = ("ridge-outside", "ridge-unclipped", "ridge-two", "trees-small")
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


def stretch_answers(
    features: Floats, targets: Floats, table: Mapping[str, Any], conditions: int, fit: Fit
) -> Floats:
    """``[hours, temperatures]``: each temperature of the first chunk over each segment.

    A segment is answered from the hours of the turbine's own stretch before it that the table
    names (``care_known_truth_turns.py stretches``), so every model of a stretch reads the same
    rows. Missing outside the segments, in an hour whose conditions are not whole and for a
    temperature the table names no rows for.
    """
    answers = np.full(targets.shape, np.nan)
    length = int(table["length"])
    for at, start in enumerate(table["starts"]):
        stretch = np.arange(start - GAP - length, start - GAP)
        answered = np.arange(start, start + SEGMENT)[table["read"][at]]
        for t in chunks_of(targets.shape[1], conditions)[0]:
            handed = stretch[table["rows"][at, :, t]]
            if len(handed) and len(answered):
                answers[answered, t] = fit(features[handed], targets[handed, t])(features[answered])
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

    From a table of the farm's other turbines' rows the whole year is answered. From a table of
    the turbine's own stretches each segment is, and the file says the segments and names the
    model with the stretch's hours (``tabpfn-v2_168``), as the reading asks of such a model.

    Raises:
        SystemExit: If a file found was answered from other hours, another table or source, or
            by another model; or the model is none of those read on the table's kind of rows.
    """
    for row in rows:
        label = row["label"]
        hours_path, table_path = hourly / f"hourly-{label}.npz", tables / f"table-{label}.npz"
        table = np.load(table_path)
        of_stretch = "rows" in table
        if form not in ((FORM, *OF_STRETCH) if of_stretch else (FORM, CONTROL)):
            read_on = "a turbine's own stretch" if of_stretch else "the farm's other turbines"
            raise SystemExit(f"{form} is no model of {read_on}")
        name = f"{form}_{int(table['length'])}" if of_stretch else form
        digest = hashlib.sha256(hours_path.read_bytes() + table_path.read_bytes()).hexdigest()
        wanted = Provenance(digest, name, *source, runtime=runtime)
        target = out / f"answers-{label}.npz"
        if target.exists():
            kept(target, wanted)
            continue
        started = time.monotonic()
        held = np.load(hours_path)
        if of_stretch:
            answers = stretch_answers(
                held["features"], held["targets"], table, len(held["conditions"]), fit
            )
            saved(target, wanted, answers=answers, starts=table["starts"])
        else:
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


def tabpfn_fit(weights: Path, device: str, estimators: int = ESTIMATORS) -> Fit:  # pragma: no cover
    """TabPFN v2's regressor, its mean answer, from weights kept on disk."""
    from tabpfn import TabPFNRegressor  # ty: ignore[unresolved-import]

    def fit(rows: Floats, values: Floats) -> Callable[[Floats], Floats]:
        model = TabPFNRegressor(
            model_path=str(weights / WEIGHTS),
            device=device,
            n_estimators=estimators,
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


def on_columns(fit: Fit, columns: Sequence[int]) -> Fit:
    """A model handed only some of the inputs, in fitting and in answering alike."""
    kept = list(columns)

    def narrowed(rows: Floats, values: Floats) -> Callable[[Floats], Floats]:
        answer = fit(rows[:, kept], values)
        return lambda new: answer(new[:, kept])

    return narrowed


def small_trees() -> Fit:  # pragma: no cover - needs XGBoost
    """The small trees fitted to a new turbine's own hours, one seed.

    Raises:
        SystemExit: Where torch is loaded, whose OpenMP the trees' must not meet.
    """
    if "torch" in sys.modules:
        raise SystemExit("torch is loaded: XGBoost's OpenMP must not share its process")
    from scripts.fleet_tree_answers import small_fit

    trees = small_fit()
    return lambda rows, values: trees(rows, values, 1)


def stretch_fit(model: str) -> Fit:
    """One of the cheaper models of a stretch, by its name; they run in the project's environment.

    Raises:
        ValueError: If the name is none of theirs.
    """
    from scripts.care_excerpts import OUTSIDE, POWER
    from scripts.care_normal_behaviour_scores import ridge_fit

    if model == "ridge-outside":
        return lambda rows, values: ridge_fit(rows, values, 0)
    if model == "ridge-unclipped":
        return lambda rows, values: ridge_fit(rows, values, 0, clipped=False)
    if model == "ridge-two":
        return on_columns(lambda rows, values: ridge_fit(rows, values, 0), (POWER, OUTSIDE))
    if model == "trees-small":
        return small_trees()  # pragma: no cover - needs XGBoost
    raise ValueError(f"{model} is no model of a stretch")


def runtime_of(weights: Path, device: str, estimators: int = ESTIMATORS) -> str:  # pragma: no cover
    """The library, the weights by the start of their digest, the device and the estimators."""
    from importlib.metadata import version

    held = hashlib.sha256((weights / WEIGHTS).read_bytes()).hexdigest()[:12]
    return f"tabpfn {version('tabpfn')} v2 {held} torch {version('torch')} {device} x{estimators}"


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
    runtime = arguments.model
    if arguments.model == FORM:
        if arguments.weights is None:
            raise SystemExit(f"{FORM} needs its --weights")
        fit = tabpfn_fit(arguments.weights, arguments.device, arguments.estimators)
        runtime = runtime_of(arguments.weights, arguments.device, arguments.estimators)
    else:
        fit = ridge if arguments.model == CONTROL else stretch_fit(arguments.model)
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
    answer.add_argument("--model", choices=(FORM, CONTROL, *OF_STRETCH), default=FORM)
    answer.add_argument("--weights", type=Path)
    for name in ("--hourly", "--tables", "--plan", "--out"):
        answer.add_argument(name, type=Path, required=True)
    answer.add_argument("--event", nargs=2, action="append", default=[])
    answer.add_argument("--trial", action="store_true", help="answer with tracked changes")
    answer.add_argument("--device", default="mps")
    answer.add_argument("--estimators", type=int, default=ESTIMATORS, help="the model's passes")
    arguments = parser.parse_args(argv)
    {"fetch": fetched, "answer": answered}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
