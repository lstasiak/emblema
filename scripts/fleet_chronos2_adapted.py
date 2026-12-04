r"""The published forecaster fine-tuned for a turbine or a farm read as new, and its answers.

``fit`` adapts Chronos-2 by low-rank adapters (``--mode full``: every weight) on the series
``fleet_adaptation.py`` builds: the target farm's other turbines (``--fold N --folds K``: the
fold's turbines are neither read nor answered by any other fit), with another farm's turbines
beside them (``--beside``), or other farms' turbines alone (``--other``, once a farm), with the
missions' hourly means beside them in a share of the series (``--missions``), or synthetic
systems on the conditions of the spans read at a share of the draws (``--synthetic``,
``fleet_synthetic_systems.py``). Farms read together
are drawn by their series alike, or each at a declared share of the draws (``--draws``). Every
series ends before ``--until``; a draw reads at most ``--context`` hours, by default the thirty
days of a span. ``series`` takes what ``fit`` takes and loads no model: it prints the record the
fit would write and a digest of the series it would read.
``answer`` hands each cell to the one fit of an arm that may answer it, in the normal-behaviour
form, on two rungs as ``fleet_chronos2_answers.py`` reads the zero-shot model:

- ``<arm>_nbm``: the 47 hours before, with the hour's operating conditions known;
- ``<arm>_nbm_own``: every hour since the start, up to the most the model reads.

With ``--held`` the forecast hour's conditions are the last hour's, a probe of how far the
answers follow the hour's change; such answers bear a name of their own (``--named``).

The forecaster and its adapters are not dependencies of this package, so this runs in its own
environment and reads nothing of it:

    uv run --isolated --no-project --python 3.12 --with chronos-forecasting==2.3.2 \\
        --with peft==0.18.1 python -I scripts/fleet_chronos2_adapted.py fit --farm F \\
        --hourly DIR (--fold N --folds K [--beside NAME DIR] | --other NAME DIR...) \\
        [--draws NAME=1/2 NAME=1/2] [--missions DIR --share 0.5] \\
        [--synthetic physics --synthetic-share 1/8 --real-repeats 16 --network-models JSON] \\
        --until 2020-01-01 --arm ARM --out FITS/NAME [--rank 8 --steps 2000 ...]
    uv run ... scripts/fleet_chronos2_adapted.py answer --hourly DIR \\
        --cells DIR/answers-<label>.csv --fits FITS/NAME... --out DIR/<arm>-<label>.csv

``fit`` writes the adapters under ``FITS/NAME/checkpoint`` and ``fit.json``, the record of what
it read; with ``--save-every N`` also every N steps (``checkpoint-<step>``), which under
``--schedule constant`` are the fits of fewer steps, read by ``answer --checkpoint``. ``answer``
writes one row per cell: window, axis, channel and each rung's median.
"""

import argparse
import faulthandler
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run in the forecaster's own environment: only the sibling scripts are reached from the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.chronos2_answers import median_index  # noqa: E402
from scripts.chronos2_ladder import (  # noqa: E402
    CONTEXT,
    Input,
    Key,
    Predict,
    load,
    read_cells,
    write,
)
from scripts.fleet_adaptation import (  # noqa: E402
    SPAN,
    FitRecord,
    Series,
    Synthetic,
    TrainingSet,
    digest,
    refused,
    scope_of,
    shares_of,
    training_series,
)
from scripts.fleet_chronos2_answers import (  # noqa: E402
    NBM,
    NBM_OWN,
    STARTUP_SECONDS,
    answered,
)
from scripts.fleet_hours import (  # noqa: E402
    another_farm,
    loaded_farm,
    parsed_axis,
)
from scripts.fleet_synthetic_systems import RESPONSES, file_digest, read_models  # noqa: E402

RUNGS = {NBM: "_nbm", NBM_OWN: "_nbm_own"}
# The library's own choice of adapted modules: every attention projection and the output layer.
ADAPTED = (
    "self_attention.q",
    "self_attention.k",
    "self_attention.v",
    "self_attention.o",
    "output_patch_embedding.output_layer",
)


def assigned(records: Sequence[FitRecord], cells: Sequence[Key]) -> dict[str, list[Key]]:
    """Each fit's cells: the one fit of the arm that answers a cell's turbine.

    Raises:
        ValueError: If the fits belong to more than one arm, no fit or two answer a turbine,
            or a fit may not answer its cells.
    """
    arms = {r.arm for r in records}
    if len(arms) != 1:
        raise ValueError(f"the fits belong to {sorted(arms)}, not to one arm")
    out: dict[str, list[Key]] = {r.name: [] for r in records}
    for key in cells:
        turbine = parsed_axis(key[1])[0]
        owners = [r.name for r in records if turbine in r.answers]
        if len(owners) != 1:
            raise ValueError(f"{len(owners)} fits answer turbine {turbine}")
        out[owners[0]].append(key)
    reasons = [why for r in records for why in refused(r, out[r.name])]
    if reasons:
        raise ValueError("; ".join(reasons))
    return out


def named_as(
    records: Sequence[FitRecord], checkpoint: str, named: str | None, *, held: bool = False
) -> str:
    """The answers' name: the fits' arm, or ``named``.

    Adapters kept on the way, and answers read with the last hour's conditions handed
    (``held``), bear ``named``.

    Raises:
        ValueError: If adapters kept on the way are read without a name of their own, or from
            a fit whose rate was not constant, where they are no fit of fewer steps; or if
            held answers bear no name of their own.
    """
    if checkpoint != "checkpoint" and (not named or any(r.schedule != "constant" for r in records)):
        raise ValueError("adapters kept on the way are read under a constant rate and a name")
    if held and not named:
        raise ValueError("answers read with the last hour's conditions are read under a name")
    return named or records[0].arm


def prepared(series: Sequence[Series]) -> list[Any]:  # pragma: no cover - needs the model
    """Each series in the library's prepared form, one at a time.

    The library refuses a list of series whose targets or covariates differ — a turbine's
    seventeen temperatures with its conditions beside a mission's channels alone — but trains on
    prepared series of any shape, each a group of its own; a series handed again is prepared once.
    """
    import chronos.chronos2.preprocess as preprocess  # type: ignore[import-not-found,unused-ignore]  # ty: ignore[unresolved-import]

    done: dict[int, Any] = {}
    out = []
    for one in series:
        if id(one) not in done:
            (done[id(one)],) = preprocess.from_list_of_dicts([one], prediction_length=1)
        out.append(done[id(one)])
    return out


def saving(every: int | None) -> dict[str, object]:
    """The trainer's settings that keep the adapters every ``every`` steps, or none.

    Under a constant rate, the adapters kept on the way are the fits of fewer steps, so one run
    reads the dose of steps.
    """
    if not every:
        return {}
    return {"save_strategy": "steps", "save_steps": every, "save_total_limit": None}


def speeding(compiled: bool, workers: int) -> dict[str, object]:
    """The trainer's settings that run the same fit faster on a card, or none.

    Raises:
        ValueError: If ``workers`` is negative.
    """
    if workers < 0:
        raise ValueError(f"{workers} loader workers")
    return {
        **({"torch_compile": True} if compiled else {}),
        **({"dataloader_num_workers": workers} if workers else {}),
    }


def said(name: str) -> Callable[[str], None]:
    def say(text: str) -> None:
        print(f"{name} {text}", file=sys.stderr, flush=True)

    return say


def predicting(pipeline: Any, cap: int) -> Predict:  # pragma: no cover - needs the model
    """The pipeline's answers for a batch of inputs, one hour ahead from up to ``cap`` hours."""

    def predict(batch: Sequence[Input]) -> list[NDArray[np.float32]]:
        outputs = pipeline.predict(list(batch), prediction_length=1, context_length=cap)
        return [t.cpu().numpy() for t in outputs]

    return predict


def fit(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    import chronos  # type: ignore[import-not-found,unused-ignore]  # ty: ignore[unresolved-import]
    import torch  # type: ignore[import-not-found,unused-ignore]

    if arguments.mode == "lora":
        try:
            import peft  # type: ignore[import-not-found,unused-ignore]  # ty: ignore[unresolved-import]  # noqa: F401
        except ImportError as error:
            # Without it the library falls back to tuning every weight, with a warning only.
            raise SystemExit("peft is not installed: the fit would tune every weight") from error

    record, trained = read_for(arguments)
    arguments.out.mkdir(parents=True, exist_ok=True)
    if (arguments.out / "fit.json").exists():
        if FitRecord.read(arguments.out) != record:
            raise SystemExit(f"{arguments.out} holds another fit")
        if (arguments.out / "checkpoint").exists():
            print(f"{record.name} is fitted already")
            return
    # Written before training, so that adapters kept on the way are never without their record.
    record.write(arguments.out)
    print(
        f"{record.name}: {trained.turbine_series} series of {trained.turbines}, "
        f"{trained.mission_series} of {list(record.missions)}"
    )
    started = time.monotonic()
    faulthandler.dump_traceback_later(STARTUP_SECONDS, exit=True)
    pipeline = chronos.Chronos2Pipeline.from_pretrained(
        arguments.model, device_map=arguments.device, dtype=torch.float32
    )
    faulthandler.cancel_dump_traceback_later()
    adapters = (
        {"r": arguments.rank, "lora_alpha": 2 * arguments.rank, "target_modules": list(ADAPTED)}
        if arguments.mode == "lora"
        else None
    )
    pipeline.fit(
        prepared(trained.series),
        prediction_length=1,
        finetune_mode=arguments.mode,
        lora_config=adapters,
        context_length=arguments.context,
        learning_rate=arguments.learning_rate,
        num_steps=arguments.steps,
        batch_size=arguments.batch,
        output_dir=arguments.out,
        # A draw reads at least the context of a cell on its first days.
        min_past=CONTEXT,
        finetuned_ckpt_name="checkpoint",
        seed=arguments.seed,
        data_seed=arguments.seed,
        optim="adamw_torch_fused",
        logging_steps=max(arguments.steps // 20, 1),
        lr_scheduler_type=arguments.schedule,
        **saving(arguments.save_every),
        **speeding(arguments.compile, arguments.loader_workers),
    )
    print(f"{record.name} fitted in {time.monotonic() - started:.0f} s")


def read_for(arguments: argparse.Namespace) -> tuple[FitRecord, TrainingSet]:
    """The record a fit asked for would write and the series it would read, with no model.

    Raises:
        SystemExit: If the fit asked for is none the series can be built for.
    """
    if bool(arguments.mission_names) != bool(arguments.missions):
        raise SystemExit("missions are named with their directory")
    target = loaded_farm(arguments.hourly)
    until = date.fromisoformat(arguments.until)
    others = arguments.other or []
    try:
        answers, left_out = scope_of(
            arguments.farm,
            [t.name for t in target],
            fold=arguments.fold,
            of=arguments.folds,
            others=[name for name, _ in others],
            beside=arguments.beside[0] if arguments.beside else None,
            missions=bool(arguments.missions),
        )
        farms = {} if others else {arguments.farm: target}
        for name, directory in (*others, *filter(None, [arguments.beside])):
            farms[name] = another_farm(Path(directory), arguments.hourly)
        missions = {m: load(arguments.missions, m) for m in arguments.mission_names}
        draws = shares_of(arguments.draws or ())
        synthetic = synthetic_of(arguments)
        trained = training_series(
            farms,
            left_out=left_out,
            until=until,
            missions=missions or None,
            share=arguments.share,
            seed=arguments.seed,
            draws=draws or None,
            synthetic=synthetic,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    record = FitRecord(
        name=arguments.out.name,
        arm=arguments.arm,
        farm=arguments.farm,
        answers=answers,
        turbines=trained.turbines,
        missions=tuple(missions),
        share=arguments.share if missions else 0.0,
        turbine_series=trained.turbine_series,
        mission_series=trained.mission_series,
        until=until.isoformat(),
        model=arguments.model,
        mode=arguments.mode,
        rank=arguments.rank if arguments.mode == "lora" else 0,
        steps=arguments.steps,
        learning_rate=arguments.learning_rate,
        schedule=arguments.schedule,
        context=arguments.context,
        batch=arguments.batch,
        save_every=arguments.save_every or 0,
        seed=arguments.seed,
        compiled=arguments.compile,
        loader_workers=arguments.loader_workers,
        draws=tuple((farm, str(share)) for farm, share in sorted(draws.items())),
        repeats=trained.repeats,
        farm_series=trained.farm_series if draws else (),
        synthetic=synthetic.response if synthetic else "",
        synthetic_share=str(synthetic.share) if synthetic else "",
        synthetic_series=trained.synthetic_series,
        real_repeats=synthetic.repeats if synthetic else 0,
        models_digest=file_digest(arguments.network_models) if arguments.network_models else "",
        real_digest=digest(trained.real),
    )
    return record, trained


def synthetic_of(arguments: argparse.Namespace) -> Synthetic | None:
    """The synthetic systems asked for, or None.

    Raises:
        ValueError: If their share, repeats or network's fits are asked without a response, the
            physics without the network's fits, or the share is not a fraction.
    """
    if not arguments.synthetic:
        if arguments.synthetic_share or arguments.real_repeats or arguments.network_models:
            raise ValueError("a share, repeats or the models are given with --synthetic")
        return None
    if arguments.synthetic == "physics" and not arguments.network_models:
        raise ValueError("the physics randomises the models of --network-models")
    if arguments.synthetic == "generic" and arguments.network_models:
        raise ValueError("the generic systems read no models")
    try:
        share = Fraction(arguments.synthetic_share or "")
    except (ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{arguments.synthetic_share!r} is no share") from error
    models = tuple(read_models(arguments.network_models)) if arguments.network_models else ()
    return Synthetic(arguments.synthetic, share, arguments.real_repeats or 1, models)


def series(arguments: argparse.Namespace) -> None:
    """Print the record a fit would write and the digest of the series it would read."""
    record, trained = read_for(arguments)
    print(json.dumps(asdict(record), indent=2))
    print(f"series {len(trained.series)} digest {digest(trained.series)}")
    print(f"real {len(trained.real)} digest {record.real_digest}")


def answer(arguments: argparse.Namespace) -> None:  # pragma: no cover - needs the model
    import chronos  # type: ignore[import-not-found,unused-ignore]  # ty: ignore[unresolved-import]
    import torch  # type: ignore[import-not-found,unused-ignore]

    try:
        records = [FitRecord.read(d) for d in arguments.fits]
    except ValueError as error:
        raise SystemExit(str(error)) from error
    turbines = loaded_farm(arguments.hourly)
    cells = read_cells(arguments.cells)
    farms = {r.farm for r in records}
    if len(farms) != 1:
        raise SystemExit(f"the fits answer {sorted(farms)}, not one farm")
    by_fit = assigned(records, cells)
    try:
        arm = named_as(records, arguments.checkpoint, arguments.named, held=arguments.held)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    out: dict[str, dict[Key, float]] = {arm + suffix: {} for suffix in RUNGS.values()}
    started = time.monotonic()
    for record, directory in zip(records, arguments.fits, strict=True):
        mine = by_fit[record.name]
        if not mine:
            continue
        faulthandler.dump_traceback_later(STARTUP_SECONDS, exit=True)
        pipeline = chronos.Chronos2Pipeline.from_pretrained(
            str(directory / arguments.checkpoint), device_map=arguments.device, dtype=torch.float32
        )
        faulthandler.cancel_dump_traceback_later()
        cap = int(pipeline.model_context_length)

        given = answered(
            mine,
            turbines,
            predicting(pipeline, cap),
            median_index(pipeline.quantiles),
            cap=cap,
            batch=arguments.batch,
            rungs=tuple(RUNGS),
            held=arguments.held,
            say=said(record.name),
        )
        for rung, suffix in RUNGS.items():
            out[arm + suffix].update(given[rung])
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    write(arguments.out, cells, out, tuple(out))
    print(
        f"{len(cells)} cells answered by {len(records)} fits in {time.monotonic() - started:.0f} s"
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - needs the model
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fitting, reading = commands.add_parser("fit"), commands.add_parser("series")
    for asked in (fitting, reading):
        asked.add_argument("--farm", required=True, help="the farm whose cells the fit answers")
        asked.add_argument("--hourly", type=Path, required=True, help="that farm's hourly means")
        asked.add_argument("--fold", type=int)
        asked.add_argument("--folds", type=int)
        asked.add_argument(
            "--other",
            nargs=2,
            action="append",
            metavar=("FARM", "DIR"),
            help="read it instead; once for each farm read",
        )
        asked.add_argument("--beside", nargs=2, metavar=("FARM", "DIR"), help="read it as well")
        asked.add_argument(
            "--draws", nargs="+", metavar="FARM=SHARE", help="each farm's share of the draws"
        )
        asked.add_argument("--missions", type=Path, help="the missions' hourly means")
        asked.add_argument(
            "--mission-names", nargs="*", default=[], help="e.g. ESA-Mission1 ESA-Mission2"
        )
        asked.add_argument("--share", type=float, default=0.5, help="the missions' series")
        asked.add_argument("--synthetic", choices=RESPONSES, help="synthetic systems beside")
        asked.add_argument("--synthetic-share", help="their share of the draws, e.g. 1/8")
        asked.add_argument("--real-repeats", type=int, help="times the real series are handed")
        asked.add_argument(
            "--network-models", type=Path, help="thermal_network_audit's models of the farm"
        )
        asked.add_argument("--until", required=True, help="the first day not read")
        asked.add_argument("--arm", required=True)
        asked.add_argument("--mode", choices=("lora", "full"), default="lora")
        asked.add_argument("--rank", type=int, default=8, help="the adapters', under lora")
        asked.add_argument("--steps", type=int, default=2000)
        asked.add_argument("--learning-rate", type=float, default=1e-5)
        asked.add_argument("--context", type=int, default=SPAN, help="hours a draw reads at most")
        asked.add_argument(
            "--batch", type=int, default=128, help="rows per step: a series' targets and covariates"
        )
        asked.add_argument("--seed", type=int, default=1)
        asked.add_argument("--schedule", choices=("linear", "constant"), default="linear")
        asked.add_argument("--save-every", type=int, help="keep the adapters every N steps")
        asked.add_argument("--compile", action="store_true", help="compile the model for the card")
        asked.add_argument(
            "--loader-workers", type=int, default=0, help="processes drawing the batches"
        )
        asked.add_argument("--out", type=Path, required=True)
        asked.add_argument("--model", default="amazon/chronos-2")
    answering = commands.add_parser("answer")
    answering.add_argument("--hourly", type=Path, required=True)
    answering.add_argument("--cells", type=Path, required=True, help="fleet_cold_start_cells's")
    answering.add_argument("--fits", type=Path, nargs="+", required=True)
    answering.add_argument("--batch", type=int, default=32, help="windows handed at once")
    answering.add_argument("--checkpoint", default="checkpoint", help="e.g. checkpoint-500")
    answering.add_argument("--named", help="the answers' name instead of the fits' arm")
    answering.add_argument(
        "--held", action="store_true", help="the last hour's conditions in the forecast hour's"
    )
    answering.add_argument("--out", type=Path, required=True)
    for command in (fitting, answering):
        command.add_argument("--device", default="mps")
    arguments = parser.parse_args(argv)
    {"fit": fit, "series": series, "answer": answer}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
