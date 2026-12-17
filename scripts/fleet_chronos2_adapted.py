r"""The published forecaster fine-tuned for a turbine or a farm read as new, and its answers.

``fit`` adapts Chronos-2 by low-rank adapters (``--mode full``: every weight) on the series
``fleet_adaptation.py`` builds: the target farm's other turbines (``--fold N --folds K``: the
fold's turbines are neither read nor answered by any other fit), with another farm's turbines
beside them (``--beside``), or other farms' turbines alone (``--other``, once a farm), with the
missions' hourly means beside them in a share of the series (``--missions``), or every turbine
loaded of the farm (``--whole``), answering the turbines ``--answers`` names, none of them
loaded: the farm's turbines kept from it, or another farm's. Farms read together
are drawn by their series alike, or each at a declared share of the draws (``--draws``). Every
series ends before ``--until``; a draw reads at most ``--context`` hours, by default the thirty
days of a span. ``series`` takes what ``fit`` takes and loads no model: it prints the record the
fit would write and a digest of the series it would read.
``answer`` hands each cell to the one fit of an arm that may answer it, in the normal-behaviour
form, on two rungs as ``fleet_chronos2_answers.py`` reads the zero-shot model. The cells are a
farm's (``--farm``), read as a new turbine's or a new farm's (``--as``): a fit on the farm's
other turbines answers the first, a fit that read nothing of the farm the second, and a fit of
a whole farm, which can be either, answers each only in its role:

- ``<arm>_nbm``: the 47 hours before, with the hour's operating conditions known;
- ``<arm>_nbm_own``: every hour since the start, up to the most the model reads.

The forecaster and its adapters are not dependencies of this package, so this runs in its own
environment and reads nothing of it:

    uv run --isolated --no-project --python 3.12 --with PIN... \\
        python -I scripts/fleet_chronos2_adapted.py fit --farm F \\
        --hourly DIR (--fold N --folds K [--beside NAME DIR] | --other NAME DIR... \\
        | --whole --answers TURBINE...) \\
        [--draws NAME=1/2 NAME=1/2] [--missions DIR --share 0.5] \\
        --until 2020-01-01 --arm ARM --out FITS/NAME [--rank 8 --steps 2000 ...]
    uv run ... scripts/fleet_chronos2_adapted.py answer --hourly DIR --farm F \\
        --as new-turbine|new-farm --cells DIR/answers-<label>.csv --fits FITS/NAME... \\
        --out DIR/<arm>-<label>.csv

``PIN...`` is ``--with`` each package ``forecaster_pins.py`` names, torch's included: under any
other version ``fit`` refuses.

``fit`` writes the adapters under ``FITS/NAME/checkpoint`` and ``fit.json``, the record of what
it read; with ``--save-every N`` also every N steps (``checkpoint-<step>``), which under
``--schedule constant`` are the fits of fewer steps, read by ``answer --checkpoint``. ``answer``
writes one row per cell: window, axis, channel and each rung's median.

It trains as the library's own ``fit`` does (``fleet_chronos2_fit.py``). A fit of low-rank
adapters kept on the way keeps each of those checkpoints whole and marks it, and run again where
such a point lies — anywhere a run lays it back — goes on from the latest instead of from the
start (``fleet_chronos2_resume.py`` says when it may); ``segments.jsonl`` records each start
and end.
"""

import argparse
import faulthandler
import json
import math
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import date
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
    ROLES,
    SPAN,
    FitRecord,
    Series,
    TrainingSet,
    digest,
    misplaced,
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
from scripts.fleet_chronos2_resume import decided, noted, resumable, stale  # noqa: E402
from scripts.fleet_held_out import SIDECAR, HeldUnreadError  # noqa: E402
from scripts.fleet_hours import (  # noqa: E402
    another_farm,
    farm_of,
    loaded_farm,
    parsed_axis,
)

RUNGS = {NBM: "_nbm", NBM_OWN: "_nbm_own"}
# The library's own choice of adapted modules: every attention projection and the output layer.
ADAPTED = (
    "self_attention.q",
    "self_attention.k",
    "self_attention.v",
    "self_attention.o",
    "output_patch_embedding.output_layer",
)


def read_before(directory: Path) -> Path:
    """A directory of series a fit reads beside its farms, which holds nothing opened.

    Its loader reads every file it is named, with no word to the door.

    Raises:
        HeldUnreadError: If the directory holds values opened for the one reading.
    """
    if (directory / SIDECAR).exists():
        raise HeldUnreadError(f"{directory} holds values opened for a reading: no fit reads them")
    return directory


def farm_answered(hourly: Path, named: str) -> str:
    """The farm whose cells are answered: the one named, whose turbines the hourly means hold.

    A fit's role is judged by the farm named; were the hours another farm's, a fit that read
    that farm could answer it as a farm new to it.

    Raises:
        ValueError: If the hourly means are not of one farm, or of another than the one named.
    """
    held = farm_of(hourly)
    if held != named:
        raise ValueError(f"{hourly} holds {held}'s turbines, not {named}'s")
    return held


def assigned(
    records: Sequence[FitRecord], cells: Sequence[Key], farm: str, role: str
) -> dict[str, list[Key]]:
    """Each fit's cells: the one fit of the arm that answers a cell's turbine.

    The cells are ``farm``'s, read as ``role`` says: a new turbine's, or a new farm's.

    Raises:
        ValueError: If the fits belong to more than one arm, no fit or two answer a turbine,
            a fit is none for the farm in that role, or a fit may not answer its cells.
    """
    arms = {r.arm for r in records}
    if len(arms) != 1:
        raise ValueError(f"the fits belong to {sorted(arms)}, not to one arm")
    astray = [why for r in records for why in misplaced(r, farm, role)]
    if astray:
        raise ValueError("; ".join(astray))
    out: dict[str, list[Key]] = {r.name: [] for r in records}
    for key in cells:
        turbine = parsed_axis(key[1])[0]
        owners = [r.name for r in records if turbine in r.answers]
        if len(owners) != 1:
            raise ValueError(f"{len(owners)} fits answer turbine {turbine}")
        out[owners[0]].append(key)
    reasons = [why for r in records for why in refused(r, out[r.name], farm)]
    if reasons:
        raise ValueError("; ".join(reasons))
    return out


def named_as(records: Sequence[FitRecord], checkpoint: str, named: str | None) -> str:
    """The answers' name: the fits' arm, or ``named``; adapters kept on the way bear ``named``.

    Raises:
        ValueError: If adapters kept on the way are read without a name of their own, or from
            a fit whose rate was not constant, where they are no fit of fewer steps.
    """
    if checkpoint != "checkpoint" and (not named or any(r.schedule != "constant" for r in records)):
        raise ValueError("adapters kept on the way are read under a constant rate and a name")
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


def logging_every(steps: int, every: int | None) -> int:
    """The steps between two logged losses: a twentieth of the fit, as many as divide ``every``.

    A fit gone on from a kept point logs its first loss over the steps since that point; where
    the points fall on logged steps, each logged loss covers what the uninterrupted fit's does.
    """
    twentieth = max(steps // 20, 1)
    return math.gcd(twentieth, every) if every else twentieth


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
    import chronos  # ty: ignore[unresolved-import]
    import torch  # type: ignore[import-not-found,unused-ignore]

    import scripts.fleet_chronos2_fit as driver

    refusal = driver.refused(arguments.device)
    if refusal is not None:
        raise SystemExit(refusal)
    record, trained = read_for(arguments)
    arguments.out.mkdir(parents=True, exist_ok=True)
    try:
        if record.ended_in(arguments.out):
            print(f"{record.name} is fitted already")
            return
    except ValueError as error:
        raise SystemExit(str(error)) from error
    # Written before training, so that adapters kept on the way are never without their record.
    record.write(arguments.out)
    here = driver.computer_of(arguments.device)
    unkept = resumable(
        mode=arguments.mode,
        save_every=arguments.save_every or 0,
        loader_workers=arguments.loader_workers,
        device=arguments.device,
    )
    decision = decided(
        arguments.out, steps=arguments.steps, computer=here, unkept=unkept, afresh=arguments.afresh
    )
    if decision.how == "refuse":
        raise SystemExit(f"{record.name}: {decision.why}")
    # Afresh, every checkpoint an earlier start left goes; going on, those past the point.
    for left in stale(arguments.out, decision.step):
        shutil.rmtree(left)
    lineage = decision.lineage or uuid.uuid4().hex
    print(
        f"{record.name}: {trained.turbine_series} series of {trained.turbines}, "
        f"{trained.mission_series} of {list(record.missions)}; {decision.how}: {decision.why}"
    )
    noted(arguments.out, lineage=lineage, began=decision.step, card=here.card, how=decision.how)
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
    trained_for = driver.fitted(
        pipeline,
        prepared(trained.series),
        lora=adapters,
        context=arguments.context,
        learning_rate=arguments.learning_rate,
        steps=arguments.steps,
        batch=arguments.batch,
        out=arguments.out,
        # A draw reads at least the context of a cell on its first days.
        min_past=CONTEXT,
        extra={
            "logging_steps": logging_every(arguments.steps, arguments.save_every),
            "lr_scheduler_type": arguments.schedule,
            **saving(arguments.save_every),
            **speeding(arguments.compile, arguments.loader_workers),
        },
        decision=decision,
        marking=None if unkept is not None else driver.Marking(arguments.out, lineage, here),
        seed=arguments.seed,
    )
    noted(arguments.out, lineage=lineage, ended=arguments.steps, seconds=round(trained_for))
    FitRecord.end(arguments.out, time.monotonic() - started)
    print(f"{record.name} fitted in {time.monotonic() - started:.0f} s from step {decision.step}")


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
            whole=arguments.whole,
            answers=arguments.answers or (),
        )
        farms = {} if others else {arguments.farm: target}
        for name, directory in (*others, *filter(None, [arguments.beside])):
            farms[name] = another_farm(Path(directory), arguments.hourly)
        missions = {m: load(read_before(arguments.missions), m) for m in arguments.mission_names}
        draws = shares_of(arguments.draws or ())
        trained = training_series(
            farms,
            left_out=left_out,
            until=until,
            missions=missions or None,
            share=arguments.share,
            seed=arguments.seed,
            draws=draws or None,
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
        seeded_start=True,
    )
    return record, trained


def series(arguments: argparse.Namespace) -> None:
    """Print the record a fit would write and the digest of the series it would read."""
    record, trained = read_for(arguments)
    print(json.dumps(asdict(record), indent=2))
    print(f"series {len(trained.series)} digest {digest(trained.series)}")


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
    try:
        farm = farm_answered(arguments.hourly, arguments.farm)
        by_fit = assigned(records, cells, farm, arguments.role)
        arm = named_as(records, arguments.checkpoint, arguments.named)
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
            "--whole", action="store_true", help="read every turbine loaded, and answer --answers"
        )
        asked.add_argument(
            "--answers", nargs="+", metavar="TURBINE", help="the turbines answered, none loaded"
        )
        asked.add_argument(
            "--draws", nargs="+", metavar="FARM=SHARE", help="each farm's share of the draws"
        )
        asked.add_argument("--missions", type=Path, help="the missions' hourly means")
        asked.add_argument(
            "--mission-names", nargs="*", default=[], help="e.g. ESA-Mission1 ESA-Mission2"
        )
        asked.add_argument("--share", type=float, default=0.5, help="the missions' series")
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
    fitting.add_argument(
        "--afresh",
        action="store_true",
        help="start from the first step whatever points lie in --out, as none can be gone on from",
    )
    answering = commands.add_parser("answer")
    answering.add_argument("--hourly", type=Path, required=True)
    answering.add_argument("--farm", required=True, help="the farm whose cells are answered")
    answering.add_argument(
        "--as",
        dest="role",
        choices=ROLES,
        required=True,
        help="how the cells are read: by a fit on the farm's other turbines, or on other farms",
    )
    answering.add_argument("--cells", type=Path, required=True, help="fleet_cold_start_cells's")
    answering.add_argument("--fits", type=Path, nargs="+", required=True)
    answering.add_argument("--batch", type=int, default=32, help="windows handed at once")
    answering.add_argument("--checkpoint", default="checkpoint", help="e.g. checkpoint-500")
    answering.add_argument("--named", help="the answers' name instead of the fits' arm")
    answering.add_argument("--out", type=Path, required=True)
    for command in (fitting, answering):
        command.add_argument("--device", default="mps")
    arguments = parser.parse_args(argv)
    {"fit": fit, "series": series, "answer": answer}[arguments.command](arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
