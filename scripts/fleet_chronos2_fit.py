"""Chronos-2 fine-tuned as its library's ``fit`` fine-tunes it, and gone on from a point it kept.

``chronos-forecasting`` 2.3.2's ``Chronos2Pipeline.fit`` builds its trainer and trains it in one
call that takes no point to go on from. ``fitted`` builds the same, in the same order — the model
copied and wrapped in its adapters, the library's dataset, the library's training arguments with
the fit's own over them, the library's trainer — and trains it from the point a fit kept, if
any; then it writes the fit's end as the library writes it. Its training arguments repeat the
library's, so it runs only under the packages it repeats (``forecaster_pins``);
``data/report/l66/parity.py`` checks under them that it trains what ``fit`` trains, to the bit
on the processor.

Three things are added. Every generator is seeded before the model is copied, so that the
adapters' start is drawn from the fit's seed: the library draws it before its trainer seeds
anything, from whatever state the process left, so that no fit was repeatable. A fit that keeps
points keeps the whole state in each checkpoint and marks it last (``adaptation_kept``). A fit
going on from a point restores the trainer's generators there and replays no batch — the
library's batches are drawn by numpy's global generator alone, which the trainer restores — and,
at its first step, restores the processor's torch generator once more: the data loader's
iterator, made after the trainer's restore, draws its seed from it, which the uninterrupted fit
did before its first step. Nothing else: the library sets TF32 back after training, which
changes nothing a fit writes, and is not repeated.

Run only in the forecaster's own environment (``fleet_chronos2_adapted.py``'s ``fit``).
"""

import math
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from typing import Any

import chronos  # ty: ignore[unresolved-import]
import chronos.chronos2.dataset as forecaster_data  # ty: ignore[unresolved-import]
import chronos.chronos2.trainer as forecaster_trainer  # ty: ignore[unresolved-import]
import peft  # ty: ignore[unresolved-import]
import torch
import transformers  # ty: ignore[unresolved-import]
import transformers.trainer_pt_utils  # ty: ignore[unresolved-import]

from scripts.adaptation_kept import Mark, marks
from scripts.fleet_chronos2_resume import SEGMENTS, Computer, Decision
from scripts.forecaster_pins import pinned

# The fit's record, which travels with its points as its segments do.
RECORD = "fit.json"
# Every fit here forecasts one hour ahead.
PREDICTION = 1
# A fit that keeps points: each checkpoint whole, and no batch replayed going on from one.
KEPT = {"save_only_model": False, "ignore_data_skip": True}


def installed() -> dict[str, str]:
    """Each pinned package's installed version, torch's without its build."""
    return {name: version(name).split("+")[0] for name in pinned()}


def refused(device: str) -> str | None:
    """Why this environment cannot run the library's fit as repeated here, or nothing."""
    if installed() != pinned():
        return f"installed {installed()}, written for {pinned()}"
    if device.startswith("cuda") and torch.cuda.device_count() > 1:
        # The library trains on one card by overriding the trainer; here the machine shows one.
        return "more than one card visible: show the fit one (CUDA_VISIBLE_DEVICES)"
    return None


def computer_of(device: str) -> Computer:
    """How this machine computes the fit, as the library decides its precision."""
    kind = device.split(":")[0]
    if kind == "cuda":
        major, minor = torch.cuda.get_device_capability()
        return Computer(
            device="cuda",
            card=torch.cuda.get_device_name(),
            capability=f"{major}.{minor}",
            precision="bf16+tf32" if major >= 8 else "fp32",
            packages=installed(),
        )
    return Computer(device=kind, card=kind, capability="", precision="fp32", packages=installed())


def library_arguments(
    *, out: Path, batch: int, learning_rate: float, steps: int, use_cpu: bool, has_sm80: bool
) -> dict[str, object]:
    """The training arguments 2.3.2's ``fit`` passes before its caller's, without validation."""
    return {
        "output_dir": str(out),
        "per_device_train_batch_size": batch,
        "per_device_eval_batch_size": batch,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "linear",
        # The library asks transformers 5 so; 4 took a ratio. Only the pinned 5 runs here.
        "warmup_steps": 0,
        "optim": "adamw_torch_fused",
        "logging_strategy": "steps",
        "logging_steps": 100,
        "disable_tqdm": False,
        "report_to": "none",
        "max_steps": steps,
        "gradient_accumulation_steps": 1,
        "dataloader_num_workers": 0,
        "tf32": has_sm80 and not use_cpu,
        "bf16": has_sm80 and not use_cpu,
        "save_only_model": True,
        "prediction_loss_only": True,
        "save_total_limit": 1,
        "save_strategy": "no",
        "save_steps": None,
        "eval_strategy": "no",
        "eval_steps": None,
        "load_best_model_at_end": False,
        "metric_for_best_model": None,
        "use_cpu": use_cpu,
    }


class Marking(transformers.TrainerCallback):  # type: ignore[misc]
    """Marks each checkpoint the trainer saved, once it is whole, as a point to go on from."""

    def __init__(self, out: Path, lineage: str, computer: Computer) -> None:
        self._out = out
        self._lineage = lineage
        self._computer = computer

    # Any: the trainer's own objects, which the library leaves untyped.
    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        step = int(state.global_step)
        point = self._out / f"checkpoint-{step}"
        found, _ = marks(self._out)
        earlier = sorted(
            (m.step for m in found if m.lineage == self._lineage and m.step < step),
        )
        Mark(
            lineage=self._lineage,
            step=step,
            keep=(RECORD, SEGMENTS, point.name),
            needs=(RECORD, SEGMENTS, *(f"checkpoint-{s}" for s in earlier), point.name),
            machine=self._computer.as_mark(),
        ).write(point)


class Realigned(transformers.TrainerCallback):  # type: ignore[misc]
    """At the first step gone on from a point, the processor's torch generator as it was there."""

    def __init__(self, point: Path) -> None:
        self._point = point
        self._due = True

    # Any: the trainer's own objects, which the library leaves untyped.
    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self._due:
            # Loaded as the trainer loads it: numpy's state beside torch's needs its types allowed.
            with transformers.trainer_pt_utils.safe_globals():
                held = torch.load(self._point / "rng_state.pth", weights_only=True)
            torch.random.set_rng_state(held["cpu"])
            self._due = False


def fitted(
    pipeline: Any,  # Any: the library's pipeline
    inputs: Sequence[Any],
    *,
    lora: Mapping[str, object] | None,
    context: int,
    learning_rate: float,
    steps: int,
    batch: int,
    out: Path,
    min_past: int,
    extra: Mapping[str, object],
    decision: Decision,
    marking: Marking | None,
    seed: int,
) -> float:
    """Fine-tune as the library's ``fit`` does, from the point decided, and write the end.

    ``seed`` seeds every generator before the model is copied, and the trainer with it again, as
    before; ``extra`` holds the fit's other training arguments. With ``marking`` the fit keeps
    its points (``KEPT``).

    Returns the seconds spent training, none where only the end was left to write.
    """
    transformers.set_seed(seed)
    config = deepcopy(pipeline.model.config)
    model = chronos.Chronos2Model(config).to(pipeline.model.device)
    model.load_state_dict(pipeline.model.state_dict())
    if lora is not None:
        model = peft.get_peft_model(model, peft.LoraConfig(**lora))
    dataset = forecaster_data.Chronos2Dataset(
        inputs=inputs,
        context_length=context,
        prediction_length=PREDICTION,
        batch_size=batch,
        output_patch_size=pipeline.model_output_patch_size,
        min_past=min_past,
        mode=forecaster_data.DatasetMode.TRAIN,
    )
    use_cpu = str(pipeline.model.device) == "cpu"
    has_sm80 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    asked = {
        **library_arguments(
            out=out,
            batch=batch,
            learning_rate=learning_rate,
            steps=steps,
            use_cpu=use_cpu,
            has_sm80=has_sm80,
        ),
        **extra,
        "seed": seed,
        "data_seed": seed,
        **(KEPT if marking is not None else {}),
    }
    began = time.monotonic()
    point = decision.point
    if decision.how == "finish" and point is not None:
        # As the trainer loads a point it goes on from: the adapters' configuration says they
        # were trained, as the uninterrupted fit's does.
        model.load_adapter(str(point), model.active_adapter, is_trainable=True)
    else:
        callbacks: list[Any] = [c for c in (marking,) if c is not None]
        if point is not None:
            callbacks.append(Realigned(point))
        trainer = forecaster_trainer.Chronos2Trainer(
            model=model,
            args=transformers.TrainingArguments(**asked),
            train_dataset=dataset,
            eval_dataset=None,
            callbacks=callbacks,
        )
        trainer.train(resume_from_checkpoint=None if point is None else str(point))
    model.chronos_config.context_length = max(model.chronos_config.context_length, context)
    model.chronos_config.max_output_patches = max(
        model.chronos_config.max_output_patches,
        math.ceil(PREDICTION / pipeline.model_output_patch_size),
    )
    model.config.chronos_config = model.chronos_config.__dict__
    chronos.Chronos2Pipeline(model=model).save_pretrained(out / "checkpoint")
    return 0.0 if decision.how == "finish" else time.monotonic() - began
