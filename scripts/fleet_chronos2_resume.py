"""Whether a fit goes on from a point it kept, starts afresh, refuses, or has only its end left.

A fit that keeps its adapters every N steps keeps there the whole of its state too — the
optimiser's, the rate schedule's, every random generator the trainer saves, the trainer's own —
and marks each point (``adaptation_kept``). Going on from a point draws the batches and the
generators' numbers the uninterrupted fit would have drawn, where the trainer restores
everything the next steps draw on and the machine computes as the one that kept the point; on
the processor its steps are then the uninterrupted fit's to the bit, on a card as near as the
card's own arithmetic repeats itself:

- low-rank adapters only: a full fit's optimiser state is a model's size twice over;
- no loader processes: each reseeds its own generator, which no point holds;
- not on MPS: the trainer keeps no generator of it;
- the same kind of device, precision and packages as the point's computer; the card itself may
  differ (an RTX PRO 6000 and an A100 both compute in bf16 with TF32).

A fit that may not go on keeps no point and runs as before. Where points lie that this computer
or this fit cannot go on from, it refuses rather than start afresh over hours of work: asked
``--afresh``, it starts from its first step. Only the standard library is imported, so the
forecaster's own environment and the tests read the same rules.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from scripts.adaptation_kept import Mark, marks

# The fit's history: a line at each start and each end, travelling with its points.
SEGMENTS = "segments.jsonl"
# What the trainer reads to go on from a point, besides the adapters' configuration.
STATE = (
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
)


@dataclass(frozen=True, kw_only=True)
class Computer:
    """How a machine computes a fit, as a point records it and the next machine is held to.

    Attributes:
        device: ``cuda``, ``cpu`` or ``mps``.
        card: The card's name, or the device's where there is none.
        capability: The card's compute capability, ``12.0``; empty off CUDA.
        precision: ``bf16+tf32`` where the library trains so (CUDA, capability 8 or more),
            ``fp32`` otherwise.
        packages: Each package's version, as installed.
    """

    device: str
    card: str
    capability: str
    precision: str
    packages: Mapping[str, str]

    def as_mark(self) -> dict[str, object]:
        return {
            "device": self.device,
            "card": self.card,
            "capability": self.capability,
            "precision": self.precision,
            "packages": dict(self.packages),
        }

    @classmethod
    def of_mark(cls, said: Mapping[str, object]) -> Computer:
        """The computer a point names.

        Raises:
            ValueError: If the point names none.
        """
        packages = said.get("packages")
        if not isinstance(packages, Mapping) or not {
            "device",
            "card",
            "capability",
            "precision",
        } <= set(said):
            raise ValueError(f"no computer named: {dict(said)}")
        return cls(
            device=str(said["device"]),
            card=str(said["card"]),
            capability=str(said["capability"]),
            precision=str(said["precision"]),
            packages={str(k): str(v) for k, v in packages.items()},
        )

    def unlike(self, other: Computer) -> str | None:
        """Why a fit kept on ``other`` cannot go on here, or nothing where it can."""
        for what in ("device", "precision"):
            if getattr(self, what) != getattr(other, what):
                return f"kept on {getattr(other, what)}, here {getattr(self, what)}"
        if dict(self.packages) != dict(other.packages):
            return f"kept under {dict(other.packages)}, here {dict(self.packages)}"
        return None


def resumable(*, mode: str, save_every: int, loader_workers: int, device: str) -> str | None:
    """Why a fit asked for so keeps no point, or nothing where it keeps them."""
    if mode != "lora":
        return "a full fit keeps no point: its optimiser's state is the model's size twice"
    if not save_every:
        return "a fit that keeps no adapters on the way keeps no point"
    if loader_workers:
        return "loader processes reseed generators no point holds"
    if device.split(":")[0] == "mps":
        return "the trainer keeps no generator of MPS"
    return None


@dataclass(frozen=True, kw_only=True)
class Decision:
    """How a fit starts.

    Attributes:
        how: ``fresh``, ``resume`` from a point, ``finish``: the point is the last step and
            only the end is left to write, or ``refuse``: points lie that cannot be gone on from.
        point: The point's directory, or nothing afresh.
        step: The point's step, or 0.
        lineage: The point's line, or nothing afresh.
        why: What was found, said once in the fit's log.
    """

    how: Literal["fresh", "resume", "finish", "refuse"]
    point: Path | None
    step: int
    lineage: str | None
    why: str


def complete(directory: Path, mark: Mark) -> bool:
    """Whether every path the point needs is there, and its own directory holds the whole state."""
    point = directory / f"checkpoint-{mark.step}"
    return all((directory / p).exists() for p in mark.needs) and all(
        (point / name).exists() for name in STATE
    )


def decided(
    directory: Path,
    *,
    steps: int,
    computer: Computer,
    unkept: str | None = None,
    afresh: bool = False,
) -> Decision:
    """How the fit kept in ``directory`` starts on ``computer``, to run ``steps`` steps in all.

    The latest point every needed path of which is there is gone on from; a point whose files
    are not all there, as a fetch cut short leaves them, is passed over. ``unkept`` says why this
    fit keeps no point, if it keeps none (``resumable``).
    """

    def fresh(why: str) -> Decision:
        return Decision(how="fresh", point=None, step=0, lineage=None, why=why)

    def refused(why: str) -> Decision:
        said = f"{why}: run it where it may go on, or ask it --afresh"
        return Decision(how="refuse", point=None, step=0, lineage=None, why=said)

    if afresh:
        return fresh("asked afresh")
    found, _ = marks(directory)
    whole = sorted((m for m in found if complete(directory, m)), key=lambda m: m.step, reverse=True)
    if not whole:
        return fresh(unkept or ("no whole point kept" if found else "no point kept"))
    mark = whole[0]
    if unkept is not None:
        return refused(f"points lie up to step {mark.step}, and {unkept}")
    try:
        unlike = computer.unlike(Computer.of_mark(mark.machine))
    except ValueError as error:
        return refused(str(error))
    if unlike is not None:
        return refused(f"point {mark.step} {unlike}")
    point = directory / f"checkpoint-{mark.step}"
    how: Literal["finish", "resume"] = "finish" if mark.step >= steps else "resume"
    why = f"goes on from step {mark.step} of {steps}"
    return Decision(how=how, point=point, step=mark.step, lineage=mark.lineage, why=why)


def stale(directory: Path, step: int) -> list[Path]:
    """What a fit going on from ``step`` does not take over: later checkpoints, and the final one.

    Afresh (``step`` 0) that is every checkpoint an earlier start left.
    """
    out = [directory / "checkpoint"] if (directory / "checkpoint").exists() else []
    for point in directory.glob("checkpoint-*"):
        number = point.name.removeprefix("checkpoint-")
        if number.isdigit() and int(number) > step:
            out.append(point)
    return sorted(out)


def noted(directory: Path, **line: object) -> None:
    """Add a line to the fit's segments: each start and each end, wherever the fit ran."""
    with (directory / SEGMENTS).open("a") as segments:
        segments.write(json.dumps(line) + "\n")
