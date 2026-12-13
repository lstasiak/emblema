"""What a piece's process keeps of its progress while it runs, and which of it a run lays back.

A process that works for hours writes a mark, ``kept.json``, in the directory of each point it
reached, last and by a rename, so that a mark is never read half-made and never names a point
half-made. A process starting afresh begins a line of its own; one going on from a point keeps
that point's line. Only the standard library is imported, so the forecaster's own environment
reads the same marks.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

MARK = "kept.json"


@dataclass(frozen=True, kw_only=True)
class Mark:
    """A point a process could go on from, as it said it inside its product.

    Attributes:
        lineage: The line of points it belongs to, the same for every point of one fresh start.
        step: How far the process had come; a later point of a line has a larger step.
        keep: The paths, relative to the product, of what came since the line's point before.
        needs: The paths a process going on from here needs, every earlier point's included.
        machine: What the process asks of a machine that goes on from here.
    """

    lineage: str
    step: int
    keep: tuple[str, ...]
    needs: tuple[str, ...]
    machine: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not self.lineage
            or self.step < 0
            or not self.keep
            or not set(self.keep) <= set(self.needs)
        ):
            raise ValueError(f"no point to go on from: {self}")
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in self.needs):
            raise ValueError(f"paths outside the product: {list(self.needs)}")

    def write(self, directory: Path) -> Path:
        """Put the mark in ``directory``, by a rename, and say where."""
        aside = directory / (MARK + ".part")
        aside.write_text(
            json.dumps({**asdict(self), "machine": dict(self.machine)}, indent=2) + "\n"
        )
        return aside.replace(directory / MARK)

    @classmethod
    def read(cls, path: Path) -> Mark:
        """The mark at ``path``.

        Raises:
            ValueError: If it is no mark.
        """
        try:
            data = json.loads(path.read_text())
            return cls(
                lineage=str(data["lineage"]),
                step=int(data["step"]),
                keep=tuple(map(str, data["keep"])),
                needs=tuple(map(str, data["needs"])),
                machine=dict(data.get("machine", {})),
            )
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path} is no mark: {error}") from error


def marks(product: Path) -> tuple[list[Mark], list[Path]]:
    """The marks one directory down in a product, by line and step, and the files that are none."""
    found, broken = [], []
    for path in sorted(product.glob(f"*/{MARK}")):
        try:
            found.append(Mark.read(path))
        except ValueError:
            broken.append(path)
    return sorted(found, key=lambda m: (m.lineage, m.step)), broken


@dataclass(frozen=True, kw_only=True)
class Kept:
    """A point the store holds, as the ledger says it.

    Attributes:
        lineage: The point's line.
        step: The point's step.
        reference: The archive of the point's ``keep`` paths.
        keep: The paths the archive holds, relative to the product.
        needs: The paths a process going on from the point needs.
    """

    lineage: str
    step: int
    reference: str
    keep: tuple[str, ...]
    needs: tuple[str, ...]

    @classmethod
    def of(cls, line: Mapping[str, object]) -> Kept:
        keep, needs = line["keep"], line["needs"]
        if not isinstance(keep, list) or not isinstance(needs, list):
            raise ValueError(f"no kept line: {line}")
        return cls(
            lineage=str(line["lineage"]),
            step=int(str(line["step"])),
            reference=str(line["reference"]),
            keep=tuple(map(str, keep)),
            needs=tuple(map(str, needs)),
        )


def lineage(events: Sequence[Mapping[str, object]], label: str, command: str) -> list[Kept]:
    """The points a piece goes on from: its last line kept under ``command``, by step.

    Points kept before the piece was last published are no longer its way on; a later point of
    the same step, kept again, stands for the earlier.
    """
    kept: list[Kept] = []
    for event in events:
        if event.get("label") != label:
            continue
        if event.get("event") == "published":
            kept = []
        elif event.get("event") == "kept" and event.get("command") == command:
            kept.append(Kept.of(event))
    if not kept:
        return []
    last = kept[-1].lineage
    by_step = {k.step: k for k in kept if k.lineage == last}
    return [by_step[step] for step in sorted(by_step)]
