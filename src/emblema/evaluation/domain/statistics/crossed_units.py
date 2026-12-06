from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from math import isfinite

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitsError
from emblema.evaluation.domain.identifiers import UnitKey
from emblema.evaluation.domain.statistics.crossed_group_reading import CrossedGroupReading


@dataclass(frozen=True, kw_only=True)
class CrossedCell:
    """One unit's windows on one occasion.

    Invariants: the occasion is neither blank nor padded; at least one window; a finite sum for
    at least one member.

    Attributes:
        unit: The unit read.
        occasion: The occasion it was read on, which other units share.
        windows: How many windows the cell holds.
        sums: For each member of the bar, the sum over the cell's windows of the logarithm of
            the answer's loss over the member's.
    """

    unit: UnitKey
    occasion: str
    windows: int
    sums: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.occasion or self.occasion != self.occasion.strip():
            raise InvalidCrossedUnitsError(f"{self.unit}: an occasion is blank or padded")
        if self.windows < 1 or not self.sums or not all(isfinite(s) for s in self.sums):
            raise InvalidCrossedUnitsError(
                f"{self.unit} on {self.occasion} needs a window and finite sums"
            )


@dataclass(frozen=True, kw_only=True)
class CrossedUnits:
    """An answer against a bar over one group of units, each read on occasions the units share.

    Two things make such windows depend on one another: a unit is one realisation of the
    process, and an occasion — a stretch of weather, a campaign — reaches every unit read on it.
    The windows are therefore kept as cells of a unit on an occasion, so that an occasion can be
    drawn whole and each unit read on its own. The bar is several answers read at the one the
    answer leads least, and that one is chosen over the units as they are drawn, never fixed
    beforehand.

    Invariants: the group and every member's name are neither blank nor padded; at least one
    member, none twice; at least one cell, no unit's occasion twice; every cell holds a sum for
    each member.

    Attributes:
        group: What the units belong to; a bar is one group's.
        members: The bar's answers, in the order the cells' sums follow.
        cells: The windows, by unit and occasion.
    """

    group: str
    members: tuple[str, ...]
    cells: tuple[CrossedCell, ...]

    def __post_init__(self) -> None:
        if any(not name or name != name.strip() for name in (self.group, *self.members)):
            raise InvalidCrossedUnitsError("the group or a member is blank or padded")
        if not self.members or len(set(self.members)) != len(self.members):
            raise InvalidCrossedUnitsError(f"a bar needs members, each once, got {self.members}")
        if not self.cells:
            raise InvalidCrossedUnitsError(f"{self.group} holds no cell")
        if len({(c.unit, c.occasion) for c in self.cells}) != len(self.cells):
            raise InvalidCrossedUnitsError(f"{self.group} holds a unit's occasion twice")
        for cell in self.cells:
            if len(cell.sums) != len(self.members):
                raise InvalidCrossedUnitsError(
                    f"{cell.unit} on {cell.occasion} needs a sum for each member"
                )

    @cached_property
    def units(self) -> tuple[UnitKey, ...]:
        return tuple(sorted({cell.unit for cell in self.cells}, key=str))

    @cached_property
    def occasions(self) -> tuple[str, ...]:
        return tuple(sorted({cell.occasion for cell in self.cells}))

    def read_under(self, draw: Mapping[str, int] | None = None) -> CrossedGroupReading:
        """The units read at the member the answer leads least over them.

        ``draw`` counts each occasion that many times and leaves out any it does not name;
        without it every occasion counts once. A unit with no counted occasion is left out.
        The member is the one whose mean over the units read is largest, as the reading's own
        mean weighs them; where no unit is read it is the bar's first.
        """
        position = {unit: n for n, unit in enumerate(self.units)}
        windows = [0] * len(self.units)
        sums = [[0.0] * len(self.units) for _ in self.members]
        for occasion, cells in self._by_occasion.items():
            times = 1 if draw is None else draw.get(occasion, 0)
            if not times:
                continue
            for cell in cells:
                at = position[cell.unit]
                windows[at] += times * cell.windows
                for member, value in enumerate(cell.sums):
                    sums[member][at] += times * value
        read = [at for at, count in enumerate(windows) if count]
        means = [[of_member[at] / windows[at] for at in read] for of_member in sums]
        least = max(range(len(self.members)), key=lambda member: sum(means[member]))
        return CrossedGroupReading(
            group=self.group,
            member=self.members[least],
            unit_log_ratios=tuple(
                (self.units[at], mean) for at, mean in zip(read, means[least], strict=True)
            ),
        )

    @cached_property
    def _by_occasion(self) -> dict[str, tuple[CrossedCell, ...]]:
        grouped: dict[str, list[CrossedCell]] = {}
        for cell in self.cells:
            grouped.setdefault(cell.occasion, []).append(cell)
        return {occasion: tuple(cells) for occasion, cells in grouped.items()}
