from dataclasses import dataclass
from math import isfinite

from emblema.evaluation.domain.exceptions import InvalidCrossedGroupReadingError
from emblema.evaluation.domain.identifiers import UnitKey


@dataclass(frozen=True, kw_only=True)
class CrossedGroupReading:
    """One group's units read at the member of its bar the answer leads least over them.

    Invariants: the group and the member are neither blank nor padded; no unit twice; every log
    ratio is finite.

    Attributes:
        group: What the units belong to.
        member: The bar's member the answer leads least.
        unit_log_ratios: Each unit's mean log ratio at that member.
    """

    group: str
    member: str
    unit_log_ratios: tuple[tuple[UnitKey, float], ...]

    def __post_init__(self) -> None:
        if any(not name or name != name.strip() for name in (self.group, self.member)):
            raise InvalidCrossedGroupReadingError("the group or the member is blank or padded")
        if len({unit for unit, _ in self.unit_log_ratios}) != len(self.unit_log_ratios):
            raise InvalidCrossedGroupReadingError(f"{self.group} reads a unit twice")
        if not all(isfinite(value) for _, value in self.unit_log_ratios):
            raise InvalidCrossedGroupReadingError(f"{self.group} holds a log ratio not finite")
