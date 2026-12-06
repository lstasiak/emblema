from dataclasses import dataclass
from math import isfinite, sqrt

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitReadingError
from emblema.evaluation.domain.statistics.crossed_group_reading import CrossedGroupReading
from emblema.evaluation.domain.statistics.student_t import StudentT


@dataclass(frozen=True, kw_only=True)
class CrossedUnitReading:
    """What an answer's lead over a bar comes to on a few units read on shared occasions.

    The logarithm of the answer's loss over the bar's, so a lead lies below zero, with the three
    variances that bound it kept apart. Their sum is read against Student's t.

    Invariants: every figure is finite, no variance negative, at least one degree of freedom.

    Attributes:
        log_ratio: The mean over the units of their mean log ratio.
        occasion_variance: Its variance over the occasions.
        unit_variance: Its variance from the spread between the units.
        repeat_variance: Its variance over repeats of the answer's fit, stated by the caller.
        degrees: The degrees of freedom the sum is read at: one fewer than the units or the
            occasions, whichever are fewer.
        groups: Each group's units, read at the member of its bar the answer leads least.
    """

    log_ratio: float
    occasion_variance: float
    unit_variance: float
    repeat_variance: float
    degrees: int
    groups: tuple[CrossedGroupReading, ...]

    def __post_init__(self) -> None:
        variances = (self.occasion_variance, self.unit_variance, self.repeat_variance)
        if not all(isfinite(v) for v in (self.log_ratio, *variances)) or min(variances) < 0.0:
            raise InvalidCrossedUnitReadingError("a figure is not finite, or a variance negative")
        if self.degrees < 1:
            raise InvalidCrossedUnitReadingError(f"degrees must be positive, got {self.degrees}")

    @property
    def standard_error(self) -> float:
        return sqrt(self.occasion_variance + self.unit_variance + self.repeat_variance)

    def edges(self, level: float = 0.95) -> tuple[float, float]:
        """The lower and upper edge of where the log ratio lies at ``level``, both tails alike.

        Raises:
            InvalidCrossedUnitReadingError: If the level lies outside ``(0, 1)``.
        """
        if not 0.0 < level < 1.0:
            raise InvalidCrossedUnitReadingError(f"level must lie in (0, 1), got {level}")
        reach = StudentT(degrees=self.degrees).quantile(0.5 + 0.5 * level) * self.standard_error
        return self.log_ratio - reach, self.log_ratio + reach

    def p_value(self, bound: float = 0.0) -> float:
        """How likely a log ratio this far below ``bound`` is when the truth lies at it.

        One-sided: the claim is a lead of at least the bound, and only a reading below it speaks
        for the claim. With no spread it is nought below the bound and one otherwise.
        """
        if not self.standard_error:
            return 0.0 if self.log_ratio < bound else 1.0
        return StudentT(degrees=self.degrees).cdf((self.log_ratio - bound) / self.standard_error)
