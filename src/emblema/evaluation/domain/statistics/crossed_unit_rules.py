from collections.abc import Sequence
from dataclasses import dataclass
from math import log

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitRulesError
from emblema.evaluation.domain.statistics.crossed_unit_reading import CrossedUnitReading
from emblema.evaluation.domain.statistics.holm_correction import HolmCorrection


@dataclass(frozen=True, kw_only=True)
class CrossedUnitRules:
    """The declared rules a family of rows read on crossed units is judged by (ADR-0087).

    A row is one claim. It may rest on several comparisons that must all hold, as a lead over a
    bar and over another answer, and then enters the family by the largest of their p-values.
    The rows' leads are held under Holm's correction. A gain is a second claim on a row whose
    lead stands, and a second family: each comparison's p-value against the least gain is held
    to the level over the number of rows.

    Invariants: the level lies in ``(0, 0.5)``; the least gain lies in ``(0, 1)``.

    Attributes:
        alpha: The one-sided level each family is held to.
        least_gain: The ratio of the answer's loss to the bar's that a gain must lie under.
    """

    alpha: float = 0.025
    least_gain: float = 0.8

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 0.5:
            raise InvalidCrossedUnitRulesError(f"alpha must lie in (0, 0.5), got {self.alpha}")
        if not 0.0 < self.least_gain < 1.0:
            raise InvalidCrossedUnitRulesError(
                f"least_gain must lie in (0, 1), got {self.least_gain}"
            )

    @property
    def interval_level(self) -> float:
        """The level of the two-sided interval whose upper edge reads a lead as the test does."""
        return 1.0 - 2.0 * self.alpha

    @property
    def gain_bound(self) -> float:
        """The least gain on the log ratio, the bound a gain's p-value is read against."""
        return log(self.least_gain)

    def leads(self, rows: Sequence[Sequence[CrossedUnitReading]]) -> tuple[bool, ...]:
        """Whether each row's lead stands in the family, a row given as its comparisons' readings.

        Raises:
            InvalidCrossedUnitRulesError: If there is no row, or a row without a comparison.
        """
        if not rows or not all(rows):
            raise InvalidCrossedUnitRulesError("a family needs rows, each with a comparison")
        weakest = [max(reading.p_value() for reading in row) for row in rows]
        return HolmCorrection(alpha=self.alpha).rejected(weakest)

    def gains(self, rows: Sequence[Sequence[CrossedUnitReading]]) -> tuple[tuple[bool, ...], ...]:
        """Per row and comparison, whether the comparison reaches the least gain.

        Raises:
            InvalidCrossedUnitRulesError: If there is no row, or a row without a comparison.
        """
        leads = self.leads(rows)
        share = self.alpha / len(rows)
        return tuple(
            tuple(lead and reading.p_value(self.gain_bound) <= share for reading in row)
            for row, lead in zip(rows, leads, strict=True)
        )
