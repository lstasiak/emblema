import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean, variance

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitBootstrapError
from emblema.evaluation.domain.statistics.crossed_unit_reading import CrossedUnitReading
from emblema.evaluation.domain.statistics.crossed_units import CrossedUnits


@dataclass(frozen=True, kw_only=True)
class CrossedUnitBootstrap:
    """Reads a lead on a few units by their spread as well as by the occasions' (ADR-0087).

    The occasions are drawn again whole, one draw for every group, which says how the same
    units would read on other occasions; the spread between the units' means says what another
    unit would add. The units of every group are read as one, each weighing alike, so a
    difference between the groups' levels counts into their spread and a group of two units is
    never asked for a spread of its own.

    Invariants: at least two resamples; the repeats' variance is finite and not negative.

    Attributes:
        resamples: How many times the occasions are drawn.
        seed: Seed of the draws.
        repeat_variance: The variance of the mean over repeats of the answer's fit, which
            neither the occasions nor the units show.
    """

    resamples: int = 10_000
    seed: int = 1
    repeat_variance: float = 0.0

    def __post_init__(self) -> None:
        if self.resamples < 2:
            raise InvalidCrossedUnitBootstrapError(
                f"a spread needs two resamples, got {self.resamples}"
            )
        if not isfinite(self.repeat_variance) or self.repeat_variance < 0.0:
            raise InvalidCrossedUnitBootstrapError(
                f"repeat_variance must be finite and not negative, got {self.repeat_variance}"
            )

    def read(self, groups: Sequence[CrossedUnits]) -> CrossedUnitReading:
        """The lead over ``groups`` read together, with the spreads that bound it.

        Raises:
            InvalidCrossedUnitBootstrapError: If there is no group, a group twice, fewer than
                two occasions to draw, or fewer than two units in all.
        """
        if not groups or len({group.group for group in groups}) != len(groups):
            raise InvalidCrossedUnitBootstrapError("a reading needs groups, each once")
        occasions = sorted({occasion for group in groups for occasion in group.occasions})
        if len(occasions) < 2:
            raise InvalidCrossedUnitBootstrapError("a spread over occasions needs two of them")
        observed = tuple(group.read_under() for group in groups)
        means = [value for part in observed for _, value in part.unit_log_ratios]
        if len(means) < 2:
            raise InvalidCrossedUnitBootstrapError("one unit leaves no spread between units")
        draws = random.Random(self.seed)
        drawn = []
        for _ in range(self.resamples):
            counted = Counter(draws.choices(occasions, k=len(occasions)))
            drawn.append(
                fmean(
                    value
                    for group in groups
                    for _, value in group.read_under(counted).unit_log_ratios
                )
            )
        return CrossedUnitReading(
            log_ratio=fmean(means),
            # Resamples of n occasions spread a mean by (n - 1) / n of its variance.
            occasion_variance=variance(drawn) * len(occasions) / (len(occasions) - 1),
            unit_variance=variance(means) / len(means),
            repeat_variance=self.repeat_variance,
            # Read by the units' number alone, a few occasions confirm a lead that is not there.
            degrees=min(len(means), len(occasions)) - 1,
            groups=observed,
        )
