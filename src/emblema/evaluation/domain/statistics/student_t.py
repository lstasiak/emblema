from dataclasses import dataclass
from math import exp, isinf, isnan, lgamma, log, log1p

from emblema.evaluation.domain.exceptions import InvalidStudentTError

# Past this many degrees the evaluation loses digits, and the normal distribution reads the same.
_MOST_DEGREES = 100_000
# The continued fraction stops at this relative step, long before its last term at any degrees
# allowed; its terms are held this far from nought, so that no division meets zero.
_CONVERGED_WITHIN = 1e-15
_MOST_TERMS = 500
_LEAST_TERM = 1e-300


@dataclass(frozen=True, kw_only=True)
class StudentT:
    """Student's t distribution at a number of degrees of freedom.

    Plain Python: the domain holds no numerical library. Its tests hold it to one.

    Invariants: between one and 100,000 degrees of freedom.
    """

    degrees: int

    def __post_init__(self) -> None:
        if not 1 <= self.degrees <= _MOST_DEGREES:
            raise InvalidStudentTError(
                f"degrees must lie between 1 and {_MOST_DEGREES}, got {self.degrees}"
            )

    def cdf(self, value: float) -> float:
        """The share of the distribution at or below ``value``.

        Raises:
            InvalidStudentTError: If ``value`` is not a number.
        """
        if isnan(value):
            raise InvalidStudentTError("a value must be a number")
        square = value * value
        if isinf(square):
            # Too large to square: the fraction is one to the last digit there, so the share
            # beyond the value is the fraction's front alone, taken in logarithms.
            half = 0.5 * self.degrees
            beyond = (
                exp(
                    lgamma(half + 0.5)
                    - lgamma(half)
                    - lgamma(0.5)
                    + self.degrees * (0.5 * log(self.degrees) - log(abs(value)))
                )
                / self.degrees
            )
            return 1.0 - beyond if value > 0 else beyond
        # The share between nought and the value, or the share beyond the value: whichever the
        # continued fraction converges fast for, so neither is read as one less the other.
        inner = square / (self.degrees + square)
        if inner <= 3.0 / (self.degrees + 5.0):
            between = 0.5 * self._incomplete_beta(inner, 0.5, 0.5 * self.degrees)
            return 0.5 + between if value > 0 else 0.5 - between
        beyond = 0.5 * self._incomplete_beta(
            self.degrees / (self.degrees + square), 0.5 * self.degrees, 0.5
        )
        return 1.0 - beyond if value > 0 else beyond

    def quantile(self, share: float) -> float:
        """The value with ``share`` of the distribution at or below it.

        Raises:
            InvalidStudentTError: If ``share`` lies outside ``(0, 1)``, or so near nought that
                no number holds its value.
        """
        if not 0.0 < share < 1.0:
            raise InvalidStudentTError(f"a share must lie in (0, 1), got {share}")
        if share == 0.5:
            return 0.0
        # Solved in the lower tail, which holds small shares exactly; the upper mirrors it.
        tail = share if share < 0.5 else 1.0 - share
        low, high = 0.0, 1.0
        while self.cdf(-high) > tail:
            low, high = high, 2.0 * high
        if isinf(high):
            raise InvalidStudentTError(f"no number holds the value at a share of {share}")
        while low < (middle := 0.5 * (low + high)) < high:
            if self.cdf(-middle) > tail:
                low = middle
            else:
                high = middle
        return -high if share < 0.5 else high

    @staticmethod
    def _incomplete_beta(x: float, a: float, b: float) -> float:
        """The regularised incomplete beta function, by its continued fraction (Lentz's method).

        For an ``x`` under ``(a + 1) / (a + b + 2)``, where the fraction converges fast.
        """
        if x <= 0.0:
            return 0.0
        front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x))
        c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
        d = 1.0 / (d if abs(d) > _LEAST_TERM else _LEAST_TERM)
        fraction = d
        for term in range(1, _MOST_TERMS):  # pragma: no branch
            for numerator in (
                term * (b - term) * x / ((a + 2 * term - 1.0) * (a + 2 * term)),
                -(a + term) * (a + b + term) * x / ((a + 2 * term) * (a + 2 * term + 1.0)),
            ):
                d = 1.0 + numerator * d
                d = 1.0 / (d if abs(d) > _LEAST_TERM else _LEAST_TERM)
                c = 1.0 + numerator / c
                c = c if abs(c) > _LEAST_TERM else _LEAST_TERM
                step = c * d
                fraction *= step
            if abs(step - 1.0) < _CONVERGED_WITHIN:
                break
        return front * fraction / a
