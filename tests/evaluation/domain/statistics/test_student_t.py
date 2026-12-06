from math import inf, nan, pi, sqrt

import pytest
from scipy import stats

from emblema.evaluation.domain.exceptions import InvalidStudentTError
from emblema.evaluation.domain.statistics.student_t import StudentT


def test_the_tables_two_sided_five_per_cent_points_are_met() -> None:
    # The textbook's column for 97.5 %: the fewer the degrees, the further out.
    table = {1: 12.7062, 2: 4.3027, 4: 2.7764, 5: 2.5706, 9: 2.2622, 30: 2.0423}

    for degrees, point in table.items():
        assert StudentT(degrees=degrees).quantile(0.975) == pytest.approx(point, abs=5e-5)


def test_closed_forms_at_one_and_two_degrees_are_met() -> None:
    # One degree is the Cauchy distribution; two has an algebraic form.
    cauchy = StudentT(degrees=1)

    assert cauchy.cdf(1.0) == pytest.approx(0.75, abs=1e-15)
    assert StudentT(degrees=2).cdf(1.0) == pytest.approx(0.5 + 1 / (2 * sqrt(3)), abs=1e-15)
    assert cauchy.cdf(-1e6) == pytest.approx(1e-6 / pi, rel=1e-11)
    # A value this near nought is lost where its share is read as one less the tails.
    assert 0.5 - cauchy.cdf(-1e-9) == pytest.approx(1e-9 / pi, rel=1e-6)
    assert (StudentT(degrees=7).cdf(0.0), StudentT(degrees=7).quantile(0.5)) == (0.5, 0.0)


@pytest.mark.parametrize("degrees", [1, 2, 3, 4, 5, 9, 10, 30, 200, 100_000])
def test_the_distribution_agrees_with_the_reference_across_degrees_and_tails(degrees: int) -> None:
    ours = StudentT(degrees=degrees)

    for value in (0.1, 0.3, 1.0, 1.7, 2.571, 2.776, 6.3, 12.7, 40.0, 63.6, 1e4):
        assert ours.cdf(-value) == pytest.approx(stats.t.cdf(-value, degrees), rel=1e-9)
        assert ours.cdf(value) == pytest.approx(stats.t.cdf(value, degrees), rel=1e-10)
    for share in (0.0005, 0.005, 0.025, 0.2, 0.9, 0.975, 0.995, 0.99999):
        assert ours.quantile(share) == pytest.approx(stats.t.ppf(share, degrees), rel=1e-9)


def test_a_share_far_in_the_lower_tail_is_solved_there() -> None:
    # One less 1e-17 rounds to one, so only the lower tail can hold such a share.
    for share in (1e-17, 1e-12):
        assert StudentT(degrees=5).quantile(share) == pytest.approx(stats.t.ppf(share, 5), rel=1e-9)


def test_a_value_too_large_to_square_keeps_its_tail() -> None:
    # Past 1.3e154 a square is infinite; the tails' closed forms at one and two degrees go on.
    cauchy = StudentT(degrees=1)

    for value in (1e160, 1e300):
        assert cauchy.cdf(-value) == pytest.approx(1 / (pi * value), rel=1e-12)
    assert cauchy.cdf(1e300) == 1.0
    assert StudentT(degrees=2).cdf(-2e154) == pytest.approx(0.5 / 2e154 / 2e154, rel=1e-12)
    assert cauchy.quantile(1e-300) == pytest.approx(-1e300 / pi, rel=1e-12)


def test_the_ends_of_the_line_hold_nothing_and_everything() -> None:
    assert (StudentT(degrees=3).cdf(-inf), StudentT(degrees=3).cdf(inf)) == (0.0, 1.0)


def test_degrees_a_value_and_a_share_out_of_range_are_refused() -> None:
    for degrees in (0, 100_001):
        with pytest.raises(InvalidStudentTError, match="degrees"):
            StudentT(degrees=degrees)
    with pytest.raises(InvalidStudentTError, match="number"):
        StudentT(degrees=3).cdf(nan)
    for share in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(InvalidStudentTError, match="share"):
            StudentT(degrees=3).quantile(share)
    # The Cauchy value at this share lies past the largest number.
    with pytest.raises(InvalidStudentTError, match="no number"):
        StudentT(degrees=1).quantile(1e-320)
