from math import inf, log

import pytest

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitReadingError
from emblema.evaluation.domain.statistics.crossed_unit_reading import CrossedUnitReading


def reading(
    log_ratio: float = -0.25,
    *,
    occasion: float = 0.0009,
    unit: float = 0.0016,
    repeat: float = 0.0,
    degrees: int = 5,
) -> CrossedUnitReading:
    return CrossedUnitReading(
        log_ratio=log_ratio,
        occasion_variance=occasion,
        unit_variance=unit,
        repeat_variance=repeat,
        degrees=degrees,
        groups=(),
    )


def test_the_three_variances_add_into_one_standard_error() -> None:
    assert reading(occasion=0.0009, unit=0.0016).standard_error == pytest.approx(0.05)
    assert reading(occasion=0.0009, unit=0.0016, repeat=0.0144).standard_error == pytest.approx(
        0.13
    )


def test_the_interval_reaches_as_far_as_students_t_at_the_readings_degrees() -> None:
    # 2.5706 at five degrees and 95 %, 4.0321 at 99 %; 12.7062 at one degree: the same spread
    # read at one degree reaches five times as far.
    five = reading(degrees=5)

    assert five.edges() == pytest.approx((-0.25 - 2.5706 * 0.05, -0.25 + 2.5706 * 0.05), abs=1e-5)
    assert five.edges(0.99)[1] == pytest.approx(-0.25 + 4.0321 * 0.05, abs=1e-5)
    assert reading(degrees=1).edges()[1] == pytest.approx(-0.25 + 12.7062 * 0.05, abs=1e-5)


def test_the_p_value_is_one_sided_and_reads_a_lead_below_the_bound() -> None:
    # At five degrees 2.5706 standard errors below the bound leave 2.5 %; as far above, 97.5 %.
    lead, loss = reading(-2.5706 * 0.05), reading(2.5706 * 0.05)

    assert lead.p_value() == pytest.approx(0.025, abs=1e-5)
    assert loss.p_value() == pytest.approx(0.975, abs=1e-5)
    assert reading(0.0).p_value() == 0.5


def test_a_gain_is_held_to_its_own_bound() -> None:
    # A fifth under the bar is a log ratio of log 0.8; a reading at it is as likely as not.
    read = reading(log(0.8))

    assert read.p_value(log(0.8)) == 0.5
    assert read.p_value() < 0.01


def test_a_reading_with_no_spread_is_nought_below_the_bound_and_one_from_it_on() -> None:
    still = reading(-0.1, occasion=0.0, unit=0.0)

    assert (still.p_value(), still.p_value(-0.1), still.p_value(-0.2)) == (0.0, 1.0, 1.0)
    assert still.edges() == (-0.1, -0.1)


@pytest.mark.parametrize(
    ("broken", "match"),
    [
        ({"log_ratio": inf}, "not finite"),
        ({"occasion": -1e-9}, "variance negative"),
        ({"unit": inf}, "not finite"),
        ({"repeat": -0.1}, "variance negative"),
        ({"degrees": 0}, "degrees"),
    ],
)
def test_a_reading_that_holds_no_figure_is_refused(broken: dict[str, float], match: str) -> None:
    settings = {"log_ratio": -0.25, "occasion": 0.0009, "unit": 0.0016, "repeat": 0.0} | broken

    with pytest.raises(InvalidCrossedUnitReadingError, match=match):
        reading(
            settings["log_ratio"],
            occasion=settings["occasion"],
            unit=settings["unit"],
            repeat=settings["repeat"],
            degrees=int(settings.get("degrees", 5)),
        )


def test_a_level_outside_its_range_is_refused() -> None:
    for level in (0.0, 1.0, 1.5):
        with pytest.raises(InvalidCrossedUnitReadingError, match="level"):
            reading().edges(level)
