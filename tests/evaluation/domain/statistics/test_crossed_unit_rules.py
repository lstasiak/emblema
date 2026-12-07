from math import log

import pytest

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitRulesError
from emblema.evaluation.domain.statistics.crossed_unit_reading import CrossedUnitReading
from emblema.evaluation.domain.statistics.crossed_unit_rules import CrossedUnitRules
from emblema.evaluation.domain.statistics.student_t import StudentT

DEGREES = 5
STANDARD_ERROR = 0.05


def reading(p_lead: float) -> CrossedUnitReading:
    """A reading whose one-sided p-value against no lead is ``p_lead``."""
    return CrossedUnitReading(
        log_ratio=StudentT(degrees=DEGREES).quantile(p_lead) * STANDARD_ERROR,
        occasion_variance=0.0,
        unit_variance=STANDARD_ERROR**2,
        repeat_variance=0.0,
        degrees=DEGREES,
        groups=(),
    )


def gaining(p_gain: float, least_gain: float = 0.8) -> CrossedUnitReading:
    """A reading whose one-sided p-value against the least gain is ``p_gain``."""
    at_bound = reading(p_gain)
    return CrossedUnitReading(
        log_ratio=at_bound.log_ratio + log(least_gain),
        occasion_variance=0.0,
        unit_variance=at_bound.unit_variance,
        repeat_variance=0.0,
        degrees=DEGREES,
        groups=(),
    )


def test_the_rows_leads_are_held_step_down_and_not_all_to_the_strictest_level() -> None:
    # At 2.5 % over three rows: 0.004 is held to a third of it, 0.012 to a half, which the
    # strictest level would refuse, and 0.03 to the whole.
    rows = [[reading(0.012)], [reading(0.03)], [reading(0.004)]]

    rules = CrossedUnitRules(alpha=0.025)

    assert rules.leads(rows) == (True, False, True)
    # Two rows at 0.02 each pass the level alone and neither passes half of it.
    assert rules.leads([[reading(0.02)]]) == (True,)
    assert rules.leads([[reading(0.02)], [reading(0.02)]]) == (False, False)


def test_a_row_enters_the_family_by_its_weakest_comparison() -> None:
    rules = CrossedUnitRules(alpha=0.025)

    assert rules.leads([[reading(0.001), reading(0.2)]]) == (False,)
    assert rules.leads([[reading(0.001), reading(0.02)]]) == (True,)


def test_a_gain_is_held_to_the_level_over_the_number_of_rows() -> None:
    # 0.01 against the least gain: within half of 2.5 %, not within a quarter of it.
    row, other = [gaining(0.01)], [reading(0.0001)]
    rules = CrossedUnitRules(alpha=0.025, least_gain=0.8)

    assert rules.gains([row, other])[0] == (True,)
    assert rules.gains([row, other, other, other])[0] == (False,)


def test_a_gain_needs_the_rows_lead_and_is_read_per_comparison() -> None:
    rules = CrossedUnitRules(alpha=0.025, least_gain=0.8)

    # The second comparison leads without reaching the least gain; the row's lead stands.
    assert rules.gains([[gaining(0.001), reading(0.001)]]) == ((True, False),)
    # The second comparison does not lead, so the row claims nothing, the first one's gain
    # included.
    assert rules.gains([[gaining(0.001), reading(0.2)]]) == ((False, False),)


def test_the_interval_at_the_rules_level_reads_a_lead_as_the_test_does() -> None:
    rules = CrossedUnitRules(alpha=0.025)

    # A reading at exactly the level has its upper edge at no lead.
    assert reading(0.025).edges(rules.interval_level)[1] == pytest.approx(0.0, abs=1e-12)
    assert CrossedUnitRules(least_gain=0.7).gain_bound == pytest.approx(-0.356675, abs=1e-6)


@pytest.mark.parametrize(
    ("alpha", "least_gain", "match"),
    [
        (0.0, 0.8, "alpha"),
        (0.5, 0.8, "alpha"),
        (0.025, 0.0, "least_gain"),
        (0.025, 1.0, "least_gain"),
    ],
)
def test_a_level_or_a_least_gain_out_of_range_is_refused(
    alpha: float, least_gain: float, match: str
) -> None:
    with pytest.raises(InvalidCrossedUnitRulesError, match=match):
        CrossedUnitRules(alpha=alpha, least_gain=least_gain)


def test_an_empty_family_and_a_row_without_a_comparison_are_refused() -> None:
    rules = CrossedUnitRules()

    for rows in ([], [[reading(0.01)], []]):
        with pytest.raises(InvalidCrossedUnitRulesError, match="rows"):
            rules.leads(rows)
        with pytest.raises(InvalidCrossedUnitRulesError, match="rows"):
            rules.gains(rows)
