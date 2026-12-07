from math import nan

import pytest

from emblema.evaluation.domain.exceptions import InvalidCrossedGroupReadingError
from emblema.evaluation.domain.identifiers import UnitKey
from emblema.evaluation.domain.statistics.crossed_group_reading import CrossedGroupReading


@pytest.mark.parametrize(
    ("group", "member", "values", "match"),
    [
        ("", "trees", {"a": -0.1}, "blank or padded"),
        ("farm", "trees ", {"a": -0.1}, "blank or padded"),
        ("farm", "trees", {"a": nan}, "not finite"),
    ],
)
def test_a_reading_with_a_blank_name_or_no_number_is_refused(
    group: str, member: str, values: dict[str, float], match: str
) -> None:
    with pytest.raises(InvalidCrossedGroupReadingError, match=match):
        CrossedGroupReading(
            group=group,
            member=member,
            unit_log_ratios=tuple((UnitKey(unit), value) for unit, value in values.items()),
        )


def test_a_unit_read_twice_is_refused() -> None:
    with pytest.raises(InvalidCrossedGroupReadingError, match="twice"):
        CrossedGroupReading(
            group="farm",
            member="trees",
            unit_log_ratios=((UnitKey("a"), -0.1), (UnitKey("a"), -0.2)),
        )
