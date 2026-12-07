from math import inf, nan

import pytest

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitsError
from emblema.evaluation.domain.identifiers import UnitKey
from emblema.evaluation.domain.statistics.crossed_units import CrossedCell, CrossedUnits


def cell(unit: str, occasion: str, windows: int, *means: float) -> CrossedCell:
    """A cell whose windows read each member at ``means``."""
    return CrossedCell(
        unit=UnitKey(unit),
        occasion=occasion,
        windows=windows,
        sums=tuple(windows * m for m in means),
    )


def units(*cells: CrossedCell, members: tuple[str, ...] = ("trees", "ridge")) -> CrossedUnits:
    return CrossedUnits(group="farm", members=members, cells=cells)


def read(crossed: CrossedUnits, draw: dict[str, int] | None = None) -> dict[str, float]:
    return {str(unit): value for unit, value in crossed.read_under(draw).unit_log_ratios}


def test_a_units_mean_weighs_its_occasions_by_their_windows() -> None:
    crossed = units(cell("a", "jan", 3, -0.2, -0.9), cell("a", "feb", 1, -0.6, -0.9))

    assert crossed.read_under().member == "trees"
    assert read(crossed) == {"a": pytest.approx((3 * -0.2 + 1 * -0.6) / 4)}


def test_the_member_led_least_is_chosen_over_the_units_not_their_windows() -> None:
    # Unit a holds nine windows of ten. Over the two units the trees are led least (-0.20
    # against -0.55); over windows the ridge would have been (-0.19 against -0.28).
    crossed = units(cell("a", "jan", 9, -0.3, -0.1), cell("b", "jan", 1, -0.1, -1.0))

    assert crossed.read_under().member == "trees"
    assert read(crossed) == {"a": pytest.approx(-0.3), "b": pytest.approx(-0.1)}


def test_a_draw_counts_each_occasion_as_often_as_it_names_it() -> None:
    crossed = units(cell("a", "jan", 2, -0.1, -0.9), cell("a", "feb", 2, -0.5, -0.9))

    assert read(crossed, {"jan": 1, "feb": 3}) == {"a": pytest.approx((1 * -0.1 + 3 * -0.5) / 4)}


def test_a_draw_can_change_which_member_is_led_least() -> None:
    crossed = units(cell("a", "jan", 1, -0.1, -0.5), cell("a", "feb", 1, -0.8, -0.2))

    assert crossed.read_under({"jan": 1}).member == "trees"
    assert crossed.read_under({"feb": 1}).member == "ridge"


def test_a_unit_no_counted_occasion_holds_is_left_out() -> None:
    crossed = units(cell("a", "jan", 1, -0.5, -0.1), cell("b", "feb", 1, -0.3, -0.5))

    assert read(crossed, {"jan": 2}) == {"a": pytest.approx(-0.1)}
    # No occasion counted reads no unit, at the bar's first member.
    assert (crossed.read_under({"mar": 1}).member, read(crossed, {"mar": 1})) == ("trees", {})


def test_the_units_and_occasions_are_named_once_and_in_order() -> None:
    crossed = units(
        cell("b", "jan", 1, 0.0, 0.0), cell("a", "jan", 1, 0.0, 0.0), cell("a", "feb", 1, 0.0, 0.0)
    )

    assert [str(unit) for unit in crossed.units] == ["a", "b"]
    assert crossed.occasions == ("feb", "jan")


@pytest.mark.parametrize(
    ("occasion", "windows", "sums", "match"),
    [
        ("", 1, (0.0,), "blank or padded"),
        ("jan ", 1, (0.0,), "blank or padded"),
        ("jan", 0, (0.0,), "needs a window"),
        ("jan", 1, (), "needs a window"),
        ("jan", 1, (inf,), "needs a window"),
        ("jan", 1, (0.0, nan), "needs a window"),
    ],
)
def test_a_cell_without_an_occasion_a_window_or_finite_sums_is_refused(
    occasion: str, windows: int, sums: tuple[float, ...], match: str
) -> None:
    with pytest.raises(InvalidCrossedUnitsError, match=match):
        CrossedCell(unit=UnitKey("a"), occasion=occasion, windows=windows, sums=sums)


@pytest.mark.parametrize(
    ("group", "cells", "members", "match"),
    [
        ("farm", (), ("trees",), "no cell"),
        ("farm", (cell("a", "jan", 1, 0.0),), (), "members"),
        ("farm", (cell("a", "jan", 1, 0.0, 0.0),), ("trees", "trees"), "members"),
        ("farm", (cell("a", "jan", 1, 0.0), cell("a", "jan", 1, 0.0)), ("trees",), "twice"),
        ("farm", (cell("a", "jan", 1, 0.0, 0.0),), ("trees",), "for each member"),
        ("farm", (cell("a", "jan", 1, 0.0),), ("trees ",), "blank or padded"),
        ("", (cell("a", "jan", 1, 0.0),), ("trees",), "blank or padded"),
    ],
)
def test_cells_that_cannot_be_read_as_a_group_are_refused(
    group: str, cells: tuple[CrossedCell, ...], members: tuple[str, ...], match: str
) -> None:
    with pytest.raises(InvalidCrossedUnitsError, match=match):
        CrossedUnits(group=group, members=members, cells=cells)
