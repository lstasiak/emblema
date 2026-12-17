"""The second count reads the declared rows as the reading does, by none of its code."""

import tomllib
from dataclasses import replace
from math import exp, log
from pathlib import Path

import numpy as np
import pytest

from scripts.fleet_cold_start_cells import VERDICT_DAYS
from scripts.fleet_cold_start_reading import OWN_HISTORY
from scripts.fleet_crossed_reading import Rows, rows_read
from scripts.fleet_held_out_recount import OWN_HISTORY as RECOUNTED_ALONE
from scripts.fleet_held_out_recount import Counted, counted, differing
from tests.scripts.test_fleet_held_out_reading import STARTS, cells_written, rows_text


def rows_stated(cells: Path, against: list[str], hourly: Path | None = None) -> str:
    kinds = ["answers", "chronos2", "trees", "a1", "a2"]
    return rows_text(cells, against, ["a1_nbm_own", "a2_nbm_own"], kinds, hourly)


def written(cells: Path) -> None:
    """Two turbines: the fit's two parts, two trees and a ridge of the turbine's own hours."""
    cells_written(cells, "answers", {"ridge": {"1": 0.9, "3": None}})
    cells_written(cells, "chronos2", {"chronos2_nbm_own": {"1": 2.0, "3": 2.0}})
    cells_written(cells, "trees", {"slow": {"1": 1.0, "3": 0.6}, "fast": {"1": 0.7, "3": 1.5}})
    cells_written(cells, "a1", {"a1_nbm_own": {"1": 0.4, "3": 0.5}})
    cells_written(cells, "a2", {"a2_nbm_own": {"1": 0.6, "3": 0.7}})


def loss(error: float) -> float:
    # A window's two channels miss their targets by the error and by one more.
    return (error**2 + (error + 1) ** 2) / 2


def test_the_second_count_gives_the_ratio_the_cells_were_written_to(tmp_path: Path) -> None:
    written(tmp_path)

    (row,) = counted(tomllib.loads(rows_stated(tmp_path, ["slow", "fast", "ridge"])), set())

    # The fit is the mean of its parts, 0.5 and 0.6; the member led least is the one whose
    # mean log ratio over the turbines is largest; the ridge answers one turbine and drops out.
    slow = [log(loss(0.5) / loss(1.0)), log(loss(0.6) / loss(0.6))]
    fast = [log(loss(0.5) / loss(0.7)), log(loss(0.6) / loss(1.5))]
    assert sum(slow) > sum(fast)
    assert row.members == "farm: slow"
    assert row.ratio == pytest.approx(exp(sum(slow) / 2), rel=1e-12)
    assert (row.units, row.windows) == (2, 2 * len(STARTS) * len(VERDICT_DAYS))


def test_the_second_count_agrees_with_the_reading_and_names_a_row_that_does_not(
    tmp_path: Path,
) -> None:
    cells, hourly = tmp_path / "cells", tmp_path / "hourly"
    written(cells)
    hourly.mkdir()
    # Turbine 3's record repeats the hour before at the hour the cells of day 7 read.
    for turbine, last in (("1", 3.0), ("3", 2.0)):
        means = np.asarray([[1.0], [2.0], [last]], dtype=np.float32)
        np.savez(hourly / f"hourly-{turbine}.npz", hours=np.asarray([105, 106, 107]), means=means)
    stated = rows_stated(cells, ["slow", "fast", "ridge"], hourly)

    read, _ = rows_read(Rows.parsed(stated))
    again = counted(tomllib.loads(stated), set())

    as_written = [{k: str(v) for k, v in row.items()} for row in read]
    assert differing(again, as_written) == []
    assert again[0].windows == 2 * len(STARTS) * len(VERDICT_DAYS) - len(STARTS)
    # A member the rule dropped is left out of both; a changed ratio is named.
    without_slow = counted(tomllib.loads(stated), {(cells.name, "farm", "slow")})
    assert without_slow[0].members == "farm: fast"
    (named,) = differing(without_slow, as_written)
    assert named.startswith("a row, against the bar: ")
    assert differing([], as_written) == ["1 comparisons read, 0 counted again"]
    assert RECOUNTED_ALONE == OWN_HISTORY


READ = {
    "row": "a row",
    "comparison": "against the bar",
    "ratio": "0.5",
    "units": "2",
    "windows": "18",
    "members": "farm: slow",
}
AGAIN = Counted("a row", "against the bar", 0.5, 2, 18, "farm: slow")


@pytest.mark.parametrize(
    "again",
    [
        replace(AGAIN, ratio=0.5001),
        replace(AGAIN, units=3),
        replace(AGAIN, windows=17),
        replace(AGAIN, members="farm: fast"),
    ],
)
def test_a_comparison_counted_to_another_ratio_turbines_windows_or_member_is_named(
    again: Counted,
) -> None:
    assert differing([AGAIN], [READ]) == []
    (named,) = differing([again], [READ])
    assert named.startswith("a row, against the bar: 0.5 then, ")


def test_a_comparison_the_reading_does_not_hold_is_named() -> None:
    assert differing([replace(AGAIN, comparison="another")], [READ]) == [
        "a row, another: not in the reading"
    ]


def test_a_column_two_kinds_hold_is_refused_rather_than_laid_twice(tmp_path: Path) -> None:
    written(tmp_path)
    cells_written(tmp_path, "a2", {"a1_nbm_own": {"1": 0.6, "3": 0.7}})

    with pytest.raises(ValueError, match="mean_a1_nbm_own stands in two of"):
        counted(tomllib.loads(rows_stated(tmp_path, ["slow"])), set())
