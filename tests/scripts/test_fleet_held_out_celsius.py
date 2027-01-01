"""The held-out reading's answers are read in degrees as the cells and statistics were written."""

import tomllib
from dataclasses import replace
from math import inf, sqrt
from pathlib import Path

import numpy as np
import pytest

from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics
from emblema.catalog.domain.channels.normalisation import Normalisation
from scripts.fleet_cold_start_cells import VERDICT_DAYS
from scripts.fleet_held_out_celsius import celsius_of, group_celsius, in_celsius, scored_by
from scripts.fleet_held_out_reading import ROWS
from scripts.fleet_held_out_recount import group_cells
from scripts.fleet_hours import SENVION, SIEMENS
from tests.scripts.test_fleet_held_out_reading import (
    STARTS,
    cells_written,
    rows_text,
    target_of,
)

TO_DEVIATION = 1.4826
WINDOWS = len(STARTS) * len(VERDICT_DAYS)
TREES: dict[str, dict[str, float | None]] = {
    "slow": {"1": 1.0, "3": 0.55},
    "fast": {"1": 0.7, "3": 1.5},
    "gappy": {"1": 0.8, "3": None},
}


def robust(mad: float, bound: float = 100.0) -> ChannelStatistics:
    return ChannelStatistics(
        50, 1.0, 4.0, Normalisation.ROBUST, median=1.5, mad=mad, bound=bound, floor=0.05
    )


def scores_stated(first: float = 1.0) -> dict[str, ChannelStatistics]:
    """A farm's statistics: the first temperature deviates by ``first`` degrees, the next by two."""
    scores = {c: robust(1.0) for c in SIEMENS.channels}
    scores[SIEMENS.targets[0]] = robust(first)
    scores[SIEMENS.targets[1]] = robust(2.0)
    return scores


def written(cells: Path, farm: str = "farm", channels: int = 2) -> None:
    """Two turbines: the fit's two parts, three trees and a ridge that answers one turbine.

    The fit reads under its target on turbine 3, and one tree answers turbine 1 alone.
    """
    ridge: dict[str, dict[str, float | None]] = {"ridge": {"1": 0.9, "3": None}}
    cells_written(cells, "answers", ridge, farm=farm, channels=channels)
    cells_written(cells, "trees", TREES, farm=farm, channels=channels)
    for part, errors in (("a1", {"1": 0.4, "3": -0.5}), ("a2", {"1": 0.6, "3": -0.7})):
        answers: dict[str, dict[str, float | None]] = {f"{part}_nbm_own": dict(errors)}
        cells_written(cells, part, answers, farm=farm, channels=channels)


def rows_stated(
    cells: Path, hourly: Path | None = None, against: tuple[str, ...] = ("slow", "fast", "ridge")
) -> str:
    parts, kinds = ["a1_nbm_own", "a2_nbm_own"], ["answers", "trees", "a1", "a2"]
    return rows_text(cells, list(against), parts, kinds, hourly)


def hours_written(hourly: Path) -> Path:
    """Two turbines' hours, none repeating the one before."""
    hourly.mkdir()
    for turbine in ("1", "3"):
        means = np.asarray([[1.0], [2.0], [3.0]], dtype=np.float32)
        np.savez(hourly / f"hourly-{turbine}.npz", hours=np.asarray([10, 11, 12]), means=means)
    return hourly


def test_a_score_is_turned_into_degrees_by_its_channels_own_statistics() -> None:
    scores = scores_stated()
    third, fourth, fifth = SIEMENS.targets[2:5]
    scores |= {third: robust(0.0), fourth: robust(0.01), fifth: robust(1.0, bound=7.0)}
    scores[SIEMENS.targets[5]] = ChannelStatistics(50, 1.0, 3.0)

    slopes, bounds = celsius_of(scores, SIEMENS)

    # A deviation that vanishes gives way to the standard one, and one under the floor to the
    # floor's share of it: the statistics' own rule, not a product written here.
    assert slopes[:6] == pytest.approx([TO_DEVIATION, 2 * TO_DEVIATION, 4.0, 0.2, TO_DEVIATION, 3])
    assert slopes[6:] == pytest.approx(TO_DEVIATION)
    assert len(slopes) == len(bounds) == len(SIEMENS.targets)
    # A standard score has no bound.
    assert list(bounds[:6]) == [100.0, 100.0, 100.0, 100.0, 7.0, inf]


def test_a_temperature_whose_score_is_no_line_is_refused() -> None:
    scores = scores_stated()
    knots = tuple(float(k) for k in range(1001))
    ranked = ChannelStatistics(10, 500.0, 300.0, Normalisation.QUANTILE, quantiles=knots)
    scores[SIEMENS.targets[3]] = ranked

    with pytest.raises(ValueError, match=rf"\['{SIEMENS.targets[3]}'\] are not scored affinely"):
        celsius_of(scores, SIEMENS)


def test_a_farms_side_reads_in_degrees_what_its_cells_were_written_to(tmp_path: Path) -> None:
    written(tmp_path)
    (row,) = tomllib.loads(rows_stated(tmp_path))["row"]
    found = group_cells(row["comparison"][0]["group"][0], set())

    side = group_celsius(found, "slow", np.asarray([2.0, 3.0]), np.asarray([3.0, inf]))

    # The fit, the mean of its parts, reads 0.5 over its target on turbine 1 and 0.6 under it
    # on turbine 3, and one more on the second channel; a score is two degrees on the first
    # channel and three on the second. The slow trees read 1.0 and 0.55 over.
    fit = [0.5 * 2, 1.5 * 3, 0.6 * 2, 0.4 * 3]
    slow = [1.0 * 2, 2.0 * 3, 0.55 * 2, 1.55 * 3]
    assert (side["farm"], side["member"], side["cells"]) == ("farm", "slow", 4 * WINDOWS)
    assert side["answer_mae"] == pytest.approx(sum(fit) / 4)
    assert side["member_mae"] == pytest.approx(sum(slow) / 4)
    assert side["answer_rmse"] == pytest.approx(sqrt(sum(e**2 for e in fit) / 4))
    assert side["member_rmse"] == pytest.approx(sqrt(sum(e**2 for e in slow) / 4))
    assert side["answer_median"] == pytest.approx(1.2)
    assert side["member_median"] == pytest.approx((slow[0] + slow[3]) / 2)
    # Nearer on both channels of turbine 1 and on the second of turbine 3.
    assert side["nearer"] == pytest.approx(0.75)
    # In scores, as the reading's loss is: no degree enters.
    scores = sum(e**2 for e in (0.5, 1.5, 0.6, 0.4)) / sum(e**2 for e in (1.0, 2.0, 0.55, 1.55))
    assert side["squared_ratio"] == pytest.approx(scores)
    # 36 cells: the hundredth missed most is one cell, the fit's largest miss in degrees.
    assert side["largest_hundredth"] == pytest.approx(max(fit) ** 2 / (sum(fit_squares(fit))))
    # The first channel's score is held to 3.0, the second's to nothing.
    at_bound = sum(
        abs(target_of(at + day, place, 0)) >= 3.0
        for day in VERDICT_DAYS
        for at in range(len(STARTS))
        for place in range(2)
    )
    assert 0 < at_bound < 2 * WINDOWS
    assert side["at_bound"] == at_bound


def fit_squares(misses: list[float]) -> list[float]:
    """Every cell's squared miss: each of a window's misses once a window."""
    return [e**2 for e in misses for _ in range(WINDOWS)]


def test_the_hundredth_missed_most_is_as_many_cells_as_a_hundredth_holds(tmp_path: Path) -> None:
    written(tmp_path, channels=12)
    (row,) = tomllib.loads(rows_stated(tmp_path))["row"]
    found = group_cells(row["comparison"][0]["group"][0], set())

    side = group_celsius(found, "slow", np.ones(12), np.full(12, inf))

    # 216 cells, so two: every window holds the largest miss once, on turbine 1's last
    # channel, and the two cells missed most are two of those.
    misses = [abs(error + channel) for error in (0.5, -0.6) for channel in range(12)]
    assert side["cells"] == 24 * WINDOWS == 216
    assert side["largest_hundredth"] == pytest.approx(2 * 11.5**2 / sum(fit_squares(misses)))


def test_a_cell_some_member_does_not_answer_is_read_for_none(tmp_path: Path) -> None:
    written(tmp_path)
    (row,) = tomllib.loads(rows_stated(tmp_path, against=("slow", "gappy")))["row"]
    found = group_cells(row["comparison"][0]["group"][0], set())

    side = group_celsius(found, "slow", np.asarray([2.0, 3.0]), np.full(2, inf))

    # One tree answers turbine 1 alone, so the bar and the fit are read there alone.
    assert side["cells"] == 2 * WINDOWS
    assert side["answer_mae"] == pytest.approx((0.5 * 2 + 1.5 * 3) / 2)
    assert side["member_mae"] == pytest.approx((1.0 * 2 + 2.0 * 3) / 2)


def test_a_member_the_cells_were_not_read_with_is_refused(tmp_path: Path) -> None:
    written(tmp_path)
    (row,) = tomllib.loads(rows_stated(tmp_path))["row"]
    found = group_cells(row["comparison"][0]["group"][0], set())
    ones = np.ones(2)

    # The ridge answers one turbine of two, so the bar was read without it.
    with pytest.raises(ValueError, match=r"ridge is no member read on farm: \['slow', 'fast'\]"):
        group_celsius(found, "ridge", ones, ones)
    with pytest.raises(ValueError, match="no cell of farm was read"):
        group_celsius(replace(found, cells=np.zeros_like(found.cells)), "slow", ones, ones)


def test_every_comparison_the_reading_read_is_a_line_a_farm_in_its_own_degrees(
    tmp_path: Path,
) -> None:
    cells = tmp_path / "cells"
    here, there = hours_written(tmp_path / "here"), hours_written(tmp_path / "there")
    written(cells)
    written(cells, farm="other")
    stated = rows_stated(cells, here)
    second = stated[
        stated.index("[[row.comparison.group]]") : stated.index("[row.comparison.group.means]")
    ]
    second = second.replace('farm = "farm"', 'farm = "other"').replace(str(here), str(there))
    rows = tomllib.loads(
        stated + second + 'means = { fit_nbm_own = ["a1_nbm_own", "a2_nbm_own"] }\n'
    )
    read = {"row": "a row", "comparison": "against the bar", "members": "farm: slow; other: fast"}
    scores = {str(here): (scores_stated(), SIEMENS), str(there): (scores_stated(3.0), SIEMENS)}

    one, other = in_celsius(rows, [read], set(), scores)

    assert (one["row"], one["comparison"]) == (other["row"], other["comparison"])
    assert (one["farm"], one["member"]) == ("farm", "slow")
    assert (other["farm"], other["member"]) == ("other", "fast")
    # Each farm's own statistics reach its cells: the first channel's deviation is one degree
    # here and three there, the second's two on both.
    fit = np.asarray([0.5, 1.5 * 2, 0.6, 0.4 * 2]) * TO_DEVIATION
    assert one["answer_mae"] == pytest.approx(fit.mean())
    fit_there = np.asarray([0.5 * 3, 1.5 * 2, 0.6 * 3, 0.4 * 2]) * TO_DEVIATION
    fast_there = np.asarray([0.7 * 3, 1.7 * 2, 1.5 * 3, 2.5 * 2]) * TO_DEVIATION
    assert other["answer_mae"] == pytest.approx(fit_there.mean())
    assert other["member_mae"] == pytest.approx(fast_there.mean())
    # A row the check left unread is in the rows and not in the reading: no line.
    assert in_celsius(rows, [], set(), scores) == []
    # A member the check's rule dropped is not the member read.
    with pytest.raises(ValueError, match="slow is no member read on farm"):
        in_celsius(rows, [read], {(cells.name, "farm", "slow")}, scores)
    with pytest.raises(ValueError, match="the rows state no"):
        in_celsius(rows, [read | {"comparison": "another"}], set(), scores)
    with pytest.raises(ValueError, match=f"no statistics are known for {there}"):
        in_celsius(rows, [read], set(), {str(here): scores[str(here)]})
    with pytest.raises(ValueError, match="the reading names no member of a row for other"):
        in_celsius(rows, [read | {"members": "farm: slow"}], set(), scores)


def test_every_directory_of_hours_the_rows_name_has_its_statistics_and_layout() -> None:
    rows = tomllib.loads(ROWS.read_text())
    named = {
        (str(group["hourly"]), str(group["farm"]))
        for row in rows["row"]
        for comparison in row["comparison"]
        for group in comparison["group"]
    }

    known = scored_by()

    assert {hourly for hourly, _ in named} == set(known)
    for hourly, farm in named:
        units, layout = known[hourly]
        assert layout is (SIEMENS if farm == "hill_of_towie" else SENVION)
        assert farm in units.name or units.name == "statistics.json"
        assert units.parent.name == ("publish" if layout is SENVION else farm)
