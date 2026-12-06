"""A lead held to the spread over turbines: the cells it reads, its rows and its simulation."""

import csv
import json
from datetime import date
from math import exp, log
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.cold_start_reading import pooled
from scripts.fleet_adaptation_reading import verdict_days
from scripts.fleet_cold_start_cells import VERDICT_DAYS
from scripts.fleet_crossed_reading import (
    HELD_LAYOUTS,
    Rows,
    Spreads,
    crossed,
    laid_out,
    rows_read,
    simulated,
    simulation_rows,
)
from scripts.fleet_hours import HELD_UNREAD, axis_of

STARTS = (date(2021, 3, 5), date(2021, 3, 28), date(2021, 7, 1), date(2022, 1, 9))
NO_SPREAD = Spreads(turbines=0.0, months=0.0, starts=0.0, windows=0.0, members=0.0, fits=0.0)
SIX = ("1", "2", "3", "4", "5", "6")


def written(
    directory: Path,
    farm: str,
    errors: dict[str, dict[str, float]],
    *,
    starts: tuple[date, ...] = STARTS,
) -> None:
    """Cells whose answers miss a target of nought by ``errors[answer][turbine]`` everywhere."""
    turbines = sorted(next(iter(errors.values())))
    for number in VERDICT_DAYS:
        with (directory / f"answers-{farm}-N{number}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ("window", "axis", "channel", "target_mean", *(f"mean_{a}" for a in errors))
            )
            for start in starts:
                for turbine in turbines:
                    for channel in (0, 1):
                        writer.writerow(
                            (
                                100 + number,
                                axis_of(turbine, start),
                                channel,
                                "0",
                                *(f"{errors[a][turbine]:.9g}" for a in errors),
                            )
                        )


def comparison(name: str, against: list[str], more: str = "") -> str:
    """A comparison of the answer ``fit`` on the farm written, as a file of rows states it."""
    return (
        f'[[row.comparison]]\nname = "{name}"\n[[row.comparison.group]]\nfarm = "farm"\n'
        f'cells = "CELLS"\nkinds = ["answers"]\nof = "fit"\nagainst = {json.dumps(against)}\n{more}'
    )


def row(name: str, *comparisons: str, verdict: bool = True) -> str:
    return f'[[row]]\nname = "{name}"\n{"" if verdict else "verdict = false\n"}' + "".join(
        comparisons
    )


def rows_file(directory: Path, body: str) -> Rows:
    return Rows.parsed(body.replace("CELLS", str(directory)))


def number(read: dict[str, object], column: str) -> float:
    value = read[column]
    assert isinstance(value, float)
    return value


ONE_ROW = "resamples = 200\n" + row(
    "a new turbine", comparison("against the trees", ["trees", "ridge"])
)
TWO_ROWS = (
    "resamples = 200\n"
    + row(
        "leads both",
        comparison("against the trees", ["trees"]),
        comparison("against the zero-shot model", ["zero"]),
    )
    + row(
        "leads one alone",
        comparison("against the trees", ["trees"]),
        comparison("against the ridge", ["ridge"]),
    )
)


def test_the_windows_become_cells_of_a_turbine_in_the_month_of_a_start(tmp_path: Path) -> None:
    written(tmp_path, "farm", {"fit": {"1": 0.1, "2": 0.4}, "trees": {"1": 0.2, "2": 0.2}})
    day = pooled(verdict_days(tmp_path, "farm", ["answers"]))

    units, windows, left_out = crossed(day, "farm", "fit", ["trees"])

    # Two starts of March 2021 share a month; a window is one turbine's hour of a start's day.
    assert [str(unit) for unit in units.units] == ["1", "2"]
    assert units.occasions == ("2021-03", "2021-07", "2022-01")
    assert windows == 2 * len(STARTS) * len(VERDICT_DAYS)
    assert left_out == ()
    march = next(c for c in units.cells if (str(c.unit), c.occasion) == ("2", "2021-03"))
    assert march.windows == 2 * len(VERDICT_DAYS)
    # The loss is squared: 0.4 against 0.2 is a ratio of four in every window.
    assert list(march.sums) == pytest.approx([march.windows * log(4.0)])


def test_a_window_an_answer_hits_exactly_is_left_out_and_counted(tmp_path: Path) -> None:
    errors = {
        "fit": {"1": 0.0, "2": 0.4, "3": 0.4},
        "trees": dict.fromkeys(("1", "2", "3"), 0.2),
    }
    written(tmp_path, "farm", errors)
    day = pooled(verdict_days(tmp_path, "farm", ["answers"]))
    hit = f"{len(STARTS) * len(VERDICT_DAYS)} windows hit exactly"

    units, windows, left_out = crossed(day, "farm", "fit", ["trees"])
    (read,), _ = rows_read(
        rows_file(tmp_path, row("a new turbine", comparison("against the trees", ["trees"])))
    )

    assert [str(unit) for unit in units.units] == ["2", "3"]
    assert windows == 2 * len(STARTS) * len(VERDICT_DAYS)
    assert left_out == (hit,)
    assert read["left_out"] == f"farm: {hit}"


def test_a_comparison_that_reads_no_cell_is_refused(tmp_path: Path) -> None:
    written(tmp_path, "farm", {"fit": {"1": 0.1}, "trees": {"1": 0.2}})
    day = pooled(verdict_days(tmp_path, "farm", ["answers"]))

    with pytest.raises(ValueError, match="reads no cell"):
        crossed(day, "farm", "absent", ["trees"])


def test_a_bar_member_no_file_answers_is_refused_and_not_dropped(tmp_path: Path) -> None:
    # Misspelt, the ridge would leave the bar to the trees alone and the lead would grow.
    errors = {
        "fit": {"1": 0.1, "2": 0.1},
        "trees": {"1": 0.2, "2": 0.2},
        "ridge": {"1": 0.09, "2": 0.09},
    }
    written(tmp_path, "farm", errors)
    day = pooled(verdict_days(tmp_path, "farm", ["answers"]))

    with pytest.raises(ValueError, match=r"no file answers the bar's \['rigde'\]"):
        crossed(day, "farm", "fit", ["trees", "rigde"])
    # So would a bar named whole that lacks the member it adds to the fleet reading's.
    with pytest.raises(ValueError, match=r"the bar's \['other_farm_nbm_trees_until2020'\]"):
        crossed(day, "farm", "fit", ["normal behaviour without the farm, other farm's trees"])
    # The fleet reading's own members stand in as far as the files hold them: here the ridge.
    units, _, _ = crossed(day, "farm", "fit", ["trees", "normal behaviour without the farm"])
    assert units.members == ("trees", "ridge")


def test_a_row_reads_the_ratio_at_the_member_led_least_with_each_turbine_beside(
    tmp_path: Path,
) -> None:
    # Squared, the fit's 0.1 is a quarter of the trees' 0.2 and 0.16 of the ridge's 0.25 on
    # turbine 1, and the trees are led least over the farm.
    errors = {
        "fit": {"1": 0.1, "2": 0.1, "3": 0.1},
        "trees": {"1": 0.2, "2": 0.125, "3": 0.2},
        "ridge": {"1": 0.25, "2": 0.25, "3": 0.25},
    }
    written(tmp_path, "farm", errors)

    rows, units = rows_read(rows_file(tmp_path, "repeat_spread = 0.02\nrepeats = 2\n" + ONE_ROW))

    (read,) = rows
    assert (read["row"], read["comparison"], read["units"], read["degrees"]) == (
        "a new turbine",
        "against the trees",
        3,
        2,
    )
    assert read["members"] == "farm: trees"
    assert read["ratio"] == pytest.approx(exp((2 * log(0.25) + log(0.64)) / 3))
    assert [(u["farm"], u["turbine"], u["ratio"]) for u in units] == [
        ("farm", "1", pytest.approx(0.25)),
        ("farm", "2", pytest.approx(0.64)),
        ("farm", "3", pytest.approx(0.25)),
    ]
    # No occasion moves anything here; the turbines' logarithms lie log 2.56 apart, two alike,
    # and the fits' spread is that of a mean of two.
    assert read["occasions_sd"] == pytest.approx(0.0, abs=1e-9)
    assert read["units_sd"] == pytest.approx(log(2.56) / 3)
    assert read["repeats_sd"] == pytest.approx(0.02 / 2**0.5)
    assert number(read, "low") < number(read, "ratio") < number(read, "high")


def test_a_row_stands_only_where_every_one_of_its_comparisons_does(tmp_path: Path) -> None:
    # The fit leads the trees and the zero-shot model on every turbine, by a little more or
    # less, and trails the ridge.
    errors = {
        "fit": dict(zip(SIX, (0.098, 0.1, 0.102, 0.099, 0.101, 0.1), strict=True)),
        "trees": dict.fromkeys(SIX, 0.2),
        "zero": dict.fromkeys(SIX, 0.105),
        "ridge": dict.fromkeys(SIX, 0.09),
    }
    written(tmp_path, "farm", errors)

    rows, _ = rows_read(rows_file(tmp_path, TWO_ROWS))

    by_name = {(r["row"], r["comparison"]): r for r in rows}
    # A quarter of the trees' loss is a gain of more than a fifth; 0.91 of the zero-shot
    # model's is a lead and no such gain. Each comparison reads its own.
    assert [
        (by_name[("leads both", name)]["lead"], by_name[("leads both", name)]["gain"])
        for name in ("against the trees", "against the zero-shot model")
    ] == [(True, True), (True, False)]
    # The row that trails the ridge claims nothing, its gain on the trees included.
    assert [
        (by_name[("leads one alone", name)]["lead"], by_name[("leads one alone", name)]["gain"])
        for name in ("against the trees", "against the ridge")
    ] == [(False, False), (False, False)]
    assert number(by_name[("leads one alone", "against the ridge")], "p_lead") > 0.99


def test_a_gain_needs_the_whole_interval_at_the_familys_level_under_the_least_gain(
    tmp_path: Path,
) -> None:
    # 0.78 of the trees' loss on average, but the turbines range from 0.6 to 1.0.
    turbines = ("1", "2", "3", "4")
    wide = dict(zip(turbines, (0.2 * 0.6**0.5, 0.2 * 0.7**0.5, 0.2 * 0.9**0.5, 0.2), strict=True))
    written(
        tmp_path,
        "farm",
        {"fit": wide, "trees": dict.fromkeys(turbines, 0.2), "ridge": dict.fromkeys(turbines, 0.5)},
    )

    (read,), _ = rows_read(rows_file(tmp_path, ONE_ROW))

    assert number(read, "ratio") < 0.8
    assert number(read, "high") > 0.8
    assert read["gain"] is False


def test_an_answer_declared_as_a_mean_is_read_as_the_mean_of_its_fits(tmp_path: Path) -> None:
    # Two fits that miss by 0.1 and 0.3 average to the trees' 0.2 on every turbine.
    errors = {
        "one": dict.fromkeys(SIX, 0.1),
        "two": dict.fromkeys(SIX, 0.3),
        "trees": dict.fromkeys(SIX, 0.2),
    }
    written(tmp_path, "farm", errors)
    means = '[row.comparison.group.means]\nfit = ["one", "two"]\n'

    (read,), _ = rows_read(
        rows_file(tmp_path, row("a mean", comparison("against the trees", ["trees"], means)))
    )

    assert read["ratio"] == pytest.approx(1.0)


def test_a_file_that_declares_no_readable_row_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="rows are declared"):
        Rows.parsed("resamples = 10")
    with pytest.raises(ValueError, match="rows are declared"):
        Rows.parsed('[row]\nname = "one table"')
    with pytest.raises(ValueError, match="a row is declared as a table"):
        Rows.parsed('row = ["one"]')
    with pytest.raises(ValueError, match="a row twice"):
        rows_file(tmp_path, ONE_ROW + ONE_ROW[ONE_ROW.index("[[row]]") :])
    with pytest.raises(ValueError, match="carries a verdict"):
        rows_file(
            tmp_path, ONE_ROW.replace('name = "a new turbine"', 'name = "x"\nverdict = false')
        )


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('name = "a new turbine"', 'name = "a new turbine"\nverdit = false', "unknown .'verdit'"),
        ('name = "a new turbine"', 'name = "a new turbine"\nverdict = "false"', "true or false"),
        ('name = "a new turbine"\n', "", r"a row lacks \['name'\]"),
        ('name = "a new turbine"', "name = 5", "name is a text"),
        ('name = "against the trees"', 'name = "against the trees"\nlevel = 1', "unknown .'level'"),
        (ONE_ROW[ONE_ROW.index("[[row.comparison]]") :], "comparison = []", "the comparisons of"),
        (ONE_ROW[ONE_ROW.index("[[row.comparison.group]]") :], "", r"lacks \['group'\]"),
        (
            ONE_ROW[ONE_ROW.index("[[row.comparison]]") :],
            2 * ONE_ROW[ONE_ROW.index("[[row.comparison]]") :],
            "a comparison twice",
        ),
        ('kinds = ["answers"]', 'kinds = ["answers"]\nhourley = "x"', "unknown .'hourley'"),
        ('kinds = ["answers"]', 'kinds = "answers"', "kinds is a list of texts"),
        ('of = "fit"\n', "", r"lacks \['of'\]"),
        ('of = "fit"\n', 'of = "fit"\nmeans = []\n', "means is a table"),
    ],
)
def test_a_table_that_is_not_laid_out_as_a_row_is_refused(
    tmp_path: Path, old: str, new: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        rows_file(tmp_path, ONE_ROW.replace(old, new))


@pytest.mark.parametrize(
    ("setting", "match"),
    [
        ("resample = 10", "no reading knows: resample"),
        ('resamples = "200"', "resamples is a whole number"),
        ("seed = 1.5", "seed is a whole number"),
        ("repeats = true", "repeats is a whole number"),
        ('alpha = "0.025"', "alpha is a number"),
        ("repeats = 0", "out of range"),
        ("repeat_spread = -0.1", "out of range"),
        ("alpha = 0.5", "alpha must lie"),
        ("least_gain = 1.5", "least_gain must lie"),
        ("resamples = 1", "two resamples"),
    ],
)
def test_a_setting_of_another_kind_or_out_of_range_is_refused(
    tmp_path: Path, setting: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        rows_file(tmp_path, ONE_ROW.replace("resamples = 200", setting))


def test_the_settings_reach_the_bootstrap_and_the_rules(tmp_path: Path) -> None:
    rows = rows_file(
        tmp_path, "repeat_spread = 0.02\nrepeats = 2\nalpha = 0.01\nleast_gain = 0.7\n" + ONE_ROW
    )

    assert rows.bootstrap.repeat_variance == pytest.approx(0.0002)
    assert rows.bootstrap.resamples == 200
    assert (rows.rules.alpha, rows.rules.least_gain) == (0.01, 0.7)


def test_the_windows_of_hours_a_record_stood_still_are_left_out_and_counted(tmp_path: Path) -> None:
    written(tmp_path, "farm", {"fit": {"1": 0.1, "2": 0.4}, "trees": {"1": 0.2, "2": 0.2}})
    hourly = tmp_path / "hourly"
    hourly.mkdir()
    # Turbine 2's record repeats itself at the hour the cells of day 7 read (window 107).
    for turbine, last in (("1", 3.0), ("2", 2.0)):
        means = np.asarray([[1.0], [2.0], [last]], dtype=np.float32)
        np.savez(hourly / f"hourly-{turbine}.npz", hours=np.asarray([105, 106, 107]), means=means)
    stated = row(
        "a new turbine", comparison("against the trees", ["trees"], f'hourly = "{hourly}"')
    )

    (read,), units = rows_read(rows_file(tmp_path, stated))

    # One window a start of turbine 2 is gone; turbine 1 keeps every one of its own.
    assert read["left_out"] == f"farm: {len(STARTS)} windows of hours the record stood still"
    assert read["windows"] == 2 * len(STARTS) * len(VERDICT_DAYS) - len(STARTS)
    assert [u["turbine"] for u in units] == ["1", "2"]


def test_a_family_holds_each_row_to_a_stricter_level_than_the_row_alone(tmp_path: Path) -> None:
    # Three turbines at log ratios of -0.75 give or take 0.1732: a standard error of 0.1 at two
    # degrees, 7.5 of them under nought and 5.27 under the least gain. Alone the upper edge
    # lies 4.303 of them up, at 0.73; in a family of two 6.205 up, at 0.88. Against the ridge
    # the fit loses.
    turbines = ("1", "2", "3")
    logs = (-0.75 - 0.1732, -0.75, -0.75 + 0.1732)
    errors = {
        "fit": {t: 0.2 * exp(v / 2) for t, v in zip(turbines, logs, strict=True)},
        "trees": dict.fromkeys(turbines, 0.2),
        "ridge": dict.fromkeys(turbines, 0.05),
    }
    written(tmp_path, "farm", errors)

    def family(verdict: bool) -> list[dict[str, object]]:
        stated = (
            "resamples = 200\n"
            + row("narrow", comparison("against the trees", ["trees"]))
            + row("other", comparison("against the ridge", ["ridge"]), verdict=verdict)
        )
        return rows_read(rows_file(tmp_path, stated))[0]

    in_family, alone = family(True), family(False)

    assert number(in_family[0], "p_lead") == pytest.approx(0.0087, abs=2e-4)
    assert number(in_family[0], "p_gain") == pytest.approx(0.0171, abs=2e-4)
    assert number(in_family[0], "high") == pytest.approx(exp(-0.75 + 0.4303), abs=1e-3)
    # The lead stands at half the level too, but the gain is read at the family's level.
    assert (in_family[0]["lead"], in_family[0]["gain"]) == (True, False)
    assert (in_family[1]["lead"], in_family[1]["gain"]) == (False, False)
    # Beside a row that carries no verdict it is a family of one, and the gain stands.
    assert (alone[0]["lead"], alone[0]["gain"]) == (True, True)
    assert (alone[1]["lead"], alone[1]["gain"]) == ("descriptive", "descriptive")


def test_the_layouts_hold_the_turbines_and_months_a_held_out_reading_has() -> None:
    held = {t for farms in HELD_LAYOUTS.values() for turbines in farms.values() for t in turbines}
    senvion = laid_out(HELD_LAYOUTS["senvion"])
    whole, short = senvion["penmanshiel"]["11"], senvion["penmanshiel"]["05"]

    assert held == set(HELD_UNREAD)
    # Starts every 35 days through two years, their first month inside them; a turbine that
    # holds February to December 2023 alone starts in February to November.
    assert (len(whole), len(short)) == (20, 9)
    assert {month[:4] for month, _ in whole} == {"2023", "2024"}
    assert (short[0][0], short[-1][0]) == ("2023-02", "2023-11")
    assert all(windows == 8 * len(VERDICT_DAYS) for _, windows in whole)


def test_a_simulated_reading_without_spread_reads_each_farms_level_exactly() -> None:
    layout = laid_out(HELD_LAYOUTS["senvion"])
    levels = {"kelmarsh": -0.4, "penmanshiel": -0.25}

    made = simulated(layout, levels, "alike", NO_SPREAD, np.random.default_rng(1))

    for group in made:
        read = group.read_under()
        assert read.member == "member 0"
        assert [value for _, value in read.unit_log_ratios] == pytest.approx(
            [levels[group.group]] * len(read.unit_log_ratios)
        )


def test_turbines_of_two_kinds_lie_a_quarter_far_below_and_keep_the_mean() -> None:
    layout = {"farm": {f"t{n}": [("2023-01", 24), ("2023-02", 24)] for n in range(400)}}
    spreads = Spreads(turbines=0.33, months=0.0, starts=0.0, windows=0.0, members=0.0)

    (made,) = simulated(layout, {"farm": 0.0}, "two kinds", spreads, np.random.default_rng(3))

    means = np.asarray([value for _, value in made.read_under().unit_log_ratios])
    low = means < -0.3
    assert 0.18 < low.mean() < 0.32
    assert means.std() == pytest.approx(0.33, rel=0.1)
    assert abs(means.mean()) < 0.05
    with pytest.raises(ValueError, match="differ"):
        simulated(layout, {"farm": 0.0}, "bimodal", spreads, np.random.default_rng(3))


def test_each_spread_of_a_simulated_reading_shows_at_its_stated_size() -> None:
    # One turbine, one start of ten windows in each of 2,000 months; then 2,000 turbines of
    # one month, whose bar's second member lies 0.05 under the first, give or take.
    months = {"farm": {"t": [(f"{2000 + n // 12}-{n % 12 + 1:02d}", 10) for n in range(2000)]}}
    turbines = {"farm": {f"t{n}": [("2023-01", 10)] for n in range(2000)}}

    def cell_means(
        layout: dict[str, dict[str, list[tuple[str, int]]]], spreads: Spreads
    ) -> NDArray[np.float64]:
        (made,) = simulated(layout, {"farm": 0.0}, "alike", spreads, np.random.default_rng(11))
        return np.asarray([cell.sums for cell in made.cells]) / 10

    starts = cell_means(months, Spreads(turbines=0.0, months=0.0, windows=0.0, members=0.0))
    windows = cell_means(months, Spreads(turbines=0.0, months=0.0, starts=0.0, members=0.0))
    members = cell_means(turbines, Spreads(turbines=0.0, months=0.0, starts=0.0, windows=0.0))
    assert starts[:, 0].std() == pytest.approx(0.1, rel=0.06)
    assert windows[:, 0].std() == pytest.approx(0.6 / 10**0.5, rel=0.06)
    apart = members[:, 1] - members[:, 0]
    assert (apart.mean(), apart.std()) == pytest.approx((-0.05, 0.05), rel=0.08)


def test_months_shared_between_farms_move_them_together_as_far_as_they_are_told_to() -> None:
    months = [(f"{2000 + n // 12}-{n % 12 + 1:02d}", 1) for n in range(2000)]
    layout = {"one": {"a": months}, "two": {"b": months}}

    def month_means(between: float) -> list[list[float]]:
        spreads = Spreads(
            turbines=0.0, months=0.2, between_farms=between, starts=0.0, windows=0.0, members=0.0
        )
        made = simulated(
            layout, {"one": 0.0, "two": 0.0}, "alike", spreads, np.random.default_rng(5)
        )
        return [[cell.sums[0] for cell in group.cells] for group in made]

    together, partly = month_means(1.0), month_means(0.2)
    assert together[0] == pytest.approx(together[1])
    assert float(np.corrcoef(partly[0], partly[1])[0, 1]) == pytest.approx(0.2, abs=0.06)
    assert float(np.std(partly[0])) == pytest.approx(0.2, rel=0.06)
    with pytest.raises(ValueError, match="between_farms"):
        month_means(1.5)


def test_the_bars_other_members_lie_under_the_member_led_least() -> None:
    layout = {"farm": {"t1": [("2023-01", 10), ("2023-02", 10)]}}

    (made,) = simulated(layout, {"farm": -0.3}, "alike", NO_SPREAD, np.random.default_rng(1))

    assert [s / 10 for s in made.cells[0].sums] == pytest.approx([-0.3, -0.35, -0.45])


def test_a_simulation_without_spread_confirms_exactly_what_is_true() -> None:
    rows = simulation_rows(
        "hill_of_towie", [0.7, 1.1], "alike", draws=3, resamples=20, seed=1, spreads=NO_SPREAD
    )

    # A lead of 0.7 is confirmed and reaches the least gain, alone and in the family; a loss
    # never is. Nothing spreads, so the upper edge lies at the point.
    assert [r["truth"] for r in rows] == [0.7, 1.1]
    confirmed = [(r["lead"], r["lead_in_family"], r["gain"], r["gain_in_family"]) for r in rows]
    assert confirmed == [(1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)]
    assert [number(r, "upper_over_point") for r in rows] == pytest.approx([1.0, 1.0])
    assert [(r["lead_by_dates"], r["lead_by_turbines"]) for r in rows] == [(1.0, 1.0), (0.0, 0.0)]


def test_the_fits_spread_moves_each_reading_and_is_told_to_the_bootstrap() -> None:
    # Nothing but the fits spreads: a mean of two fits 0.023 apart each lies 0.0163 off, and
    # the interval reaches 2.2622 of that at the ten turbines' nine degrees. A truth that far
    # under one is therefore confirmed in about half the readings.
    spreads = Spreads(turbines=0.0, months=0.0, starts=0.0, windows=0.0, members=0.0)
    reach = 2.2622 * 0.023 / 2**0.5

    (read,) = simulation_rows(
        "hill_of_towie", [exp(-reach)], "alike", draws=60, resamples=20, seed=1, spreads=spreads
    )

    assert number(read, "upper_over_point") == pytest.approx(exp(reach), rel=1e-4)
    assert 0.3 < number(read, "lead") < 0.7


def test_either_spread_alone_confirms_a_lead_that_is_not_there_more_often_than_both() -> None:
    # Turbines that differ and months that move them: no lead is planted, and each spread read
    # alone finds one more often than the two together.
    (read,) = simulation_rows("hill_of_towie", [1.0], "normal", draws=300, resamples=100, seed=1)

    assert number(read, "lead_by_dates") > 2 * number(read, "lead")
    assert number(read, "lead_by_turbines") > number(read, "lead")
    assert number(read, "lead") < 0.05


def test_farms_at_different_levels_spread_the_turbines_read_as_one() -> None:
    (read,) = simulation_rows(
        "senvion", [0.7], "alike", draws=2, resamples=20, seed=1, spreads=NO_SPREAD
    )

    # Kelmarsh's two turbines lie 0.15 under Penmanshiel's four on the log ratio, the mean over
    # the six at the truth: that gap alone widens the interval.
    assert number(read, "upper_over_point") == pytest.approx(
        exp(2.5706 * (0.15**2 * (2 * 16 + 4 * 4) / 36 / 5 / 6) ** 0.5), rel=1e-4
    )
    assert (read["lead"], read["gain"]) == (1.0, 1.0)


def test_the_truth_is_the_mean_over_the_turbines_of_an_unbalanced_layout() -> None:
    # The farms' gap alone puts the upper edge 0.0813 above the mean on the log ratio, 0.1205 at
    # the level a family of four sets. A truth of 0.94 (-0.062) is therefore not confirmed, and
    # would be were the mean a third of the gap under it; 0.905 (-0.100) is confirmed alone and
    # not in the family; at 0.93 (-0.073) the turbines' spread alone, read under Student's t,
    # does not confirm it either, where the normal quantile would. A truth of 0.724 (-0.323)
    # reaches the least gain of 0.8 (-0.223) alone and not in the family.
    near, turbines_alone, further, gaining = simulation_rows(
        "senvion",
        [0.94, 0.93, 0.905, 0.724],
        "alike",
        draws=2,
        resamples=20,
        seed=1,
        spreads=NO_SPREAD,
    )

    assert (near["lead"], near["lead_in_family"]) == (0.0, 0.0)
    assert (turbines_alone["lead"], turbines_alone["lead_by_turbines"]) == (0.0, 0.0)
    assert (further["lead"], further["lead_in_family"]) == (1.0, 0.0)
    assert further["lead_by_dates"] == 1.0
    assert (gaining["gain"], gaining["gain_in_family"]) == (1.0, 0.0)
