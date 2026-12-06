r"""A lead on turbines read as new, held to the spread over the turbines as well as their starts.

``fleet_adaptation_reading.py`` draws the starts' dates again, which says how the same turbines
would read in other weeks and nothing about another turbine. Where a reading holds a handful of
turbines, this one reads each declared row by the package's bootstrap over crossed units
(``emblema.evaluation.domain.statistics.crossed_unit_bootstrap``): the unit is the turbine, the
occasion the calendar month of a start, shared by every farm read in it, and a row's farms are
groups, each with its own bar. A row may hold several comparisons that must all hold, as a lead
over a bar and over the zero-shot model. The rows that carry a verdict are one family, judged by
the package's rules (``crossed_unit_rules``); a row declared with ``verdict = false`` is read
beside them and says so.

``read`` takes a file of rows; every setting above the rows is optional:

    resamples = 10000
    seed = 1
    alpha = 0.025              # one-sided, for the family
    least_gain = 0.8
    repeat_spread = 0.023      # one fit's standard deviation of the log ratio
    repeats = 2                # fits whose mean the answer is

    [[row]]
    name = "a new turbine, from the start"
    [[row.comparison]]
    name = "against the trees with the turbine's history"
    [[row.comparison.group]]
    farm = "kelmarsh"
    cells = "data/report/.../cells"
    kinds = ["answers", "trees", "s1", "s2"]
    hourly = "data/report/.../hourly/kelmarsh"   # optional: hours its record stood still go
    of = "s_nbm_own"
    against = ["fleet_nbm_trees_ridge", "fleet_nbm_trees"]
    [row.comparison.group.means]
    s_nbm_own = ["s1_nbm_own", "s2_nbm_own"]

    uv run scripts/fleet_crossed_reading.py read --rows FILE --out DIR

``simulate`` plants a known lead on the layout a reading will have and counts how often the
interval confirms it:

    uv run scripts/fleet_crossed_reading.py simulate --layout senvion --truth 1.0 0.8 \
        --turbines normal [--turbine-spread 0.105] [--between-farms 0] [--family 4] \
        [--draws 1000] [--resamples 500] [--seed 1] --out DIR

Writes ``rows.csv`` and ``units.csv``, or ``simulated-<layout>-<turbines>-<spread>-<between>.csv``.
"""

import argparse
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from math import exp, log
from pathlib import Path
from statistics import NormalDist
from typing import Any, Self

import numpy as np

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.evaluation.domain.identifiers import UnitKey  # noqa: E402
from emblema.evaluation.domain.statistics.crossed_unit_bootstrap import (  # noqa: E402
    CrossedUnitBootstrap,
)
from emblema.evaluation.domain.statistics.crossed_unit_reading import (  # noqa: E402
    CrossedUnitReading,
)
from emblema.evaluation.domain.statistics.crossed_unit_rules import (  # noqa: E402
    CrossedUnitRules,
)
from emblema.evaluation.domain.statistics.crossed_units import (  # noqa: E402
    CrossedCell,
    CrossedUnits,
)
from emblema.evaluation.domain.statistics.student_t import StudentT  # noqa: E402
from scripts.cold_start_reading import Day, pooled  # noqa: E402
from scripts.fleet_adaptation_reading import (  # noqa: E402
    BARS,
    verdict_days,
    widened,
    with_means,
)
from scripts.fleet_cold_start_cells import (  # noqa: E402
    FIRST_MONTH,
    VERDICT_DAYS,
    Years,
    farm_seed,
    systematic_starts,
)
from scripts.fleet_cold_start_reading import (  # noqa: E402
    NBM_ALONE,
    Comparison,
    compared_windows,
    without_standing,
)
from scripts.fleet_hours import parsed_axis  # noqa: E402
from scripts.history_forecast_reading import markdown, write  # noqa: E402

ROW_COLUMNS = (
    "row",
    "comparison",
    "units",
    "degrees",
    "windows",
    "ratio",
    "low",
    "high",
    "p_lead",
    "p_gain",
    "lead",
    "gain",
    "occasions_sd",
    "units_sd",
    "repeats_sd",
    "members",
    "left_out",
)
UNIT_COLUMNS = ("row", "comparison", "farm", "turbine", "ratio")
SIMULATED_COLUMNS = (
    "layout",
    "turbines",
    "turbine_spread",
    "between_farms",
    "truth",
    "draws",
    "lead",
    "lead_in_family",
    "gain",
    "gain_in_family",
    "upper_over_point",
    "lead_by_dates",
    "lead_by_turbines",
)
# The years a held-out reading's starts lie in, and where the layouts' turbines stop short:
# nine of Penmanshiel's turbines, 05 and 09 among those held out, hold only February to
# December 2023.
HELD_YEARS = Years(date(2023, 1, 1), date(2025, 1, 1))
SHORT_YEARS = Years(date(2023, 2, 1), date(2024, 1, 1))
HELD_LAYOUTS: Mapping[str, Mapping[str, Mapping[str, Years]]] = {
    "senvion": {
        "kelmarsh": {"2": HELD_YEARS, "6": HELD_YEARS},
        "penmanshiel": {
            "05": SHORT_YEARS,
            "09": SHORT_YEARS,
            "11": HELD_YEARS,
            "12": HELD_YEARS,
        },
    },
    "hill_of_towie": {
        "hill_of_towie": {f"T{n:02d}": HELD_YEARS for n in (2, 3, 8, 9, 11, 12, 14, 15, 16, 21)}
    },
}
# The settings a file of rows may state, and whether each is a whole number.
SETTINGS = {
    "resamples": True,
    "seed": True,
    "alpha": False,
    "least_gain": False,
    "repeat_spread": False,
    "repeats": True,
}
# How the turbines of a simulated farm differ: not at all, normally, or as two kinds, a quarter
# of them far below the rest, which is how one validation row read.
TURBINE_KINDS = ("alike", "normal", "two kinds")


def month_of(start: date) -> str:
    return f"{start:%Y-%m}"


@dataclass(frozen=True)
class Group:
    """One farm's side of a comparison: its cells, the answer and the bar's members.

    With ``hourly``, the turbines' hourly means, the windows of hours a record stood still are
    left out and counted.
    """

    farm: str
    cells: Path
    kinds: tuple[str, ...]
    of: str
    against: tuple[str, ...]
    means: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    hourly: Path | None = None


@dataclass(frozen=True)
class Row:
    """A declared row: comparisons that must all hold, each over one or several farms.

    A row without a verdict is read beside the family and takes no part in its correction.
    """

    name: str
    comparisons: tuple[tuple[str, tuple[Group, ...]], ...]
    verdict: bool = True


@dataclass(frozen=True)
class Rows:
    """A reading's rows, the bootstrap they are read by and the rules they are judged by."""

    rows: tuple[Row, ...]
    bootstrap: CrossedUnitBootstrap
    rules: CrossedUnitRules

    @classmethod
    def parsed(cls, text: str) -> Self:
        """The rows a file declares.

        Raises:
            ValueError: If the file does not declare rows as the module's docstring lays them
                out, declares one twice or none that carries a verdict, or states a setting of
                another kind or out of range.
        """
        stated = tomllib.loads(text)
        rows = []
        for row in _tables(stated.pop("row", None), "rows"):
            _held(row, "a row", required=("name", "comparison"), optional=("verdict",))
            name = _text(row, "name", "a row")
            verdict = row.get("verdict", True)
            if not isinstance(verdict, bool):
                raise ValueError(f"{name}: verdict is true or false, not {verdict!r}")
            comparisons = []
            for one in _tables(row["comparison"], f"the comparisons of {name}"):
                _held(one, f"a comparison of {name}", required=("name", "group"))
                farms = _tables(one["group"], f"the farms of a comparison of {name}")
                comparisons.append(
                    (_text(one, "name", f"a comparison of {name}"), tuple(map(_group, farms)))
                )
            if len({comparison for comparison, _ in comparisons}) != len(comparisons):
                raise ValueError(f"{name} declares a comparison twice")
            rows.append(Row(name, tuple(comparisons), verdict))
        if len({row.name for row in rows}) != len(rows):
            raise ValueError("the file declares a row twice")
        if not any(row.verdict for row in rows):
            raise ValueError("a reading needs a row that carries a verdict")
        for setting, value in stated.items():
            whole = SETTINGS.get(setting)
            if whole is None:
                raise ValueError(f"the file holds a setting no reading knows: {setting}")
            if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
                kind = "a whole number" if whole else "a number"
                raise ValueError(f"{setting} is {kind}, not {value!r}")
        repeats, spread = stated.get("repeats", 1), stated.get("repeat_spread", 0.0)
        if repeats < 1 or spread < 0.0:
            raise ValueError("repeats or repeat_spread lies out of range")
        return cls(
            tuple(rows),
            CrossedUnitBootstrap(
                **{name: stated[name] for name in ("resamples", "seed") if name in stated},
                repeat_variance=spread**2 / repeats,
            ),
            CrossedUnitRules(
                **{name: stated[name] for name in ("alpha", "least_gain") if name in stated}
            ),
        )


def _held(
    table: object, what: str, *, required: Sequence[str], optional: Sequence[str] = ()
) -> dict[str, Any]:
    """The table, refused if it is none, lacks a required key or holds an unknown one."""
    if not isinstance(table, dict):
        raise ValueError(f"{what} is declared as a table")
    absent = [key for key in required if key not in table]
    unknown = sorted(set(table) - set(required) - set(optional))
    if absent or unknown:
        raise ValueError(f"{what} lacks {absent} or holds unknown {unknown}")
    return table


def _tables(stated: object, what: str) -> list[Any]:
    if not isinstance(stated, list) or not stated:
        raise ValueError(f"{what} are declared as a list of tables, at least one")
    return stated


def _text(table: Mapping[str, Any], key: str, what: str) -> str:
    value = table[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what}: {key} is a text, not {value!r}")
    return value


def _texts(table: Mapping[str, Any], key: str, what: str) -> tuple[str, ...]:
    value = table[key]
    if not isinstance(value, list) or not all(isinstance(one, str) for one in value):
        raise ValueError(f"{what}: {key} is a list of texts, not {value!r}")
    return tuple(value)


def _group(stated: object) -> Group:
    what = "a farm of a comparison"
    table = _held(
        stated,
        what,
        required=("farm", "cells", "kinds", "of", "against"),
        optional=("means", "hourly"),
    )
    means = table.get("means", {})
    if not isinstance(means, dict):
        raise ValueError(f"{what}: means is a table of the answers each mean is taken over")
    return Group(
        _text(table, "farm", what),
        Path(_text(table, "cells", what)),
        _texts(table, "kinds", what),
        _text(table, "of", what),
        _texts(table, "against", what),
        {name: _texts(means, name, f"{what}: means") for name in means},
        Path(_text(table, "hourly", what)) if "hourly" in table else None,
    )


def crossed(
    day: Day, group: str, of: str, against: Sequence[str]
) -> tuple[CrossedUnits, int, tuple[str, ...]]:
    """The comparison's windows as cells of a turbine in the month of a start.

    Returns also the windows kept and what the comparison left out.

    Raises:
        ValueError: If no file answers a member named for the bar, or one a named bar adds to
            the fleet reading's, which would quietly weaken the bar; or the comparison reads no
            cell.
    """
    required = [
        member
        for name in against
        for member in BARS.get(name, (name,))
        if name not in BARS or member not in NBM_ALONE
    ]
    absent = sorted(member for member in required if member not in day.answers)
    if absent:
        raise ValueError(f"{group}: no file answers the bar's {absent}")
    bar = "the bar"
    found = compared_windows(
        day, Comparison(of, bar, scope=of), bars={bar: widened(against)}, drop_exact=True
    )
    if found is None:
        raise ValueError(f"{group}: {of} against {list(against)} reads no cell")
    _, one = found
    # A window that is not kept holds a nought on one side; its logarithm is never read.
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(one.top[None, :] / np.stack(one.bottoms))
    cells: dict[tuple[str, str], list[int]] = {}
    for window, axis in enumerate(one.windows.axes):
        if one.kept[window]:
            turbine, start = parsed_axis(axis)
            cells.setdefault((turbine, month_of(start)), []).append(window)
    units = CrossedUnits(
        group=group,
        members=one.bar,
        cells=tuple(
            CrossedCell(
                unit=UnitKey(turbine),
                occasion=month,
                windows=len(windows),
                sums=tuple(float(logs[member, windows].sum()) for member in range(len(one.bar))),
            )
            for (turbine, month), windows in sorted(cells.items())
        ),
    )
    return units, int(one.kept.sum()), one.left_out


def first_month(group: Group) -> tuple[Day, tuple[str, ...]]:
    """The group's first-month cells, and a note of the windows left out as standing still."""
    day = pooled(
        [with_means(d, group.means) for d in verdict_days(group.cells, group.farm, group.kinds)]
    )
    if group.hourly is None:
        return day, ()
    day, still = without_standing(day, group.hourly)
    return day, ((f"{still} windows of hours the record stood still",) if still else ())


def rows_read(rows: Rows) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Each comparison's row and each turbine's ratio, judged by the reading's rules.

    ``lead`` is the row's, by its weakest comparison; ``gain`` is the comparison's own and needs
    the row's lead. The family is the rows that carry a verdict; the others read
    ``descriptive`` in both. ``low`` and ``high`` are the interval a row alone is read by.
    """
    read: dict[str, list[tuple[str, CrossedUnitReading, int, list[str]]]] = {}
    for row in rows.rows:
        for name, groups in row.comparisons:
            days = [first_month(g) for g in groups]
            made = [
                crossed(day, g.farm, g.of, g.against)
                for g, (day, _) in zip(groups, days, strict=True)
            ]
            notes = [
                f"{g.farm}: {note}"
                for g, (_, still), (_, _, left) in zip(groups, days, made, strict=True)
                for note in (*still, *left)
            ]
            reading = rows.bootstrap.read([units for units, _, _ in made])
            read.setdefault(row.name, []).append(
                (name, reading, sum(count for _, count, _ in made), notes)
            )
    family = [row.name for row in rows.rows if row.verdict]
    readings = [[reading for _, reading, _, _ in read[name]] for name in family]
    leads = dict(zip(family, rows.rules.leads(readings), strict=True))
    gains = dict(zip(family, rows.rules.gains(readings), strict=True))
    out: list[dict[str, object]] = []
    units: list[dict[str, object]] = []
    for row in rows.rows:
        for position, (name, reading, windows, notes) in enumerate(read[row.name]):
            low, high = reading.edges(rows.rules.interval_level)
            out.append(
                {
                    "row": row.name,
                    "comparison": name,
                    "units": sum(len(part.unit_log_ratios) for part in reading.groups),
                    "degrees": reading.degrees,
                    "windows": windows,
                    "ratio": exp(reading.log_ratio),
                    "low": exp(low),
                    "high": exp(high),
                    "p_lead": reading.p_value(),
                    "p_gain": reading.p_value(rows.rules.gain_bound),
                    "lead": leads[row.name] if row.verdict else "descriptive",
                    "gain": gains[row.name][position] if row.verdict else "descriptive",
                    "occasions_sd": reading.occasion_variance**0.5,
                    "units_sd": reading.unit_variance**0.5,
                    "repeats_sd": reading.repeat_variance**0.5,
                    "members": "; ".join(f"{part.group}: {part.member}" for part in reading.groups),
                    "left_out": "; ".join(notes),
                }
            )
            units += [
                {
                    "row": row.name,
                    "comparison": name,
                    "farm": part.group,
                    "turbine": str(turbine),
                    "ratio": exp(value),
                }
                for part in reading.groups
                for turbine, value in part.unit_log_ratios
            ]
    return out, units


@dataclass(frozen=True)
class Spreads:
    """The spreads a simulated reading is drawn with, on the log ratio.

    The defaults are those measured on validation cells, as the note the simulation is written
    up in lists them.

    Attributes:
        turbines: Between the turbines of a farm.
        months: Of a month's effect, shared by a farm's turbines.
        between_farms: The correlation of two farms' effects of one month.
        starts: Of a turbine's start beside its month.
        windows: Of a window beside its start.
        members: Of a bar member's level on a turbine beside the member led least.
        gaps: How far under the member led least the bar's other members lie.
        fits: Of one fit's level, the answer being the mean of ``repeats`` of them.
        repeats: How many fits the answer is the mean of.
    """

    turbines: float = 0.105
    months: float = 0.13
    between_farms: float = 0.0
    starts: float = 0.10
    windows: float = 0.6
    members: float = 0.05
    gaps: tuple[float, ...] = (0.0, 0.05, 0.15)
    fits: float = 0.023
    repeats: int = 2


def laid_out(
    layout: Mapping[str, Mapping[str, Years]], windows: int = 8
) -> dict[str, dict[str, list[tuple[str, int]]]]:
    """Per farm and turbine, the months of its starts and the windows each start holds.

    ``windows`` is how many a turbine holds on one verdict day of a start.
    """
    per_start = windows * len(VERDICT_DAYS)
    out: dict[str, dict[str, list[tuple[str, int]]]] = {}
    for farm, turbines in layout.items():
        starts = systematic_starts(farm_seed(1, farm), HELD_YEARS)
        out[farm] = {
            turbine: [
                (month_of(start), per_start)
                for start in starts
                if years.first <= start and start + timedelta(days=FIRST_MONTH) <= years.until
            ]
            for turbine, years in turbines.items()
        }
    return out


def simulated(
    layout: Mapping[str, Mapping[str, list[tuple[str, int]]]],
    levels: Mapping[str, float],
    turbines: str,
    spreads: Spreads,
    rng: np.random.Generator,
) -> list[CrossedUnits]:
    """One made-up reading: each farm's turbines at the farm's level, with every spread drawn.

    Raises:
        ValueError: If ``turbines`` names no way for them to differ, or the farms' months are
            told to move together by no share.
    """
    if turbines not in TURBINE_KINDS:
        raise ValueError(f"turbines differ as one of {TURBINE_KINDS}, not {turbines}")
    if not 0.0 <= spreads.between_farms <= 1.0:
        raise ValueError(f"between_farms is a correlation in [0, 1], not {spreads.between_farms}")
    months = sorted(
        {month for farm in layout.values() for starts in farm.values() for month, _ in starts}
    )
    shared = rng.normal(0.0, 1.0, len(months))
    members = tuple(f"member {n}" for n in range(len(spreads.gaps)))
    out = []
    for farm, per_turbine in layout.items():
        own = rng.normal(0.0, 1.0, len(months))
        mix = spreads.between_farms
        effect = dict(
            zip(months, spreads.months * (mix**0.5 * shared + (1 - mix) ** 0.5 * own), strict=True)
        )
        cells: dict[tuple[str, str], tuple[int, np.ndarray[Any, Any]]] = {}
        for turbine, starts in per_turbine.items():
            if turbines == "alike":
                level = 0.0
            elif turbines == "normal":
                level = float(rng.normal(0.0, spreads.turbines))
            else:
                # A quarter of the turbines one step under the rest, the mean kept at zero.
                step = spreads.turbines / (0.25 * 0.75) ** 0.5
                level = -0.75 * step if rng.random() < 0.25 else 0.25 * step
            apart = np.concatenate([[0.0], rng.normal(0.0, spreads.members, len(members) - 1)])
            for month, count in starts:
                mean = levels[farm] + level + effect[month] + rng.normal(0.0, spreads.starts)
                total = count * mean + rng.normal(0.0, spreads.windows * count**0.5)
                sums = total + count * (apart - np.asarray(spreads.gaps))
                held, before = cells.get((turbine, month), (0, np.zeros(len(members))))
                cells[(turbine, month)] = (held + count, before + sums)
        out.append(
            CrossedUnits(
                group=farm,
                members=members,
                cells=tuple(
                    CrossedCell(
                        unit=UnitKey(t),
                        occasion=m,
                        windows=count,
                        sums=tuple(float(s) for s in sums),
                    )
                    for (t, m), (count, sums) in sorted(cells.items())
                ),
            )
        )
    return out


def simulation_rows(
    name: str,
    truths: Sequence[float],
    turbines: str,
    *,
    draws: int,
    resamples: int,
    seed: int,
    least_gain: float = 0.8,
    alpha: float = 0.025,
    family: int = 4,
    farm_gap: float = 0.15,
    spreads: Spreads | None = None,
) -> list[dict[str, object]]:
    """How often the interval confirms a lead and a gain where the true ratio is each of ``truths``.

    The truth is the mean over the turbines of their farms' levels, the first farm ``farm_gap``
    under the others on the log ratio; each made-up reading lies off it by the mean of its fits,
    whose variance the bootstrap is given. ``lead`` counts upper edges under one at ``alpha``
    and ``gain`` those at or under ``least_gain``; ``_in_family`` the same at ``alpha`` over
    ``family``, the strictest level a row of the family is held to. ``upper_over_point`` is the
    mean ratio of the upper edge to the point. Beside them, how often either spread alone would
    have confirmed the lead: the months' under the normal distribution, as an interval over
    starts drawn again reads, and the turbines' under Student's t.
    """
    layout, spreads = laid_out(HELD_LAYOUTS[name]), spreads or Spreads()
    counts = [len(held) for held in layout.values()]
    offsets = [-farm_gap if n == 0 and len(counts) > 1 else 0.0 for n in range(len(counts))]
    shift = sum(c * o for c, o in zip(counts, offsets, strict=True)) / sum(counts)
    alone, strict = 1 - 2 * alpha, 1 - 2 * alpha / family
    normal = NormalDist().inv_cdf(1 - alpha)
    student = StudentT(degrees=sum(counts) - 1).quantile(1 - alpha)
    fit_spread = spreads.fits / spreads.repeats**0.5
    rows: list[dict[str, object]] = []
    for truth in truths:
        lead = lead_strict = gain = gain_strict = by_dates = by_turbines = 0
        width = 0.0
        for draw in range(draws):
            rng = np.random.default_rng([seed, draw, round(truth * 1000)])
            fitted = log(truth) - shift + float(rng.normal(0.0, fit_spread))
            levels = {farm: fitted + o for farm, o in zip(layout, offsets, strict=True)}
            reading = CrossedUnitBootstrap(
                resamples=resamples, seed=seed + draw, repeat_variance=fit_spread**2
            ).read(simulated(layout, levels, turbines, spreads, rng))
            upper, upper_strict = reading.edges(alone)[1], reading.edges(strict)[1]
            lead += upper < 0
            lead_strict += upper_strict < 0
            gain += upper <= log(least_gain)
            gain_strict += upper_strict <= log(least_gain)
            width += exp(upper - reading.log_ratio)
            by_dates += reading.log_ratio + normal * reading.occasion_variance**0.5 < 0
            by_turbines += reading.log_ratio + student * reading.unit_variance**0.5 < 0
        rows.append(
            {
                "layout": name,
                "turbines": turbines,
                "turbine_spread": spreads.turbines,
                "between_farms": spreads.between_farms,
                "truth": truth,
                "draws": draws,
                "lead": lead / draws,
                "lead_in_family": lead_strict / draws,
                "gain": gain / draws,
                "gain_in_family": gain_strict / draws,
                "upper_over_point": width / draws,
                "lead_by_dates": by_dates / draws,
                "lead_by_turbines": by_turbines / draws,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads files
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    reads = commands.add_parser("read")
    reads.add_argument("--rows", type=Path, required=True)
    simulates = commands.add_parser("simulate")
    simulates.add_argument("--layout", choices=sorted(HELD_LAYOUTS), required=True)
    simulates.add_argument("--truth", type=float, nargs="+", required=True)
    simulates.add_argument("--turbines", choices=TURBINE_KINDS, required=True)
    simulates.add_argument("--turbine-spread", type=float, default=Spreads.turbines)
    simulates.add_argument("--between-farms", type=float, default=Spreads.between_farms)
    simulates.add_argument("--draws", type=int, default=1000)
    simulates.add_argument("--resamples", type=int, default=500)
    simulates.add_argument("--seed", type=int, default=1)
    simulates.add_argument("--family", type=int, default=4, help="rows that carry a verdict")
    for command in (reads, simulates):
        command.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    if arguments.command == "read":
        rows, units = rows_read(Rows.parsed(arguments.rows.read_text()))
        write(arguments.out / "rows.csv", ROW_COLUMNS, rows)
        write(arguments.out / "units.csv", UNIT_COLUMNS, units)
        print(markdown(ROW_COLUMNS, rows))
        print()
        print(markdown(UNIT_COLUMNS, units))
        return
    rows = simulation_rows(
        arguments.layout,
        arguments.truth,
        arguments.turbines,
        draws=arguments.draws,
        resamples=arguments.resamples,
        seed=arguments.seed,
        family=arguments.family,
        spreads=Spreads(turbines=arguments.turbine_spread, between_farms=arguments.between_farms),
    )
    kind = arguments.turbines.replace(" ", "-")
    name = (
        f"simulated-{arguments.layout}-{kind}-{arguments.turbine_spread:g}"
        f"-{arguments.between_farms:g}.csv"
    )
    write(arguments.out / name, SIMULATED_COLUMNS, rows)
    print(markdown(SIMULATED_COLUMNS, rows))


if __name__ == "__main__":  # pragma: no cover
    main()
