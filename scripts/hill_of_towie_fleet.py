r"""How the turbines read of a wind farm of another maker move together, from their hourly means.

    uv run scripts/hill_of_towie_fleet.py --hourly DIR --out DIR

``--hourly`` holds what ``hill_of_towie_hours.py hours`` wrote: the turbines not held unread,
before the years held unread, in their channels' scores. Written are ``fleet.csv`` (per channel:
how its hourly change moves with the same channel of the farm's other turbines and with the
turbine's own power, and the least it spreads on any turbine), ``independent.csv`` (per turbine,
how many signals its temperatures behave as), ``shifts.csv`` (per turbine and temperature: how
far it departs after the date of the one early blade retrofit from what the turbine's own
conditions gave before) and ``retrofit.csv`` (per temperature: the retrofitted turbine's shift
beside the other turbines'). The numbers describe the data and belong in no result.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.fleet_hours import SIEMENS, Turbine, hour_of, loaded_farm  # noqa: E402
from scripts.hill_of_towie_hours import AMBIENT  # noqa: E402
from scripts.wind_fleet_audit import (  # noqa: E402
    LEAST_SHARED,
    behave_as,
    finite_median,
    pairwise,
    write,
)

Floats = NDArray[np.float64]
# The one turbine whose blades were retrofitted a year before the others', by the publisher's
# dates: its works ran from 23 to 29 September 2021, and the next turbine's began on 14 July 2022.
# The months before and after read whether a retrofit moves a temperature its conditions explain.
RETROFITTED = "T13"
BEFORE_RETROFIT = (date(2020, 10, 1), date(2021, 9, 1))
AFTER_RETROFIT = (date(2021, 10, 1), date(2022, 7, 1))


def fleet_rows(turbines: Sequence[Turbine]) -> list[dict[str, object]]:
    """Per channel, how its hourly change moves with the other turbines' and with the power's."""
    import pandas as pd

    rows: list[dict[str, object]] = []
    loads = pd.DataFrame({t.name: t.values[:, SIEMENS.power] for t in turbines}).diff()
    for column, channel in enumerate(SIEMENS.channels):
        levels = pd.DataFrame({t.name: t.values[:, column] for t in turbines})
        changes = levels.diff()
        # A channel that stands still on a turbine has no correlation there: missing, not an error.
        with np.errstate(invalid="ignore", divide="ignore"):
            between = pairwise(changes)
            with_power = [
                changes[name].corr(loads[name], min_periods=LEAST_SHARED) for name in changes
            ]
        rows.append(
            {
                "channel": channel,
                "turbines": int(levels.notna().any().sum()),
                "changes_between_turbines_median": finite_median(between),
                "change_with_the_power_median": finite_median(with_power),
                "least_spread_on_a_turbine": float(levels.std(ddof=0).min()),
            }
        )
    return rows


def independent_rows(turbines: Sequence[Turbine]) -> list[dict[str, object]]:
    """Per turbine, how many signals the hourly changes of its temperatures behave as.

    The participation ratio the other farms' audit takes: as many as there are temperatures
    where none moves with another, one where all do.
    """
    import pandas as pd

    names = [*SIEMENS.targets, AMBIENT]
    rows: list[dict[str, object]] = []
    for turbine in turbines:
        columns = {name: turbine.values[:, SIEMENS.channels.index(name)] for name in names}
        read, ratio = behave_as(pd.DataFrame(columns).diff(), names)
        rows.append({"turbine": turbine.name, "temperatures": read, "behave_as": round(ratio, 2)})
    return rows


def shifts(turbine: Turbine) -> Floats:
    """Per temperature, its mean after the retrofit's date less what its conditions gave before.

    A line of the hour's conditions is fitted to each temperature over ``BEFORE_RETROFIT`` and
    its residual averaged over ``AFTER_RETROFIT``, in the channel's score; missing where either
    span holds too few whole hours.
    """
    known = turbine.values[:, list(SIEMENS.conditions)]
    out = np.full(len(SIEMENS.targets), np.nan)
    spans = [
        slice(hour_of(first), hour_of(last)) for first, last in (BEFORE_RETROFIT, AFTER_RETROFIT)
    ]
    for column in range(len(SIEMENS.targets)):
        target = turbine.values[:, column]
        whole = np.isfinite(target) & np.isfinite(known).all(axis=1)
        before, after = (np.flatnonzero(whole[span]) + span.start for span in spans)
        if min(len(before), len(after)) < LEAST_SHARED:
            continue
        rows = np.column_stack([np.ones(len(before)), known[before]])
        line, *_ = np.linalg.lstsq(rows, target[before], rcond=None)
        given = np.column_stack([np.ones(len(after)), known[after]]) @ line
        out[column] = float((target[after] - given).mean())
    return out


def shift_rows(by_turbine: Mapping[str, Floats]) -> list[dict[str, object]]:
    """Every turbine's shift on every temperature, as ``shifts`` gives them."""
    return [
        {"turbine": turbine, "channel": channel, "shift": float(found[column])}
        for turbine, found in sorted(by_turbine.items())
        for column, channel in enumerate(SIEMENS.targets)
    ]


def retrofit_rows(by_turbine: Mapping[str, Floats]) -> list[dict[str, object]]:
    """Per temperature, the retrofitted turbine's shift beside the other turbines' over the months.

    ``by_turbine`` holds each turbine's ``shifts``.

    Raises:
        ValueError: If the retrofitted turbine is not among those read.
    """
    if RETROFITTED not in by_turbine:
        raise ValueError(f"{RETROFITTED}, the turbine retrofitted early, is not among those read")
    own = by_turbine[RETROFITTED]
    others = np.stack([found for name, found in by_turbine.items() if name != RETROFITTED])
    rows: list[dict[str, object]] = []
    for column, channel in enumerate(SIEMENS.targets):
        beside = others[np.isfinite(others[:, column]), column]
        rows.append(
            {
                "channel": channel,
                "shift": float(own[column]),
                "others": len(beside),
                "others_median": float(np.median(beside)) if len(beside) else "",
                "others_lowest": float(beside.min()) if len(beside) else "",
                "others_highest": float(beside.max()) if len(beside) else "",
                "shift_less_the_others": float(own[column] - np.median(beside))
                if len(beside)
                else "",
            }
        )
    return rows


def fleet(hourly: Path, out: Path) -> None:
    """Write how the farm's turbines read move together, and what an early retrofit moved."""
    turbines = loaded_farm(hourly)
    by_turbine = {turbine.name: shifts(turbine) for turbine in turbines}
    out.mkdir(parents=True, exist_ok=True)
    write(out / "fleet.csv", fleet_rows(turbines))
    write(out / "independent.csv", independent_rows(turbines))
    write(out / "shifts.csv", shift_rows(by_turbine))
    write(out / "retrofit.csv", retrofit_rows(by_turbine))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hourly", type=Path, required=True, help="hill_of_towie_hours.py's")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    fleet(arguments.hourly, arguments.out)


if __name__ == "__main__":
    main()
