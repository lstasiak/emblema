r"""A second count of the held-out reading's rows, by none of the reading's code.

    uv run scripts/fleet_held_out_recount.py --rows scripts/fleet_held_out_rows.toml \
        --read data/report/l60c/read --opened-by COMMIT

Each comparison of each declared row is counted again from the cells' files, with numpy and the
standard library alone: a window is a turbine's hour, its loss the mean over its temperatures
of the squared error; an answer read as a mean is the mean of its parts' forecasts; a bar's
member is read on the windows the answer and every member answer, a window some answer hits
exactly left out, and so are the windows of hours the turbine's record stood still; a turbine's
ratio is the mean of its windows' log ratios, the bar is read at the member whose mean over the
farm's turbines is largest, and a row's ratio is the mean over the turbines of every farm.
``--read`` holds the reading's ``rows.csv`` and its ``checks.json``, whose dropped members are
left out here too. It counts only what the reading read: the log must hold the result whose
digest ``rows.csv`` has, and the count is a line of the log itself. Prints each comparison's
ratio, turbines and windows beside the reading's and exits non-zero where they differ; it reads
no interval, which is the package's.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import tomllib
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Run from anywhere: the door's module lives in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.fleet_held_out import Opening, logged, opened, record  # noqa: E402

DAYS = (2, 7, 14)
# The answers fitted on a turbine's own hours: members only where they answer every cell.
OWN_HISTORY = ("ridge", "window_ridge", "nbm_ridge")
TOLERANCE = 1e-9
Key = tuple[str, str, str]
# Any: a table of the rows' file as the parser gives it; the reading's own reader holds its
# shape, and this count reads the keys it needs.
Table = Mapping[str, Any]


@dataclass(frozen=True)
class GroupCells:
    """One farm's cells of a comparison, as the reading reads them.

    Attributes:
        keys: Every cell of the three days: its hour, its turbine's start, its temperature.
        target: What each cell read.
        answer: The answer's forecast of each cell, the mean of its parts.
        columns: Every column of the kinds' files, by name.
        members: The bar's members read, in the order the rows state them.
        cells: The cells read: answered by the answer and by every member, on no hour the
            turbine's record stood still.
    """

    farm: str
    keys: Sequence[Key]
    target: np.ndarray
    answer: np.ndarray
    columns: Mapping[str, np.ndarray]
    members: Sequence[str]
    cells: np.ndarray


@dataclass(frozen=True)
class Side:
    """One farm's side of a comparison: the member led least, and each turbine's mean log ratio."""

    farm: str
    member: str
    units: Mapping[str, float]
    windows: int


@dataclass(frozen=True)
class Counted:
    """A comparison of a row, counted again."""

    row: str
    comparison: str
    ratio: float
    units: int
    windows: int
    members: str


def read(path: Path) -> dict[Key, dict[str, str]]:
    with path.open(newline="") as handle:
        return {(r["window"], r["axis"], r["channel"]): r for r in csv.DictReader(handle)}


def columns_of(
    cells: Path, farm: str, kinds: Sequence[str]
) -> tuple[list[Key], dict[str, np.ndarray]]:
    """Every cell of the three days and each column of every kind's files, in one order."""
    keys: list[Key] = []
    columns: dict[str, list[float]] = {}
    for day in DAYS:
        first = read(cells / f"{kinds[0]}-{farm}-N{day}.csv")
        day_keys = list(first)
        for kind in kinds:
            rows = first if kind == kinds[0] else read(cells / f"{kind}-{farm}-N{day}.csv")
            names = [c for c in next(iter(rows.values())) if c.startswith(("mean_", "target_"))]
            for name in names:
                if len(columns.get(name, ())) > len(keys):
                    raise ValueError(f"{name} stands in two of {list(kinds)}")
                values = [float(rows[k][name]) if rows[k][name] else math.nan for k in day_keys]
                columns.setdefault(name, [math.nan] * len(keys))
                columns[name] += values
        keys += day_keys
        for held in columns.values():
            held += [math.nan] * (len(keys) - len(held))
    return keys, {name: np.asarray(values) for name, values in columns.items()}


def stood_still(hourly: Path, turbine: str) -> set[int]:
    """The hours that repeat the one before on every channel the turbine ever reads."""
    with np.load(hourly / f"hourly-{turbine}.npz") as arrays:
        hours, means = arrays["hours"], arrays["means"]
    means = means[:, ~np.isnan(means).all(axis=0)]
    same = np.all(means[1:] == means[:-1], axis=1) & (np.diff(hours) == 1)
    return set(hours[1:][same].tolist())


def group_cells(group: Table, dropped: Collection[tuple[str, str, str]]) -> GroupCells:
    """One farm's cells of a comparison: the answer, the members read and the cells they share."""
    farm, cells = str(group["farm"]), Path(str(group["cells"]))
    keys, columns = columns_of(cells, farm, list(group["kinds"]))
    of = str(group["of"])
    parts = group.get("means", {}).get(of, [of])
    answer = np.mean([columns[f"mean_{part}"] for part in parts], axis=0)
    target = columns["target_mean"]
    turbines = np.asarray([key[1].split("@")[0] for key in keys])
    hours = np.asarray([int(key[0]) for key in keys])
    still = np.zeros(len(keys), dtype=bool)
    if "hourly" in group:
        for turbine in sorted(set(turbines)):
            gone = stood_still(Path(str(group["hourly"])), turbine)
            still |= (turbines == turbine) & np.isin(hours, sorted(gone))
    scope = np.isfinite(answer) & ~still
    members = []
    for member in group["against"]:
        if (cells.name, farm, member) in dropped:
            continue
        given = np.isfinite(columns[f"mean_{member}"])
        if member in OWN_HISTORY and not given[scope].all():
            continue
        members.append(member)
    read_cells = scope & np.all([np.isfinite(columns[f"mean_{m}"]) for m in members], axis=0)
    return GroupCells(farm, keys, target, answer, columns, members, read_cells)


def group_counted(group: Table, dropped: Collection[tuple[str, str, str]]) -> Side:
    """One farm's side of a comparison: each turbine's mean log ratio at the member led least."""
    found = group_cells(group, dropped)
    farm, members, target = found.farm, found.members, found.target
    windows: dict[tuple[str, int], list[int]] = {}
    for place in np.flatnonzero(found.cells).tolist():
        key = found.keys[place]
        windows.setdefault((key[1], int(key[0])), []).append(place)
    losses = {
        name: np.asarray(
            [np.mean((values[at] - target[at]) ** 2) for at in windows.values()], dtype=np.float64
        )
        for name, values in (
            ("", found.answer),
            *((m, found.columns[f"mean_{m}"]) for m in members),
        )
    }
    kept = np.all([loss > 0 for loss in losses.values()], axis=0)
    of_turbine = np.asarray([axis.split("@")[0] for axis, _ in windows])[kept]
    by_member = {}
    for member in members:
        logs = np.log(losses[""][kept] / losses[member][kept])
        by_member[member] = {
            t: float(logs[of_turbine == t].mean()) for t in sorted(set(of_turbine))
        }
    least = max(members, key=lambda m: sum(by_member[m].values()))
    return Side(farm, least, by_member[least], int(kept.sum()))


def counted(
    rows: Table, dropped: Collection[tuple[str, str, str]], unread: Collection[str] = ()
) -> list[Counted]:
    """Every comparison of every row read: its ratio, turbines, windows and members.

    The rows the check left ``unread`` beside the family, by name, were not read.
    """
    out = []
    for row in rows["row"]:
        if row["name"] in unread:
            continue
        for comparison in row["comparison"]:
            sides = [group_counted(group, dropped) for group in comparison["group"]]
            units = [value for side in sides for value in side.units.values()]
            out.append(
                Counted(
                    row=row["name"],
                    comparison=comparison["name"],
                    ratio=math.exp(sum(units) / len(units)),
                    units=len(units),
                    windows=sum(side.windows for side in sides),
                    members="; ".join(f"{side.farm}: {side.member}" for side in sides),
                )
            )
    return out


def differing(again: Sequence[Counted], read_rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The comparisons the second count reads otherwise than the reading did."""
    then = {(r["row"], r["comparison"]): r for r in read_rows}
    out = []
    for row in again:
        was = then.get((row.row, row.comparison))
        name = f"{row.row}, {row.comparison}"
        if was is None:
            out.append(f"{name}: not in the reading")
        elif (
            abs(float(was["ratio"]) - row.ratio) > TOLERANCE
            or int(was["units"]) != row.units
            or int(was["windows"]) != row.windows
            or was["members"] != row.members
        ):
            out.append(f"{name}: {was['ratio']} then, {row.ratio} counted again")
    if len(then) != len(again):
        out.append(f"{len(then)} comparisons read, {len(again)} counted again")
    return out


def dropped_by(checks: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    """The members the check's rule dropped from a bar: the cells, the farm and the member."""
    return {
        (cells, farm, member)
        for cells, farm, member in (*checks["dropped"], *checks["dropped_in_parts"])
    }


def read_rows_of(read: Path, opening: Opening) -> list[dict[str, str]]:
    """The reading's rows, where the log holds them as its result.

    Raises:
        SystemExit: If the directory holds no reading, or rows the log does not name as the
            reading's: a second count of other rows would confirm nothing.
    """
    rows = read / "rows.csv"
    if not rows.exists():
        raise SystemExit(f"{read} holds no reading to count again")
    if not logged("result", opening, "result", hashlib.sha256(rows.read_bytes()).hexdigest()):
        raise SystemExit("the log holds no reading whose result these rows are")
    with rows.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the run
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--read", type=Path, required=True)
    parser.add_argument("--opened-by", required=True, metavar="COMMIT")
    arguments = parser.parse_args(argv)
    opening = opened(arguments.opened_by)
    read = read_rows_of(arguments.read, opening)
    checks = json.loads((arguments.read / "checks.json").read_text())
    again = counted(tomllib.loads(arguments.rows.read_text()), dropped_by(checks), checks["unread"])
    apart = differing(again, read)
    record(opening, {"purpose": "recount", "comparisons": len(again), "apart": len(apart)})
    for row in again:
        print(f"{row.row}, {row.comparison}: {row.ratio:.6f}, {row.units} turbines")
    print("\n".join(apart) if apart else f"every one of {len(again)} comparisons counted alike")
    if apart:
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
