r"""The held-out reading's answers in degrees Celsius, read beside it after the fact.

    uv run scripts/fleet_held_out_celsius.py --rows scripts/fleet_held_out_rows.toml \
        --read data/report/l60c/read --opened-by COMMIT

The reading's ratio is a geometric mean over windows of squared errors in each channel's own
score: it says how a typical hour reads, and nothing in degrees. Here each comparison of each
row is read again, a farm at a time, the answer against the member the reading named for the
farm, on the cells the second count reads, a window some answer hits exactly kept:

- the mean, the root mean square and the median of the absolute error in degrees, a cell's
  score turned back by its channel's statistics;
- the share of cells the answer lies nearer on;
- the ratio of the two mean squared errors in scores, pooled over the cells: the reading's
  loss under an arithmetic mean, with no turbine or window weighed alike;
- the share of the answer's squared error in degrees held by the hundredth of cells it misses
  most;
- the cells whose target lies at its score's bound. A score is a line in the raw value only
  within its bound, so there a miss reads smaller than it was.

Descriptive: no interval and no verdict. It reads only what the reading read: the log must
hold the result whose digest ``rows.csv`` has, and no file of the reading's check may have
changed. Writes ``celsius.csv`` beside the reading and a line of the log, and prints the table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np

# Run from anywhere: the scripts' package lives at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics  # noqa: E402
from emblema.catalog.domain.channels.normalisation import Normalisation  # noqa: E402
from scripts.fleet_held_out import opened, record  # noqa: E402
from scripts.fleet_held_out_reading import FARMS, HELD, KNOWN, SENVION, moved_since  # noqa: E402
from scripts.fleet_held_out_recount import (  # noqa: E402
    GroupCells,
    Table,
    dropped_by,
    group_cells,
    read_rows_of,
)
from scripts.fleet_hours import SENVION as SENVION_CHANNELS  # noqa: E402
from scripts.fleet_hours import SIEMENS as SIEMENS_CHANNELS  # noqa: E402
from scripts.fleet_hours import Layout  # noqa: E402
from scripts.fleet_tree_answers import scores_of  # noqa: E402
from scripts.history_forecast_reading import markdown, write  # noqa: E402

REPORT = Path("data/report")
COLUMNS = (
    "row",
    "comparison",
    "farm",
    "member",
    "cells",
    "answer_mae",
    "member_mae",
    "answer_rmse",
    "member_rmse",
    "answer_median",
    "member_median",
    "nearer",
    "squared_ratio",
    "largest_hundredth",
    "at_bound",
)
Scores = Mapping[str, ChannelStatistics]


def scored_by() -> dict[str, tuple[Path, Layout]]:
    """For each directory of hours the rows name: what scored it, and its farm's layout."""
    return {
        str(REPORT / farm.hours_of(cells)): (
            REPORT / farm.scores(cells),
            SENVION_CHANNELS if farm in SENVION else SIEMENS_CHANNELS,
        )
        for farm in FARMS
        for cells in (HELD, KNOWN)
    }


def celsius_of(scores: Scores, layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """What one score is in degrees on each temperature forecast, and each score's bound.

    Both in the cells' order, which is the layout's targets'. A standard or robust score is a
    line in the raw value within its bound, so the line's slope is read off the channel's
    statistics, whose rule for a deviation that vanishes or lies under its floor stays theirs.

    Raises:
        ValueError: If a temperature is scored otherwise: no one slope turns its score back.
    """
    affine = (Normalisation.STANDARD, Normalisation.ROBUST)
    bent = [t for t in layout.targets if scores[t].normalisation not in affine]
    if bent:
        raise ValueError(f"{bent} are not scored affinely: no one slope turns a score to degrees")
    slopes = [scores[t].denormalise(1.0) - scores[t].denormalise(0.0) for t in layout.targets]
    bounds = [scores[t].normalise(float("inf")) for t in layout.targets]
    return np.asarray(slopes), np.asarray(bounds)


def members_named(members: str) -> dict[str, str]:
    """Each farm's member of the bar, as a row of the reading names them."""
    return dict(named.split(": ", 1) for named in members.split("; "))


def group_celsius(
    found: GroupCells, member: str, slopes: np.ndarray, bounds: np.ndarray
) -> dict[str, object]:
    """One farm's side of a comparison in degrees: the answer beside the bar's member.

    Raises:
        ValueError: If the member is none the cells were read with, or no cell was read.
    """
    if member not in found.members:
        raise ValueError(f"{member} is no member read on {found.farm}: {list(found.members)}")
    at = np.flatnonzero(found.cells)
    if not len(at):
        raise ValueError(f"no cell of {found.farm} was read")
    channel = [int(found.keys[place][2]) for place in at.tolist()]
    answer = found.answer[at] - found.target[at]
    bar = found.columns[f"mean_{member}"][at] - found.target[at]
    warm, bar_warm = np.abs(answer * slopes[channel]), np.abs(bar * slopes[channel])
    squared = np.sort(warm**2)[::-1]
    return {
        "farm": found.farm,
        "member": member,
        "cells": len(at),
        "answer_mae": float(warm.mean()),
        "member_mae": float(bar_warm.mean()),
        "answer_rmse": float(np.sqrt(np.mean(warm**2))),
        "member_rmse": float(np.sqrt(np.mean(bar_warm**2))),
        "answer_median": float(np.median(warm)),
        "member_median": float(np.median(bar_warm)),
        "nearer": float(np.mean(warm < bar_warm)),
        "squared_ratio": float(np.mean(answer**2) / np.mean(bar**2)),
        "largest_hundredth": float(squared[: max(1, len(at) // 100)].sum() / squared.sum()),
        "at_bound": int(np.sum(np.abs(found.target[at]) >= bounds[channel])),
    }


def in_celsius(
    rows: Table,
    read_rows: Sequence[Mapping[str, str]],
    dropped: Collection[tuple[str, str, str]],
    scores: Mapping[str, tuple[Scores, Layout]],
) -> list[dict[str, object]]:
    """Every comparison the reading read, a farm a line, in degrees.

    ``scores`` holds, for each directory of hours the rows name, its statistics and layout.

    Raises:
        ValueError: If a farm's hours have no statistics, the reading named no member for a
            farm, or it read a comparison the rows do not state.
    """
    named = {(r["row"], r["comparison"]): members_named(r["members"]) for r in read_rows}
    stated = {(row["name"], c["name"]) for row in rows["row"] for c in row["comparison"]}
    if set(named) - stated:
        raise ValueError(f"the rows state no {sorted(set(named) - stated)}")
    out = []
    for row in rows["row"]:
        for comparison in row["comparison"]:
            # A row the check left unread beside the family is in the rows and not in the reading.
            members = named.get((row["name"], comparison["name"]))
            if members is None:
                continue
            for group in comparison["group"]:
                hourly, farm = str(group["hourly"]), str(group["farm"])
                if hourly not in scores:
                    raise ValueError(f"no statistics are known for {hourly}")
                if farm not in members:
                    raise ValueError(f"the reading names no member of {row['name']} for {farm}")
                side = group_celsius(
                    group_cells(group, dropped), members[farm], *celsius_of(*scores[hourly])
                )
                out.append({"row": row["name"], "comparison": comparison["name"], **side})
    return out


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the run
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--read", type=Path, required=True)
    parser.add_argument("--opened-by", required=True, metavar="COMMIT")
    arguments = parser.parse_args(argv)
    opening = opened(arguments.opened_by)
    read_rows = read_rows_of(arguments.read, opening)
    checks = json.loads((arguments.read / "checks.json").read_text())
    moved = moved_since(checks["files"])
    if moved:
        raise SystemExit(f"{len(moved)} files changed since the reading's check: {moved[:3]}")
    scores = {
        hourly: (scores_of(units, Path(hourly), layout), layout)
        for hourly, (units, layout) in scored_by().items()
    }
    lines = in_celsius(
        tomllib.loads(arguments.rows.read_text()), read_rows, dropped_by(checks), scores
    )
    out = arguments.read / "celsius.csv"
    write(out, COLUMNS, lines)
    result = hashlib.sha256(out.read_bytes()).hexdigest()
    record(opening, {"purpose": "celsius", "lines": len(lines), "result": result})
    print(markdown(COLUMNS, lines))


if __name__ == "__main__":  # pragma: no cover
    main()
