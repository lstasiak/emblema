r"""A wind farm of another maker, read from its publisher's archives.

Hill of Towie's ten-minute tables come as one archive a year, in it one file a table and month,
and in a file the rows of every turbine, told apart by their station. A row is stamped with the
end of its ten minutes, in UTC.

    uv run scripts/hill_of_towie_hours.py structure --root data/raw/hill_of_towie --out DIR
    uv run scripts/hill_of_towie_hours.py held

``structure`` reads every archive and parses no value: a cell is a text that is there, or is
empty or a word for a missing value.
It writes ``members.csv`` (every file of every archive: its table, month and unpacked bytes),
``columns.csv`` (per table and column: the months that hold it, the first and the last, and
whether the publisher's description names it), ``rows.csv`` (per table read, month and station:
its rows, its distinct instants, the stamps off the ten-minute grid and the rows whose ten
minutes start outside the file's month) and ``coverage.csv`` (per table read, average, year and
station: the rows that hold it). ``held`` prints the turbines held unread for one final reading.
The numbers describe the data and belong in no result.
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.wind_fleet_audit import held_out, write  # noqa: E402

FARM = "Hill of Towie"
TURBINES = tuple(f"T{number:02d}" for number in range(1, 22))
# A turbine's station is its number past this, by the publisher's description.
STATION_OFFSET = 2304509
SEED = 1
TIME = "TimeStamp"
STATION = "StationId"
PERIOD_SECONDS = 600
AVERAGE = "_mean"
# The tables a reading takes a signal from: the temperatures, the turbine's and the grid's.
TABLES_READ = ("tblSCTurTemp", "tblSCTurbine", "tblSCTurGrid")
DESCRIPTION = "Hill_of_Towie_turbine_fields_description.csv"
ARCHIVE = re.compile(r"\d{4}\.zip")
MEMBER = re.compile(r"(?P<table>tbl[A-Za-z]+)_(?P<year>\d{4})_(?P<month>\d{2})\.csv")


def held_unread() -> frozenset[str]:
    """The turbines no reading opens: the first half of the farm in the seeded order."""
    return frozenset(held_out(FARM, TURBINES, len(TURBINES) // 2, SEED))


def station_of(turbine: str) -> int:
    """The station a turbine's rows are filed under.

    Raises:
        ValueError: If the farm has no such turbine.
    """
    if turbine not in TURBINES:
        raise ValueError(f"{FARM} has no turbine {turbine}")
    return STATION_OFFSET + int(turbine.removeprefix("T"))


@dataclass(frozen=True)
class Member:
    """One table's month in a year's archive."""

    archive: str
    member: str
    table: str
    year: int
    month: int
    unpacked_bytes: int


def members_of(root: Path) -> list[Member]:
    """Every file of every yearly archive under ``root``, in the archives' order.

    Raises:
        ValueError: If a file is no table's month, or lies in another year's archive: the
            archives are then not shaped as every count here takes them to be.
    """
    out = []
    for path in sorted(p for p in root.iterdir() if ARCHIVE.fullmatch(p.name)):
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                named = MEMBER.fullmatch(info.filename)
                if named is None:
                    raise ValueError(f"{path.name} holds {info.filename}, no table's month")
                year, month = int(named["year"]), int(named["month"])
                if year != int(path.stem) or not 1 <= month <= 12:
                    raise ValueError(f"{path.name} holds {info.filename}, of another year")
                out.append(
                    Member(path.name, info.filename, named["table"], year, month, info.file_size)
                )
    return out


def header_of(root: Path, member: Member) -> list[str]:
    """The names of a file's columns, from its first line alone."""
    with zipfile.ZipFile(root / member.archive) as archive, archive.open(member.member) as stream:
        line = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="").readline()
    return next(csv.reader([line.rstrip("\r\n")]))


def documented(root: Path) -> dict[str, str]:
    """Each field the publisher's description names, and the table it files it under."""
    # The description holds a degree sign in a single-byte encoding.
    with (root / DESCRIPTION).open(encoding="cp1252", newline="") as stream:
        return {
            row["Manufacturer Name"].strip(): row["Table"].strip() for row in csv.DictReader(stream)
        }


def column_rows(root: Path, members: Sequence[Member]) -> list[dict[str, object]]:
    """Per table and column, the months that hold it and whether the publisher names it."""
    named = documented(root)
    months: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    held: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for member in members:
        held[member.table].append((member.year, member.month))
        for column in header_of(root, member):
            months[member.table, column].append((member.year, member.month))
    rows: list[dict[str, object]] = []
    for (table, column), found in sorted(months.items()):
        first, last = min(found), max(found)
        between = [m for m in held[table] if first <= m <= last]
        rows.append(
            {
                "table": table,
                "column": column,
                "documented": "yes" if named.get(column) == table else "",
                "months": len(found),
                "first": f"{first[0]}-{first[1]:02d}",
                "last": f"{last[0]}-{last[1]:02d}",
                "missing_between": len(between) - len(found),
            }
        )
    for column, table in sorted(named.items()):
        if (table, column) not in months:
            rows.append(
                {
                    "table": table,
                    "column": column,
                    "documented": "yes",
                    "months": 0,
                    "first": "",
                    "last": "",
                    "missing_between": 0,
                }
            )
    return rows


def counted(
    root: Path, member: Member
) -> tuple[list[dict[str, object]], dict[tuple[int, str], int]]:
    """A file's rows per station, and per station and average the rows that hold it.

    Every column but the stamp and the station is read as text and only asked whether it is
    there, so no value is parsed.
    """
    import pyarrow as pa
    import pyarrow.csv as pc

    averages = [c for c in header_of(root, member) if c.endswith(AVERAGE)]
    stamps: list[Any] = []
    stations: list[Any] = []
    held: dict[tuple[int, str], int] = defaultdict(int)
    with zipfile.ZipFile(root / member.archive) as archive, archive.open(member.member) as stream:
        for batch in pc.open_csv(
            stream,
            convert_options=pc.ConvertOptions(
                include_columns=[TIME, STATION, *averages],
                column_types={
                    TIME: pa.timestamp("s"),
                    STATION: pa.int64(),
                    **dict.fromkeys(averages, pa.string()),
                },
                strings_can_be_null=True,
            ),
        ):
            station = batch.column(STATION).to_numpy(zero_copy_only=False)
            stamps.append(batch.column(TIME).to_numpy(zero_copy_only=False).astype("int64"))
            stations.append(station)
            names, place = np.unique(station, return_inverse=True)
            for column in averages:
                there = batch.column(column).is_valid().to_numpy(zero_copy_only=False)
                for name, count in zip(names, np.bincount(place, weights=there), strict=True):
                    held[int(name), column] += int(count)
    every = np.concatenate(stamps) if stamps else np.zeros(0, dtype=np.int64)
    filed = np.concatenate(stations) if stations else np.zeros(0, dtype=np.int64)
    starts = (every - PERIOD_SECONDS).astype("datetime64[s]")
    inside = starts.astype("datetime64[M]") == np.datetime64(f"{member.year}-{member.month:02d}")
    rows: list[dict[str, object]] = []
    for name in np.unique(filed):
        own = filed == name
        rows.append(
            {
                "table": member.table,
                "year": member.year,
                "month": member.month,
                "station": int(name),
                "rows": int(own.sum()),
                "instants": len(np.unique(every[own])),
                "off_the_grid": int((every[own] % PERIOD_SECONDS != 0).sum()),
                "start_outside_the_month": int((~inside[own]).sum()),
                "first": str(every[own].min().astype("datetime64[s]")),
                "last": str(every[own].max().astype("datetime64[s]")),
            }
        )
    return rows, dict(held)


def structure(root: Path, out: Path, workers: int) -> None:
    """Write what the archives hold, on everything, with no value parsed."""
    members = members_of(root)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "members.csv", [asdict(member) for member in members])
    write(out / "columns.csv", column_rows(root, members))
    read = [member for member in members if member.table in TABLES_READ]
    rows: list[dict[str, object]] = []
    held: dict[tuple[str, str, int, int], list[int]] = defaultdict(lambda: [0, 0])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for member, (counts, there) in zip(
            read, pool.map(counted, [root] * len(read), read), strict=True
        ):
            rows += counts
            filed = {int(str(row["station"])): int(str(row["rows"])) for row in counts}
            for (station, column), count in there.items():
                cell = held[member.table, column, member.year, station]
                cell[0] += count
                cell[1] += filed[station]
            print(f"{member.archive} {member.member}: {sum(filed.values()):,} rows", flush=True)
    write(out / "rows.csv", rows)
    write(
        out / "coverage.csv",
        [
            {"table": t, "column": c, "year": y, "station": s, "held": held_, "rows": rows_}
            for (t, c, y, s), (held_, rows_) in sorted(held.items())
        ],
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    counting = commands.add_parser("structure")
    counting.add_argument("--root", type=Path, required=True)
    counting.add_argument("--out", type=Path, required=True)
    counting.add_argument("--workers", type=int, default=4)
    commands.add_parser("held")
    arguments = parser.parse_args(argv)
    if arguments.command == "held":
        print(" ".join(sorted(held_unread())))
        return
    structure(arguments.root, arguments.out, arguments.workers)


if __name__ == "__main__":
    main()
