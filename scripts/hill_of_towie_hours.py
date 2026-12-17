r"""A wind farm of another maker, read from its publisher's archives.

Hill of Towie's ten-minute tables come as one archive a year, in it one file a table and month,
and in a file the rows of every turbine, told apart by their station. A row is stamped with the
end of its ten minutes, in UTC.

    uv run scripts/hill_of_towie_hours.py structure --root data/raw/hill_of_towie --out DIR
    uv run scripts/hill_of_towie_hours.py held
    uv run scripts/hill_of_towie_hours.py hours --root data/raw/hill_of_towie --out DIR

``structure`` reads every archive and parses no value: a cell is a text that is there, or is
empty or a word for a missing value.
It writes ``members.csv`` (every file of every archive: its table, month and unpacked bytes),
``columns.csv`` (per table and column: the months that hold it, the first and the last, and
whether the publisher's description names it), ``rows.csv`` (per table read, month and station:
its rows, its distinct instants, the stamps off the ten-minute grid and the rows whose ten
minutes start outside the file's month) and ``coverage.csv`` (per table read, average, year and
station: the rows that hold it). ``held`` prints the turbines held unread for one final reading.
The numbers describe the data and belong in no result.

``hours`` reads the turbines not held unread, before the years held unread, and writes each as
``fleet_hours.py`` loads a turbine: ``hourly-<turbine>.npz``, the hourly mean and count of each
channel of the maker's layout, in the scores the other farms' publications give theirs. A row's
hour is the one its ten minutes start in. A reading outside its unit's physical range is removed;
each channel's statistics are fitted on the readings before 2020 and kept in ``statistics.json``,
which each turbine's ``hourly-<turbine>.json`` names with its digest; ``values.csv`` lists, per
channel, what was read, what was removed and how the kept readings are scored. A turbine held
unread shares its files with the others: its rows are dropped by station while they are still
text, and no archive of a year held unread is opened.

    uv run scripts/hill_of_towie_hours.py hours --root data/raw/hill_of_towie --out DIR \
        --held unread|read --opened-by COMMIT --statistics FILE DIGEST

``hours --held`` is the one reading of the years held unread, behind its door
(``fleet_held_out.py``): 2023 and 2024 of the turbines held unread, or of those read, in the
scores the file of statistics of the reading before holds, which must be the one the digest
names; nothing is fitted. A turbine held unread is read from 2023 alone, its years before never,
and no archive from 2025 on is opened. Of the values it writes counts alone.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import re
import sys
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics  # noqa: E402
from emblema.catalog.domain.channels.normalisation import Normalisation  # noqa: E402
from scripts.fleet_held_out import (  # noqa: E402
    HeldUnreadError,
    Opening,
    mark,
    opened,
    record,
)
from scripts.fleet_hours import HELD_UNTIL, ORIGIN, READ_UNTIL, SIEMENS, hour_of  # noqa: E402
from scripts.wind_fleet_audit import BOUND, PHYSICAL_RANGES, held_out, write  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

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
SLOTS_PER_HOUR = 6
# The statistics a reading is scored by are fitted on the readings before this day, so a turbine
# read as new in the years after is scored in units from the farm's past.
FITTED_UNTIL = date(2020, 1, 1)
# The least robust deviation as a share of the standard one, as the other farms are published.
ROBUST_FLOOR = 0.05
AMBIENT = "wtc_AmbieTmp_mean"
# The table each channel read is filed in.
TABLE_OF = {
    **dict.fromkeys((*SIEMENS.targets, AMBIENT), "tblSCTurTemp"),
    "wtc_AcWindSp_mean": "tblSCTurbine",
    "wtc_MainSRpm_mean": "tblSCTurbine",
    "wtc_PitcPosA_mean": "tblSCTurbine",
    "wtc_ActPower_mean": "tblSCTurGrid",
}
# The unit whose physical range a channel's readings are held to; a channel of another unit is
# read as it stands, as the other farms' power and blade angle are.
UNIT_OF = {
    **dict.fromkeys((*SIEMENS.targets, AMBIENT), "°C"),
    "wtc_AcWindSp_mean": "m/s",
    "wtc_MainSRpm_mean": "RPM",
}
MEMBER = re.compile(r"(?P<table>tbl[A-Za-z]+)_(?P<year>\d{4})_(?P<month>\d{2})\.csv")


def held_unread() -> frozenset[str]:
    """The turbines no reading opens: the first half of the farm in the seeded order."""
    return frozenset(held_out(FARM, TURBINES, len(TURBINES) // 2, SEED))


@dataclass(frozen=True)
class Reach:
    """The turbines and the days a reading of the farm's files takes.

    Invariant: without an opening, turbines not held unread and days before the years held
    unread; a turbine held unread from those years on alone; no day from their end on.
    """

    turbines: tuple[str, ...]
    first: date = ORIGIN
    until: date = READ_UNTIL
    opening: Opening | None = None

    def __post_init__(self) -> None:
        if not ORIGIN <= self.first < self.until:
            raise ValueError(f"a reading runs from a day to a later one, not {self.first} on")
        held = sorted(held_unread().intersection(self.turbines))
        if self.opening is None and (held or self.until > READ_UNTIL):
            raise HeldUnreadError(
                f"turbines {held} and days to {self.until} are read behind the door alone"
            )
        if held and self.first < READ_UNTIL:
            raise HeldUnreadError(f"turbines {held} are never read before {READ_UNTIL}")
        if self.until > HELD_UNTIL:
            raise HeldUnreadError(f"no day from {HELD_UNTIL} on is read")

    @property
    def stations(self) -> dict[int, str]:
        """The stations the reading keeps, with their turbines."""
        return {station_of(turbine): turbine for turbine in self.turbines}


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


def as_text(columns: Sequence[str]) -> Any:
    """Options that read a table's stamp and station and leave the columns named as text."""
    import pyarrow as pa
    import pyarrow.csv as pcsv

    return pcsv.ConvertOptions(
        include_columns=[TIME, STATION, *columns],
        column_types={
            TIME: pa.timestamp("s"),
            STATION: pa.int64(),
            **dict.fromkeys(columns, pa.string()),
        },
        strings_can_be_null=True,
    )


def counted(
    root: Path, member: Member
) -> tuple[list[dict[str, object]], dict[tuple[int, str], int]]:
    """A file's rows per station, and per station and average the rows that hold it.

    Every column but the stamp and the station is read as text and only asked whether it is
    there, so no value is parsed.
    """
    import pyarrow.csv as pc

    averages = [c for c in header_of(root, member) if c.endswith(AVERAGE)]
    stamps: list[Any] = []
    stations: list[Any] = []
    held: dict[tuple[int, str], int] = defaultdict(int)
    with zipfile.ZipFile(root / member.archive) as archive, archive.open(member.member) as stream:
        for batch in pc.open_csv(stream, convert_options=as_text(averages)):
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


def slot_of(day: date) -> int:
    """The ten minutes that start a day, counted from the axis's origin."""
    return hour_of(day) * SLOTS_PER_HOUR


def read_reach() -> Reach:
    """What a reading takes with no door: the turbines not held unread, before the years held."""
    held = held_unread()
    return Reach(tuple(turbine for turbine in TURBINES if turbine not in held))


def member_of(table: str, year: int, month: int, reach: Reach) -> tuple[str, str]:
    """The archive a table's month lies in and the file's name there.

    The one way a reading comes to a file, so that none of a year held unread is opened but
    by a reach its door gave.

    Raises:
        HeldUnreadError: If the month lies in years the reach does not take.
    """
    if date(year, month, 1) >= reach.until:
        raise HeldUnreadError(f"{table} of {year}-{month:02d} is held unread")
    return f"{year}.zip", f"{table}_{year}_{month:02d}.csv"


def read_month(
    root: Path, table: str, year: int, month: int, reach: Reach
) -> tuple[Ints, Ints, Floats] | None:
    """A table's month for the reach's turbines: stations, ten-minute slots, the table's channels.

    A row's slot is the ten minutes it starts in, counted from the axis's origin. The rows of a
    station the reach does not take, and those starting outside its days, are dropped while
    every value is still text; only what is left is made a number. ``None`` where the archive
    holds no such month.

    Raises:
        ValueError: If a stamp is off the ten-minute grid or a station holds an instant twice.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pcsv

    archive_name, member = member_of(table, year, month, reach)
    columns = [channel for channel in SIEMENS.channels if TABLE_OF[channel] == table]
    read = np.asarray(sorted(reach.stations), dtype=np.int64)
    origin = int(np.datetime64(ORIGIN, "s").astype(np.int64))
    first = origin + slot_of(reach.first) * PERIOD_SECONDS
    until = origin + slot_of(reach.until) * PERIOD_SECONDS
    stations: list[Ints] = []
    starts: list[Ints] = []
    values: list[Floats] = []
    with zipfile.ZipFile(root / archive_name) as archive:
        if member not in archive.namelist():
            return None
        with archive.open(member) as stream:
            for batch in pcsv.open_csv(stream, convert_options=as_text(columns)):
                station = batch.column(STATION).to_numpy(zero_copy_only=False)
                stamp = batch.column(TIME).to_numpy(zero_copy_only=False).astype("int64")
                start = stamp - PERIOD_SECONDS
                kept = np.isin(station, read) & (start >= first) & (start < until)
                if not kept.any():
                    continue
                rows = batch.filter(pa.array(kept))
                stations.append(station[kept])
                starts.append(start[kept])
                values.append(
                    np.column_stack(
                        [
                            pc.cast(rows.column(c), pa.float64()).to_numpy(zero_copy_only=False)
                            for c in columns
                        ]
                    )
                )
    if not stations:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, len(columns)))
    filed, begun = np.concatenate(stations), np.concatenate(starts) - origin
    if (begun % PERIOD_SECONDS).any():
        raise ValueError(f"{member} holds a stamp off the ten-minute grid")
    slots = begun // PERIOD_SECONDS
    if len(np.unique(np.stack([filed, slots]), axis=1).T) != len(filed):
        raise ValueError(f"{member} holds an instant of a station twice")
    return filed, slots, np.concatenate(values)


def assembled(root: Path, workers: int, reach: Reach) -> tuple[dict[str, Floats], int]:
    """Each of the reach's turbines as ``[ten-minute slots, channels]``, and the months read.

    The slots run from the reach's first day. The tables are joined by station and slot. The row
    that ends one month's file starts the next one's; where both hold a channel they must agree.

    Raises:
        ValueError: If two files give one station's slot two values of a channel.
    """
    years = sorted(
        int(path.stem)
        for path in root.iterdir()
        if ARCHIVE.fullmatch(path.name)
        and reach.first.year <= int(path.stem)
        and date(int(path.stem), 1, 1) < reach.until
    )
    months = [(table, year, m) for year in years for m in range(1, 13) for table in TABLES_READ]
    if not months:
        raise ValueError(f"{root} holds no archive of {reach.first} to {reach.until}")
    turbines = reach.stations
    begun = slot_of(reach.first)
    out = {
        turbine: np.full((slot_of(reach.until) - begun, len(SIEMENS.channels)), np.nan)
        for turbine in turbines.values()
    }
    read = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tables = zip(*months, strict=True)
        found_months = pool.map(
            read_month, itertools.repeat(root), *tables, itertools.repeat(reach)
        )
        for (table, year, month), found in zip(months, found_months, strict=True):
            if found is None:
                continue
            read += 1
            stations, slots, values = found
            columns = [i for i, c in enumerate(SIEMENS.channels) if TABLE_OF[c] == table]
            for station, turbine in turbines.items():
                own = stations == station
                at = np.ix_(slots[own] - begun, columns)
                before, now = out[turbine][at], values[own]
                both = np.isfinite(before) & np.isfinite(now)
                if (before[both] != now[both]).any():
                    raise ValueError(
                        f"{table} of {year}-{month:02d} disagrees with the file before"
                    )
                out[turbine][at] = np.where(np.isfinite(now), now, before)
    return out, read


def cleaned(values: Floats) -> tuple[Floats, Ints, Ints]:
    """The readings with those outside their unit's physical range removed, and how many were.

    Returns the readings and, per channel, the readings below the range and above it.
    """
    out = values.copy()
    below = np.zeros(values.shape[1], dtype=np.int64)
    above = np.zeros(values.shape[1], dtype=np.int64)
    for column, channel in enumerate(SIEMENS.channels):
        if channel not in UNIT_OF:
            continue
        low, high = PHYSICAL_RANGES[UNIT_OF[channel]]
        with np.errstate(invalid="ignore"):
            under, over = values[:, column] < low, values[:, column] > high
        below[column], above[column] = under.sum(), over.sum()
        out[under | over, column] = np.nan
    return out, below, above


def fitted(readings: Mapping[str, Floats]) -> list[ChannelStatistics]:
    """Each channel's statistics over every turbine's readings before ``FITTED_UNTIL``.

    Raises:
        ValueError: If a channel holds no reading there.
    """
    until = slot_of(FITTED_UNTIL)
    out = []
    for column, channel in enumerate(SIEMENS.channels):
        pooled = np.concatenate([values[:until, column] for values in readings.values()])
        pooled = pooled[np.isfinite(pooled)]
        if not pooled.size:
            raise ValueError(f"{channel} holds no reading before {FITTED_UNTIL}")
        median = float(np.median(pooled))
        out.append(
            ChannelStatistics(
                count=int(pooled.size),
                mean=float(pooled.mean()),
                std=float(pooled.std()),
                normalisation=Normalisation.ROBUST,
                median=median,
                mad=float(np.median(np.abs(pooled - median))),
                bound=BOUND,
                floor=ROBUST_FLOOR,
            )
        )
    return out


def scored(values: Floats, statistics: Sequence[ChannelStatistics]) -> Floats:
    """The readings in each channel's score.

    A robust score is a line in the raw value, held to its bound, so the line is read off the
    statistics once per channel: the rule for a deviation that vanishes or lies under its floor
    stays theirs.
    """
    centres = np.asarray([s.denormalise(0.0) for s in statistics])
    scales = np.asarray([s.denormalise(1.0) for s in statistics]) - centres
    bounds = np.asarray([s.normalise(float("inf")) for s in statistics])
    out: Floats = np.clip((values - centres) / scales, -bounds, bounds)
    return out


def hourly(scores: Floats) -> tuple[Ints, NDArray[np.float32], NDArray[np.int32]]:
    """The hours that hold a reading, and each channel's mean and count of readings in them."""
    by_hour = scores.reshape(-1, SLOTS_PER_HOUR, scores.shape[1])
    counts = np.isfinite(by_hour).sum(axis=1)
    sums = np.where(np.isfinite(by_hour), by_hour, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore"):
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    held = counts.any(axis=1)
    return np.flatnonzero(held), means[held].astype(np.float32), counts[held].astype(np.int32)


def statistics_in(stated: Mapping[str, Any]) -> dict[str, ChannelStatistics]:
    """Each channel's statistics as a file of statistics states them."""
    return {
        channel: ChannelStatistics(
            count=found["count"],
            mean=found["mean"],
            std=found["std"],
            normalisation=Normalisation.ROBUST,
            median=found["median"],
            mad=found["mad"],
            bound=stated["bound"],
            floor=stated["floor"],
        )
        for channel, found in stated["channels"].items()
    }


def adopted(statistics: Path, digest: str) -> tuple[list[ChannelStatistics], bytes]:
    """The statistics an earlier reading fitted, in the layout's order, and the file's bytes.

    Raises:
        ValueError: If the file is not the one the digest names, or scores no channel read.
    """
    data = statistics.read_bytes()
    found = f"sha256:{hashlib.sha256(data).hexdigest()}"
    if found != digest:
        raise ValueError(f"{statistics} is {found}, not the {digest} named")
    scores = statistics_in(json.loads(data))
    missing = [channel for channel in SIEMENS.channels if channel not in scores]
    if missing:
        raise ValueError(f"{statistics} scores no {missing}")
    return [scores[channel] for channel in SIEMENS.channels], data


@dataclass(frozen=True)
class Tally:
    """What a reading's values came to, per channel of the layout."""

    kept: Ints
    bounded: Ints
    lowest: Floats
    highest: Floats
    hours: int


def written_turbines(
    out: Path,
    readings: Mapping[str, Floats],
    statistics: Sequence[ChannelStatistics],
    digest: str,
    reach: Reach,
) -> Tally:
    """Write each turbine's hourly means in its channels' scores, and tell what they came to."""
    kept = np.zeros(len(SIEMENS.channels), dtype=np.int64)
    bounded = np.zeros(len(SIEMENS.channels), dtype=np.int64)
    lowest = np.full(len(SIEMENS.channels), np.inf)
    highest = np.full(len(SIEMENS.channels), -np.inf)
    stations = {turbine: station for station, turbine in reach.stations.items()}
    total = 0
    for turbine, values in readings.items():
        scores = scored(values, statistics)
        kept += np.isfinite(values).sum(axis=0)
        bounded += (np.abs(scores) >= BOUND).sum(axis=0)
        lowest = np.fmin(lowest, np.fmin.reduce(values, axis=0))
        highest = np.fmax(highest, np.fmax.reduce(values, axis=0))
        held, means, counts = hourly(scores)
        total += len(held)
        np.savez(
            out / f"hourly-{turbine}.npz",
            hours=held + hour_of(reach.first),
            channels=np.asarray(SIEMENS.channels),
            means=means,
            counts=counts,
        )
        (out / f"hourly-{turbine}.json").write_text(
            json.dumps(
                {
                    "statistics": ["statistics.json", digest],
                    "corpus": "hill_of_towie",
                    "system": turbine,
                    "station": stations[turbine],
                    "hours": len(held),
                    "channels": len(SIEMENS.channels),
                },
                indent=2,
            )
            + "\n"
        )
        print(f"{turbine}: {len(held):,} hours", flush=True)
    return Tally(kept, bounded, lowest, highest, total)


def cleaned_readings(
    every: Mapping[str, Floats],
) -> tuple[dict[str, Floats], Ints, Ints]:
    """The turbines that hold a reading, cleaned, and the readings removed below and above."""
    # A turbine with no reading in the days read has nothing to be read as.
    readings = {turbine: values for turbine, values in every.items() if np.isfinite(values).any()}
    below = np.zeros(len(SIEMENS.channels), dtype=np.int64)
    above = np.zeros(len(SIEMENS.channels), dtype=np.int64)
    for turbine, values in readings.items():
        readings[turbine], under, over = cleaned(values)
        below, above = below + under, above + over
    return readings, below, above


def hours(root: Path, out: Path, workers: int) -> None:
    """Write the turbines read as hourly means in their channels' scores, and what was read."""
    reach = read_reach()
    every, months = assembled(root, workers, reach)
    readings, below, above = cleaned_readings(every)
    statistics = fitted(readings)
    out.mkdir(parents=True, exist_ok=True)
    stated = {
        "farm": FARM,
        "turbines": sorted(readings),
        "months_read": months,
        "fitted_until": FITTED_UNTIL.isoformat(),
        "read_until": READ_UNTIL.isoformat(),
        "bound": BOUND,
        "floor": ROBUST_FLOOR,
        "channels": {
            channel: {
                "count": s.count,
                "mean": s.mean,
                "std": s.std,
                "median": s.median,
                "mad": s.mad,
            }
            for channel, s in zip(SIEMENS.channels, statistics, strict=True)
        },
    }
    written = json.dumps(stated, indent=2) + "\n"
    (out / "statistics.json").write_text(written)
    digest = f"sha256:{hashlib.sha256(written.encode()).hexdigest()}"
    tally = written_turbines(out, readings, statistics, digest, reach)
    centres = [s.denormalise(0.0) for s in statistics]
    write(
        out / "values.csv",
        [
            {
                "channel": channel,
                "readings": int(tally.kept[i] + below[i] + above[i]),
                "removed_below": int(below[i]),
                "removed_above": int(above[i]),
                "lowest_kept": float(tally.lowest[i]),
                "highest_kept": float(tally.highest[i]),
                "fitted_on": s.count,
                "median": s.median,
                "deviation": s.denormalise(1.0) - centres[i],
                "standard_deviation": s.std,
                "at_the_bound": int(tally.bounded[i]),
            }
            for i, (channel, s) in enumerate(zip(SIEMENS.channels, statistics, strict=True))
        ],
    )


def adopted_hours(
    root: Path, out: Path, workers: int, reach: Reach, statistics: Path, digest: str
) -> Tally:
    """Write the reach's turbines as hourly means in scores an earlier reading fitted.

    Nothing is fitted: the file of statistics, which must be the one ``digest`` names, is
    copied beside the hourly means, so that they name the scores they were given. Of the
    values, ``values.csv`` holds counts alone.

    Raises:
        ValueError: If the file of statistics is another than the digest names.
    """
    scores, data = adopted(statistics, digest)
    every, _ = assembled(root, workers, reach)
    readings, below, above = cleaned_readings(every)
    out.mkdir(parents=True, exist_ok=True)
    (out / "statistics.json").write_bytes(data)
    tally = written_turbines(out, readings, scores, digest, reach)
    write(
        out / "values.csv",
        [
            {
                "channel": channel,
                "readings": int(tally.kept[i] + below[i] + above[i]),
                "removed_below": int(below[i]),
                "removed_above": int(above[i]),
                "at_the_bound": int(tally.bounded[i]),
            }
            for i, channel in enumerate(SIEMENS.channels)
        ],
    )
    return tally


def held_hours(
    root: Path, out: Path, workers: int, *, which: str, opened_by: str, statistics: tuple[str, str]
) -> None:
    """The one reading of the years held unread, behind its door, written as ``hours`` writes.

    ``which`` names the turbines: those held ``unread``, or those ``read`` before, whose
    years held unread a farm read as new is read on beside.

    Raises:
        HeldUnreadError: If the door does not open for ``opened_by``.
    """
    opening = opened(opened_by)
    held = held_unread()
    turbines = tuple(t for t in TURBINES if (t in held) == (which == "unread"))
    reach = Reach(turbines, READ_UNTIL, HELD_UNTIL, opening)
    # The directory names its declaration before it holds a value.
    mark(out, opening)
    tally = adopted_hours(root, out, workers, reach, Path(statistics[0]), statistics[1])
    record(
        opening,
        {
            "purpose": "hours",
            "farm": "hill_of_towie",
            "turbines": len(turbines),
            "hours": tally.hours,
            "readings": int(tally.kept.sum()),
        },
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    counting = commands.add_parser("structure")
    counting.add_argument("--root", type=Path, required=True)
    counting.add_argument("--out", type=Path, required=True)
    counting.add_argument("--workers", type=int, default=4)
    commands.add_parser("held")
    reading = commands.add_parser("hours")
    reading.add_argument("--root", type=Path, required=True)
    reading.add_argument("--out", type=Path, required=True)
    reading.add_argument("--workers", type=int, default=4)
    reading.add_argument("--held", choices=("unread", "read"), help="the years held unread, of")
    reading.add_argument("--opened-by", metavar="COMMIT", help="the declaration's commit on main")
    reading.add_argument(
        "--statistics", nargs=2, metavar=("FILE", "DIGEST"), help="the scores adopted"
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "held":
        print(" ".join(sorted(held_unread())))
        return
    if arguments.command == "structure":
        structure(arguments.root, arguments.out, arguments.workers)
        return
    behind_the_door = (arguments.held, arguments.opened_by, arguments.statistics)
    if not any(behind_the_door):
        hours(arguments.root, arguments.out, arguments.workers)
        return
    if not all(behind_the_door):
        parser.error("--held, --opened-by and --statistics go together")
    held_hours(
        arguments.root,
        arguments.out,
        arguments.workers,
        which=arguments.held,
        opened_by=arguments.opened_by,
        statistics=tuple(arguments.statistics),
    )


if __name__ == "__main__":
    main()
