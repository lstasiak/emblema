r"""Which readings of the fault benchmark's read turbines a failed sensor wrote.

The benchmark's files hold readings no working sensor gives: a thermometer at 850 degrees or at
-3,276.7, an outside temperature at ninety. This audit counts what the reader's rules take
(``care_excerpts.failed_readings``, ``typical_span``, ``beyond_span``) and what variants of them
would, on the read turbines' files only (a file is opened through ``care_excerpts.file_of``,
which refuses a turbine held unread) and without the events' labels: a count is split by where
a row lies, in the fitted year, the scored window or the event, never by what the event is.

The excerpts of one turbine hold the same rows, so a count over a farm takes each turbine's
distinct rows once; a count of one excerpt is of its file.

It writes five tables:

- ``sensors.csv``: per farm and sensor in degrees, or in a unit of wind or rotation, how its
  readings are spread and, in degrees, how many a failed sensor wrote;
- ``outside.csv``: per sensor in degrees and excerpt with such readings, how many lie in the
  fitted year, the scored window and the event, how many only by their least or largest
  reading, the value they stand at most often, and whether they are so much of the sensor's
  fitted year that the reader keeps none of its readings;
- ``bins.csv``: per sensor in degrees with such readings, its readings by band, so the gap
  between a sensor's ceiling and a failed sensor's values can be seen;
- ``inputs.csv``: per excerpt and condition a model of normal behaviour is handed, the whole
  hours whose mean lies beyond what the farm's other turbines read, by each rule tried;
- ``input_losses.csv``: per excerpt and rule, the whole hours that would have no answer.

    uv run scripts/care_value_audit.py --root data/raw/care/CARE_To_Compare --out DIR
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.care_excerpts import (  # noqa: E402
    AVERAGE,
    CONDITIONS,
    FARMS,
    LARGEST,
    LEAST,
    SPAN_MARGIN,
    TEMPERATURE_RANGE,
    Event,
    Excerpt,
    Hours,
    beyond_span,
    extremes_of,
    failed_for_good,
    failed_readings,
    file_of,
    read_events,
    typical_span,
    units_of,
)
from scripts.wind_fleet_audit import CELSIUS  # noqa: E402

# pandas ships no type information, so a frame is whatever it hands back.
Frame = Any
Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Ints = NDArray[np.int64]

DEGREES = "degrees"
# The units whose sensors' spread is shown, as the benchmark's descriptions spell them: the
# reader holds degrees to a range, and the audit shows why it holds wind and rotation to none.
SHOWN = {**dict.fromkeys(CELSIUS, DEGREES), "m/s": "m/s", "rpm": "1/min", "1/min": "1/min"}
# The bands a temperature's readings are counted in, in degrees: below absolute zero, below the
# range, the range in parts, between a sensor's ceiling and a failed sensor's value, and the
# value an open thermometer reads.
BANDS = (-273.15, -50.0, 0.0, 100.0, 150.0, 180.0, 200.0, 210.0, 250.0, 400.0, 849.5, 850.5)
# How far beyond the other turbines' span, in the span's own width, a condition may lie: none,
# a quarter, and the reader's margin.
MARGINS = (0.0, 0.25, SPAN_MARGIN)
# The share of an excerpt's fitted whole hours without a mean, or with one beyond the span,
# from which the input is dead.
DEAD_SHARE = 0.5


def commonest(values: Floats) -> tuple[float | str, int]:
    """The value most readings stand at, to a tenth, and how many do; blank where none is."""
    known = values[~np.isnan(values)]
    if not len(known):
        return "", 0
    held, counts = np.unique(known.round(1), return_counts=True)
    return float(held[counts.argmax()]), int(counts.max())


def banded(values: Floats) -> list[int]:
    """How many readings each band holds: below the first edge, between edges, from the last."""
    known = values[~np.isnan(values)]
    return [
        int(count) for count in np.bincount(np.digitize(known, BANDS), minlength=len(BANDS) + 1)
    ]


def band_names() -> list[str]:
    edges = [f"{edge:g}" for edge in BANDS]
    return [f"below {edges[0]}", *(f"{a} to {b}" for a, b in pairwise(edges)), f"from {edges[-1]}"]


def distinct(rows: Floats) -> Ints:
    """Where each distinct row first stands: a turbine's excerpts hold the same rows."""
    keys = np.ascontiguousarray(rows).view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
    first: Ints = np.sort(np.unique(keys.ravel(), return_index=True)[1])
    return first


@dataclass(frozen=True)
class Read:
    """An excerpt's wanted averages as its file holds them, and what the reader would take.

    Attributes:
        excerpt: The rows, no reading taken for a failed sensor's.
        failed: ``[rows, columns]``, the readings a failed sensor wrote, each by itself.
        by_extreme: Those among them inside the range, failed by their least or largest reading.
        for_good: Per column, whether the reader keeps no reading of the sensor.
    """

    excerpt: Excerpt
    failed: Bools
    by_extreme: Bools
    for_good: Bools

    @classmethod
    def of(cls, excerpt: Excerpt, degrees: Sequence[bool], least: Floats, largest: Floats) -> Read:
        failed = failed_readings(excerpt.values, degrees, least, largest)
        return cls(
            excerpt,
            failed,
            failed & ~failed_readings(excerpt.values, degrees),
            failed_for_good(failed, ~np.isnan(excerpt.values), excerpt.fitted),
        )

    @property
    def in_event(self) -> Bools:
        """The rows of the event, by their place in the file."""
        event = self.excerpt.event
        rows: Bools = (self.excerpt.ids >= event.first_row) & (self.excerpt.ids <= event.last_row)
        return rows

    @property
    def cleaned(self) -> Floats:
        """The values as the reader keeps them."""
        return np.where(self.failed | self.for_good[None, :], np.nan, self.excerpt.values)


@dataclass(frozen=True)
class Span:
    """What the farm's other turbines read of a condition over their fitted whole hours.

    Attributes:
        every: The least and largest of the other turbines' hourly means.
        typical: The span most of them keep to, as the reader takes it.
    """

    every: tuple[float, float]
    typical: tuple[float, float]

    @classmethod
    def of(cls, turbines: Sequence[Floats]) -> Span:
        """The spans of each turbine's hourly means of one condition.

        Raises:
            ValueError: If no turbine holds a mean.
        """
        typical = typical_span(turbines)
        held = [means for means in turbines if not np.isnan(means).all()]
        every = (
            min(float(np.nanmin(means)) for means in held),
            max(float(np.nanmax(means)) for means in held),
        )
        return cls(every, typical)

    def outside(self, means: Floats, rule: str) -> Bools:
        """The hours whose mean lies beyond the span a rule names."""
        margin = RULES[rule]
        return beyond_span(means, self.every if margin is None else self.typical, margin or 0.0)


# Each rule tried on an input: beyond every other turbine's readings, or beyond the span most
# of them keep to, widened by a margin.
RULES: dict[str, float | None] = {
    "every": None,
    **{f"typical+{margin:g}": margin for margin in MARGINS},
}


def sensor_rows(
    farm: str, described: Mapping[str, str], reads: Sequence[Read]
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """A farm's ``sensors.csv``, ``outside.csv`` and ``bins.csv`` rows.

    ``described`` holds each shown sensor's unit, by its column of averages.
    """
    sensors: list[dict[str, object]] = []
    outside: list[dict[str, object]] = []
    bins: list[dict[str, object]] = []
    turbines: dict[int, list[Read]] = {}
    for read in reads:
        turbines.setdefault(read.excerpt.event.turbine, []).append(read)
    once: dict[int, tuple[Floats, Bools, Bools]] = {}
    for turbine, of_turbine in turbines.items():
        rows = np.concatenate([read.excerpt.values for read in of_turbine])
        failed = np.concatenate([read.failed for read in of_turbine])
        # Two rows of equal averages are one row only if the same readings failed in both: a
        # reading can fail by its least or largest alone.
        kept = distinct(np.column_stack([rows, failed.astype(np.float64)]))
        once[turbine] = (
            rows[kept],
            failed[kept],
            np.concatenate([read.by_extreme for read in of_turbine])[kept],
        )
    low, high = TEMPERATURE_RANGE
    for column, name in enumerate(reads[0].excerpt.columns):
        unit = described.get(name)
        if unit is None:
            continue
        values = np.concatenate([held[0][:, column] for held in once.values()])
        failed = np.concatenate([held[1][:, column] for held in once.values()])
        by_extreme = np.concatenate([held[2][:, column] for held in once.values()])
        known = values[~np.isnan(values)]
        spread = np.quantile(known, [0.0, 0.001, 0.5, 0.999, 1.0]) if len(known) else [""] * 5
        value, count = commonest(values[failed & ~by_extreme])
        with np.errstate(invalid="ignore"):
            below, above = int((values < low)[failed].sum()), int((values > high)[failed].sum())
        sensors.append(
            {
                "farm": farm,
                "sensor": name,
                "unit": unit,
                "turbines": len(once),
                "readings": len(known),
                "failed": int(failed.sum()),
                "below_range": below,
                "above_range": above,
                "by_extreme_alone": int(by_extreme.sum()),
                "commonest_failed": value,
                "readings_at_it": count,
                **dict(zip(("least", "p0.1", "median", "p99.9", "largest"), spread, strict=True)),
            }
        )
        if not failed.any():
            continue
        for band, held in zip(band_names(), banded(values), strict=True):
            bins.append({"farm": farm, "sensor": name, "band": band, "readings": held})
        for read in reads:
            taken = read.failed[:, column]
            if not taken.any():
                continue
            fitted, event = read.excerpt.fitted, read.in_event
            at, held = commonest(read.excerpt.values[taken & ~read.by_extreme[:, column], column])
            outside.append(
                {
                    "farm": farm,
                    "sensor": name,
                    "excerpt": f"{farm}-{read.excerpt.event.event}",
                    "turbine": read.excerpt.event.turbine,
                    "readings_fitted": int((~np.isnan(read.excerpt.values[fitted, column])).sum()),
                    "failed_fitted": int(taken[fitted].sum()),
                    "failed_for_good": bool(read.for_good[column]),
                    "failed_scored": int(taken[~fitted].sum()),
                    "failed_in_event": int(taken[event].sum()),
                    "by_extreme_alone_fitted": int(read.by_extreme[fitted, column].sum()),
                    "by_extreme_alone_scored": int(read.by_extreme[~fitted, column].sum()),
                    "commonest_failed": at,
                    "readings_at_it": held,
                }
            )
    return sensors, outside, bins


def input_rows(
    farm: str, hourly: Sequence[tuple[Excerpt, Hours, Floats]], names: Sequence[str]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """A farm's ``inputs.csv`` and ``input_losses.csv`` rows.

    ``hourly`` holds each excerpt's whole-hour means of the conditions, ``[hours, names]``, a
    failed sensor's readings already missing.
    """
    inputs: list[dict[str, object]] = []
    losses: list[dict[str, object]] = []
    for excerpt, hours, means in hourly:
        label = f"{farm}-{excerpt.event.event}"
        year = np.arange(hours.count) < hours.fitted
        whole = hours.whole
        unread = whole & np.isnan(means).any(axis=1)
        lost = {rule: np.zeros(hours.count, dtype=np.bool_) for rule in RULES}
        dead: list[str] = []
        for column, name in enumerate(names):
            turbines: dict[int, list[Floats]] = {}
            for other, other_hours, other_means in hourly:
                if other.event.turbine != excerpt.event.turbine:
                    turbines.setdefault(other.event.turbine, []).append(
                        other_means[: other_hours.fitted, column]
                    )
            span = Span.of([np.concatenate(parts) for parts in turbines.values()])
            own = means[:, column]
            held = ~np.isnan(own)
            row: dict[str, object] = {
                "farm": farm,
                "excerpt": label,
                "turbine": excerpt.event.turbine,
                "condition": name,
                "others_least": span.every[0],
                "others_largest": span.every[1],
                "typical_least": span.typical[0],
                "typical_largest": span.typical[1],
                "own_least": float(own[held].min()) if held.any() else "",
                "own_median": float(np.median(own[held])) if held.any() else "",
                "own_largest": float(own[held].max()) if held.any() else "",
            }
            for rule in RULES:
                out = span.outside(own, rule)
                lost[rule] |= out
                row[f"{rule}_fitted"] = int(out[year].sum())
                row[f"{rule}_scored"] = int(out[~year].sum())
            # A failed sensor writes readings outside its range and readings beyond the span.
            failed = (span.outside(own, f"typical+{SPAN_MARGIN:g}") | ~held) & whole & year
            if (whole & year).any() and failed.sum() >= DEAD_SHARE * (whole & year).sum():
                dead.append(name)
            inputs.append(row)
        for rule in RULES:
            losses.append(
                {
                    "farm": farm,
                    "excerpt": label,
                    "turbine": excerpt.event.turbine,
                    "rule": rule,
                    "whole_fitted": int((whole & year).sum()),
                    "whole_scored": int((whole & ~year).sum()),
                    "failed_fitted": int((unread & year).sum()),
                    "failed_scored": int((unread & ~year).sum()),
                    "lost_fitted": int(lost[rule][year].sum()),
                    "lost_scored": int(lost[rule][~year].sum()),
                    "dead_inputs": " ".join(dead),
                }
            )
    return inputs, losses


def read_with_extremes(  # pragma: no cover - reads the benchmark
    root: Path, event: Event, wanted: Sequence[str], units: Mapping[str, str]
) -> Read:
    """An excerpt's wanted averages as its file holds them, and what the reader would take.

    Every average is read, since a dropped row is told by all of them; the others are let go.
    """
    import pandas as pd

    path = file_of(root, event)
    header: Frame = pd.read_csv(path, sep=";", nrows=0).columns
    averages = [name for name in header if name.endswith(AVERAGE)]
    kept = [name for name in averages if name in set(wanted)]
    degrees = [units.get(name.removesuffix(AVERAGE), "") in CELSIUS for name in kept]
    stems = {
        name.removesuffix(AVERAGE) for name, ranged in zip(kept, degrees, strict=True) if ranged
    }
    extremes = [
        name
        for name in header
        if name.endswith((LEAST, LARGEST)) and name.rsplit("_", 1)[0] in stems
    ]
    frame: Frame = pd.read_csv(
        path,
        sep=";",
        usecols=["time_stamp", "id", "train_test", "status_type_id", *averages, *extremes],
        parse_dates=["time_stamp"],
    )
    excerpt = Excerpt.of(
        event,
        averages,
        stamps=frame.time_stamp.to_numpy().astype("datetime64[s]"),
        ids=frame.id.to_numpy(dtype=np.int64),
        training=frame.train_test.tolist(),
        status=frame.status_type_id.to_numpy(dtype=np.int64),
        values=frame[averages].to_numpy(dtype=np.float64),
        degrees=[False] * len(averages),
    )
    places = excerpt.columns_at(kept)
    held = {name: frame[name].to_numpy(dtype=np.float64) for name in extremes}
    return Read.of(
        replace(
            excerpt,
            columns=tuple(kept),
            values=excerpt.values[:, places],
            failed=excerpt.failed[:, places],
        ),
        degrees,
        extremes_of(held, kept, LEAST, len(frame)),
        extremes_of(held, kept, LARGEST, len(frame)),
    )


def written(path: Path, rows: Iterable[Mapping[str, object]]) -> None:  # pragma: no cover
    rows = list(rows)
    names: list[str] = []
    for row in rows:
        names += [name for name in row if name not in names]
    with path.open("w", newline="", encoding="utf-8") as sink:
        writer = csv.DictWriter(sink, fieldnames=names, restval="")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the benchmark
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--farm", action="append", choices=FARMS)
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict[str, object]]] = {
        name: [] for name in ("sensors", "outside", "bins", "inputs", "input_losses")
    }
    for farm in arguments.farm or FARMS:
        units = units_of(arguments.root, farm)
        names = [f"{name}{AVERAGE}" for name in CONDITIONS[farm]]
        described = {
            f"{name}{AVERAGE}": SHOWN[unit] for name, unit in units.items() if unit in SHOWN
        }
        wanted = list(dict.fromkeys([*names, *described]))
        reads = [
            read_with_extremes(arguments.root, event, wanted, units)
            for event in read_events(arguments.root, (farm,))
        ]
        sensors, outside, bins = sensor_rows(farm, described, reads)
        hourly = []
        for read in reads:
            hours = Hours.of(read.excerpt)
            places = read.excerpt.columns_at(names)
            hourly.append(
                (read.excerpt, hours, hours.readings(read.cleaned[:, places]).mean(axis=2))
            )
        inputs, losses = input_rows(farm, hourly, names)
        for name, rows in zip(tables, (sensors, outside, bins, inputs, losses), strict=True):
            tables[name] += rows
        print(f"{farm}: {len(reads)} excerpts, {len(outside)} sensor-excerpts to show", flush=True)
    for name, rows in tables.items():
        written(arguments.out / f"{name}.csv", rows)


if __name__ == "__main__":  # pragma: no cover
    main()
