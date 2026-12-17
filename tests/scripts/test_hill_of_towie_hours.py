"""A farm of another maker read from its archives: what they hold, and the turbines held unread."""

import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics
from emblema.catalog.domain.channels.normalisation import Normalisation
from scripts import fleet_hours, hill_of_towie_hours
from scripts.fleet_held_out import LOG, SIDECAR, HeldUnreadError, opened, opening_of
from scripts.fleet_hours import HELD_UNTIL, READ_UNTIL, SIEMENS, hour_of, loaded
from scripts.hill_of_towie_hours import (
    DESCRIPTION,
    STATION,
    TABLE_OF,
    TABLES_READ,
    TIME,
    TURBINES,
    Member,
    Reach,
    adopted,
    adopted_hours,
    cleaned,
    column_rows,
    counted,
    fitted,
    held_hours,
    held_unread,
    hours,
    main,
    member_of,
    members_of,
    read_month,
    read_reach,
    scored,
    station_of,
    structure,
)
from tests.support.held_out_tree import declared, git

FIRST, SECOND, THIRD = 2304510, 2304511, 2304512


def archive(root: Path, year: int, files: dict[str, str]) -> None:
    with zipfile.ZipFile(root / f"{year}.zip", "w") as packed:
        for name, text in files.items():
            packed.writestr(name, text)


def described(root: Path, fields: dict[str, str]) -> None:
    lines = ["Field Description,Manufacturer Name,Table,Unit"]
    lines += [f"a field,{name},{table},\N{DEGREE SIGN}C" for name, table in fields.items()]
    (root / DESCRIPTION).write_text("\n".join(lines) + "\n", encoding="cp1252")


def table(columns: str, *rows: str) -> str:
    return "\n".join([f"TimeStamp,StationId,{columns}", *rows]) + "\n"


def test_the_first_half_of_the_farm_in_the_seeded_order_is_held_unread() -> None:
    held = held_unread()

    assert sorted(held) == ["T02", "T03", "T08", "T09", "T11", "T12", "T14", "T15", "T16", "T21"]
    assert len(held) == len(TURBINES) // 2
    assert held < set(TURBINES)


def test_a_turbines_station_is_its_number_past_the_publishers_offset() -> None:
    assert (station_of("T01"), station_of("T21")) == (FIRST, 2304530)
    with pytest.raises(ValueError, match="no turbine T22"):
        station_of("T22")


def test_every_file_of_a_yearly_archive_is_one_tables_month(tmp_path: Path) -> None:
    archive(tmp_path, 2019, {"tblSCTurTemp_2019_12.csv": "x", "tblSCTurGrid_2019_01.csv": "xy"})
    (tmp_path / "lidar_data.zip").write_bytes(b"")

    assert members_of(tmp_path) == [
        Member("2019.zip", "tblSCTurTemp_2019_12.csv", "tblSCTurTemp", 2019, 12, 1),
        Member("2019.zip", "tblSCTurGrid_2019_01.csv", "tblSCTurGrid", 2019, 1, 2),
    ]


@pytest.mark.parametrize(
    ("name", "refusal"),
    [
        ("notes.txt", "no table's month"),
        ("tblSCTurTemp_2020_01.csv", "of another year"),
        ("tblSCTurTemp_2019_13.csv", "of another year"),
    ],
)
def test_an_archive_shaped_otherwise_is_refused(tmp_path: Path, name: str, refusal: str) -> None:
    archive(tmp_path, 2019, {name: "x"})

    with pytest.raises(ValueError, match=refusal):
        members_of(tmp_path)


def test_a_column_is_listed_with_its_months_and_whether_the_publisher_names_it(
    tmp_path: Path,
) -> None:
    described(tmp_path, {"a_mean": "tblSCTurTemp", "c_mean": "tblSCTurTemp", "b_mean": "tblOther"})
    archive(
        tmp_path,
        2019,
        {
            "tblSCTurTemp_2019_01.csv": table("a_mean,b_mean"),
            "tblSCTurTemp_2019_02.csv": table("a_mean"),
            "tblSCTurTemp_2019_03.csv": table("a_mean,b_mean"),
        },
    )

    listed = column_rows(tmp_path, members_of(tmp_path))
    rows = {row["column"]: row for row in listed if row["table"] == "tblSCTurTemp"}

    assert rows["a_mean"] == {
        "table": "tblSCTurTemp",
        "column": "a_mean",
        "documented": "yes",
        "months": 3,
        "first": "2019-01",
        "last": "2019-03",
        "missing_between": 0,
    }
    # Named by the publisher under another table, so not named here; and gone for a month.
    assert (rows["b_mean"]["documented"], rows["b_mean"]["missing_between"]) == ("", 1)
    # Named by the publisher and in no file, under either table.
    assert (rows["c_mean"]["months"], rows["c_mean"]["first"]) == (0, "")
    assert [row["months"] for row in listed if row["table"] == "tblOther"] == [0]


def test_a_files_rows_are_counted_by_station_and_no_value_is_parsed(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    archive(
        tmp_path,
        2019,
        {
            "tblSCTurTemp_2019_02.csv": table(
                "a_mean,a_max,b_mean",
                # The first row's ten minutes end as the month starts, so they lie in January.
                f"2019-02-01 00:00:00,{FIRST},not a number,9,1.5",
                f"2019-02-01 00:10:00,{FIRST},,9,2.5",
                f"2019-02-01 00:10:00,{FIRST},3.5,9,",
                f"2019-02-01 00:17:00,{FIRST},4.5,9,",
                f"2019-02-01 00:10:00,{SECOND},5.5,9,6.5",
            )
        },
    )
    (member,) = members_of(tmp_path)

    rows, held = counted(tmp_path, member)

    assert rows == [
        {
            "table": "tblSCTurTemp",
            "year": 2019,
            "month": 2,
            "station": FIRST,
            "rows": 4,
            "instants": 3,
            "off_the_grid": 1,
            "start_outside_the_month": 1,
            "first": "2019-02-01T00:00:00",
            "last": "2019-02-01T00:17:00",
        },
        {
            "table": "tblSCTurTemp",
            "year": 2019,
            "month": 2,
            "station": SECOND,
            "rows": 1,
            "instants": 1,
            "off_the_grid": 0,
            "start_outside_the_month": 0,
            "first": "2019-02-01T00:10:00",
            "last": "2019-02-01T00:10:00",
        },
    ]
    assert held == {
        (FIRST, "a_mean"): 3,
        (FIRST, "b_mean"): 2,
        (SECOND, "a_mean"): 1,
        (SECOND, "b_mean"): 1,
    }


def test_the_structure_is_written_for_the_tables_read_over_every_year(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    root, out = tmp_path / "raw", tmp_path / "out"
    root.mkdir()
    described(root, {"a_mean": "tblSCTurTemp"})
    for year in (2022, 2023):
        archive(
            root,
            year,
            {
                f"tblSCTurTemp_{year}_05.csv": table(
                    "a_mean",
                    f"{year}-05-02 00:10:00,{FIRST},1",
                    f"{year}-05-02 00:20:00,{FIRST},",
                    f"{year}-05-02 00:10:00,{THIRD},2",
                ),
                f"tblAlarmLog_{year}_05.csv": "TimeStamp,StationId,Alarmcode\n",
            },
        )

    structure(root, out, workers=1)

    assert (out / "members.csv").read_text().count("\n") == 5
    assert "tblAlarmLog" not in (out / "rows.csv").read_text()
    assert (out / "coverage.csv").read_text().splitlines() == [
        "table,column,year,station,held,rows",
        f"tblSCTurTemp,a_mean,2022,{FIRST},1,2",
        f"tblSCTurTemp,a_mean,2022,{THIRD},1,1",
        f"tblSCTurTemp,a_mean,2023,{FIRST},1,2",
        f"tblSCTurTemp,a_mean,2023,{THIRD},1,1",
    ]


HUB = "wtc_HubTemp_mean"
GEAR_OIL = "wtc_GeOilTmp_mean"
Row = tuple[str, int, str | dict[str, str]]


def farm_month(year: int, month: int, rows: list[Row]) -> dict[str, str]:
    """The three tables read, for one month: each row a stamp, a station and its cells' text.

    One text serves every channel; a mapping names a channel's own and the rest under ``*``.
    """
    files = {}
    for name in TABLES_READ:
        columns = [channel for channel in SIEMENS.channels if TABLE_OF[channel] == name]
        lines = [",".join([TIME, STATION, "wtc_Unread_max", *columns])]
        for stamp, station, texts in rows:
            cells = [
                texts if isinstance(texts, str) else texts.get(channel, texts["*"])
                for channel in columns
            ]
            lines.append(",".join([stamp, str(station), "9", *cells]))
        files[f"{name}_{year}_{month:02d}.csv"] = "\n".join(lines) + "\n"
    return files


def test_a_reading_comes_to_a_file_only_before_the_years_held_unread() -> None:
    assert member_of("tblSCTurTemp", 2022, 12, read_reach()) == (
        "2022.zip",
        "tblSCTurTemp_2022_12.csv",
    )
    for year, month in ((2023, 1), (2026, 4)):
        with pytest.raises(HeldUnreadError, match="is held unread"):
            member_of("tblSCTurTemp", year, month, read_reach())


def test_a_month_is_read_by_the_start_of_its_ten_minutes_and_what_is_held_is_never_parsed(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pyarrow")
    archive(
        tmp_path,
        2022,
        farm_month(
            2022,
            12,
            [
                ("2022-12-31 23:50:00", FIRST, "1.5"),
                # Its ten minutes are the year's last, though its stamp is the next year's.
                ("2023-01-01 00:00:00", FIRST, {HUB: "", "*": "2.5"}),
                ("2023-01-01 00:10:00", FIRST, "starts in a year held unread"),
                ("2022-12-31 23:50:00", SECOND, "a turbine held unread"),
            ],
        ),
    )
    archive(
        tmp_path,
        2016,
        farm_month(
            2016,
            1,
            [
                ("2016-01-01 00:00:00", FIRST, "starts in 2015"),
                ("2016-01-01 00:10:00", FIRST, "3.5"),
            ],
        ),
    )

    found = read_month(tmp_path, "tblSCTurTemp", 2022, 12, read_reach())
    before = read_month(tmp_path, "tblSCTurTemp", 2016, 1, read_reach())

    assert found is not None
    assert before is not None
    stations, slots, values = found
    last = hour_of(date(2023, 1, 1)) * 6 - 1
    assert (stations.tolist(), slots.tolist()) == ([FIRST, FIRST], [last - 1, last])
    columns = [channel for channel in SIEMENS.channels if TABLE_OF[channel] == "tblSCTurTemp"]
    assert values.shape == (2, len(columns)) == (2, 31)
    assert values[0].tolist() == [1.5] * 31
    assert np.isnan(values[1, columns.index(HUB)])
    assert np.nansum(values[1]) == 2.5 * 30
    # The axis's first ten minutes are read; the row before them is not.
    assert (before[1].tolist(), before[2].tolist()) == ([0], [[3.5] * 31])
    assert read_month(tmp_path, "tblSCTurTemp", 2022, 11, read_reach()) is None


@pytest.mark.parametrize(
    ("rows", "refusal"),
    [
        ([("2020-01-01 00:17:00", FIRST, "1")], "off the ten-minute grid"),
        ([("2020-01-01 00:10:00", FIRST, "1"), ("2020-01-01 00:10:00", FIRST, "1")], "twice"),
    ],
)
def test_a_month_off_the_grid_or_holding_an_instant_twice_is_refused(
    tmp_path: Path, rows: list[Row], refusal: str
) -> None:
    pytest.importorskip("pyarrow")
    archive(tmp_path, 2020, farm_month(2020, 1, rows))

    with pytest.raises(ValueError, match=refusal):
        read_month(tmp_path, "tblSCTurbine", 2020, 1, read_reach())


def test_a_reading_that_is_no_number_is_refused_on_a_turbine_read(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    archive(tmp_path, 2020, farm_month(2020, 1, [("2020-01-01 00:10:00", FIRST, "high")]))

    with pytest.raises(pyarrow.ArrowInvalid):
        read_month(tmp_path, "tblSCTurGrid", 2020, 1, read_reach())


def written_farm(root: Path, boundary: str = "20") -> None:
    """Two turbines read and one held over the turn of 2019, and an archive never to be opened."""
    root.mkdir()
    fourth = station_of("T04")
    archive(
        root,
        2019,
        farm_month(
            2019,
            12,
            [
                ("2019-12-31 23:10:00", FIRST, "10"),
                ("2019-12-31 23:20:00", FIRST, "20"),
                ("2019-12-31 23:30:00", FIRST, "30"),
                # The instant both files hold; this one lacks the hub's reading of it.
                ("2020-01-01 00:00:00", FIRST, {HUB: "", "*": "20"}),
                ("2019-12-31 23:10:00", fourth, "10"),
                ("2019-12-31 23:20:00", fourth, {HUB: "215.0", "*": "30"}),
                ("2019-12-31 23:10:00", SECOND, "a turbine held unread"),
            ],
        ),
    )
    archive(
        root,
        2020,
        farm_month(
            2020,
            1,
            [
                # The instant that ends December's file starts January's; this one lacks the
                # gear oil's reading of it.
                ("2020-01-01 00:00:00", FIRST, {GEAR_OIL: "", "*": boundary}),
                ("2020-01-01 00:10:00", FIRST, {HUB: "215.0", "*": "40"}),
                ("2020-01-01 00:20:00", FIRST, "20"),
            ],
        ),
    )
    (root / "2023.zip").write_bytes(b"no archive: opening it fails")


def test_the_turbines_read_are_written_as_hourly_means_in_scores_fitted_before_2020(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pyarrow")
    root, out = tmp_path / "raw", tmp_path / "out"
    written_farm(root)

    hours(root, out, workers=1)

    stated = json.loads((out / "statistics.json").read_text())
    assert (stated["turbines"], stated["months_read"]) == (["T01", "T04"], 6)
    assert set(stated["channels"]) == set(SIEMENS.channels)
    # Six readings before 2020, the one both files hold counted once: 10, 20, 30, 20, 10, 30.
    # The reading of January 2020 is scored and not fitted on.
    wind_stated = stated["channels"]["wtc_AcWindSp_mean"]
    assert (wind_stated["count"], wind_stated["median"], wind_stated["mad"]) == (6, 20.0, 10.0)
    assert wind_stated["mean"] == pytest.approx(20.0)
    assert wind_stated["std"] == pytest.approx((400 / 6) ** 0.5)
    # The hub's 215 degrees of 2019 is removed before the fit, and its reading of the shared
    # instant comes from the file that holds it: 10, 20, 30, 20, 10.
    hub = stated["channels"][HUB]
    assert (hub["count"], hub["median"], hub["mad"]) == (5, 20.0, 10.0)
    # The gear oil's comes from the other file, which a later file's empty cell does not wipe.
    assert stated["channels"][GEAR_OIL]["count"] == 6
    assert (hub["mean"], hub["std"]) == (pytest.approx(18.0), pytest.approx(56**0.5))
    statistics = ChannelStatistics(
        6,
        20.0,
        (400 / 6) ** 0.5,
        Normalisation.ROBUST,
        median=20.0,
        mad=10.0,
        bound=100.0,
        floor=0.05,
    )
    assert sorted(p.name for p in out.glob("hourly-*.npz")) == ["hourly-T01.npz", "hourly-T04.npz"]
    first, _ = loaded(out, ["T01", "T04"])
    assert first.layout is SIEMENS
    evening, morning = hour_of(date(2019, 12, 31)) + 23, hour_of(date(2020, 1, 1))
    wind = SIEMENS.channels.index("wtc_AcWindSp_mean")
    hub_at = SIEMENS.channels.index(HUB)
    # The four readings of the year's last hour, scored, lie evenly about the median; the next
    # hour's two are 40 and the median itself, so their mean is half the score of 40.
    assert first.values[evening, wind] == pytest.approx(0.0, abs=1e-9)
    assert first.values[morning, wind] == pytest.approx(statistics.normalise(40.0) / 2, abs=1e-6)
    assert first.values[morning, hub_at] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(first.values[evening - 1]).all()
    with np.load(out / "hourly-T01.npz") as arrays:
        assert arrays["hours"].tolist() == [evening, morning]
        assert arrays["counts"][:, wind].tolist() == [4, 2]
        assert arrays["counts"][:, hub_at].tolist() == [4, 1]
    listed = (out / "values.csv").read_text().splitlines()
    header = listed[0].split(",")
    values = {
        row.split(",")[0]: dict(zip(header, row.split(","), strict=True)) for row in listed[1:]
    }
    hub_row, wind_row = values[HUB], values["wtc_AcWindSp_mean"]
    assert (hub_row["readings"], hub_row["removed_below"], hub_row["removed_above"]) == (
        "8",
        "0",
        "2",
    )
    assert (hub_row["lowest_kept"], hub_row["highest_kept"]) == ("10.0", "30.0")
    assert (wind_row["readings"], wind_row["removed_above"], wind_row["highest_kept"]) == (
        "8",
        "0",
        "40.0",
    )
    assert (wind_row["fitted_on"], wind_row["at_the_bound"]) == ("6", "0")
    assert float(wind_row["deviation"]) == pytest.approx(14.826)
    sidecar = json.loads((out / "hourly-T01.json").read_text())
    named, digest = sidecar["statistics"]
    assert named == "statistics.json"
    assert digest == f"sha256:{hashlib.sha256((out / named).read_bytes()).hexdigest()}"
    assert (sidecar["system"], sidecar["station"], sidecar["hours"]) == ("T01", FIRST, 2)


def digest_of(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def test_hours_scored_by_adopted_statistics_equal_the_reading_that_fitted_them(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pyarrow")
    root, out, again = tmp_path / "raw", tmp_path / "out", tmp_path / "again"
    written_farm(root)
    hours(root, out, workers=1)
    reach = Reach(read_reach().turbines, date(2020, 1, 1), READ_UNTIL)

    tally = adopted_hours(
        root, again, 1, reach, out / "statistics.json", digest_of(out / "statistics.json")
    )

    # Of the year read again only the first turbine holds an hour, the one the whole reading
    # gave it, to the bit; the file of statistics is the same file.
    assert sorted(p.name for p in again.glob("hourly-*.npz")) == ["hourly-T01.npz"]
    assert (again / "statistics.json").read_bytes() == (out / "statistics.json").read_bytes()
    with np.load(out / "hourly-T01.npz") as whole, np.load(again / "hourly-T01.npz") as part:
        later = whole["hours"] >= hour_of(date(2020, 1, 1))
        assert part["hours"].tolist() == whole["hours"][later].tolist()
        assert np.array_equal(part["means"], whole["means"][later], equal_nan=True)
        assert np.array_equal(part["counts"], whole["counts"][later])
    assert json.loads((again / "hourly-T01.json").read_text())["statistics"] == [
        "statistics.json",
        digest_of(out / "statistics.json"),
    ]
    assert tally.hours == 1
    # Of the values counts alone are written.
    assert (again / "values.csv").read_text().splitlines()[0] == (
        "channel,readings,removed_below,removed_above,at_the_bound"
    )


def test_statistics_are_adopted_only_from_the_file_the_digest_names(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    root, out = tmp_path / "raw", tmp_path / "out"
    written_farm(root)
    hours(root, out, workers=1)
    stated = out / "statistics.json"

    statistics, data = adopted(stated, digest_of(stated))

    wind = statistics[SIEMENS.channels.index("wtc_AcWindSp_mean")]
    assert (wind.count, wind.median, wind.mad, wind.bound, wind.floor) == (6, 20.0, 10.0, 100, 0.05)
    assert data == stated.read_bytes()
    with pytest.raises(ValueError, match="not the sha256:0 named"):
        adopted(stated, "sha256:0")
    lacking = json.loads(stated.read_text())
    del lacking["channels"][HUB]
    stated.write_text(json.dumps(lacking))
    with pytest.raises(ValueError, match=f"scores no \\['{HUB}'\\]"):
        adopted(stated, digest_of(stated))


def test_a_reach_takes_a_turbine_or_a_year_held_unread_behind_the_door_alone(
    tmp_path: Path,
) -> None:
    tree, declaration = declared(tmp_path)
    opening = opened(declaration, tree=tree, logged=False)

    with pytest.raises(HeldUnreadError, match=r"\['T02'\] .* behind the door alone"):
        Reach(("T01", "T02"))
    with pytest.raises(HeldUnreadError, match="days to 2025-01-01 are read behind the door"):
        Reach(("T01",), READ_UNTIL, HELD_UNTIL)
    with pytest.raises(HeldUnreadError, match=r"\['T02'\] are never read before 2023-01-01"):
        Reach(("T02",), date(2022, 12, 1), HELD_UNTIL, opening)
    with pytest.raises(HeldUnreadError, match="no day from 2025-01-01 on is read"):
        Reach(("T01",), READ_UNTIL, date(2025, 2, 1), opening)
    with pytest.raises(ValueError, match="runs from a day to a later one"):
        Reach(("T01",), READ_UNTIL, READ_UNTIL)
    held = Reach(("T02", "T03"), READ_UNTIL, HELD_UNTIL, opening)
    assert held.stations == {SECOND: "T02", THIRD: "T03"}
    assert member_of("tblSCTurTemp", 2024, 12, held) == ("2024.zip", "tblSCTurTemp_2024_12.csv")
    with pytest.raises(HeldUnreadError, match="2025-01 is held unread"):
        member_of("tblSCTurTemp", 2025, 1, held)


def held_farm(root: Path) -> Path:
    """A farm whose years held unread hold a turbine read and one held, and its statistics."""
    root.mkdir()
    before, fitted_at = root / "before", root / "fitted"
    written_farm(before)
    hours(before, fitted_at, workers=1)
    raw = root / "raw"
    raw.mkdir()
    (raw / "2022.zip").write_bytes(b"no archive: opening it fails")
    archive(
        raw,
        2023,
        farm_month(
            2023,
            1,
            [
                # The row that ends 2022 starts January's file: it is no hour of 2023.
                ("2023-01-01 00:00:00", SECOND, "a row of the year before"),
                ("2023-01-01 00:10:00", SECOND, "20"),
                ("2023-01-01 00:20:00", SECOND, "40"),
                ("2023-01-01 01:10:00", FIRST, "30"),
            ],
        ),
    )
    archive(raw, 2024, farm_month(2024, 12, [("2025-01-01 00:00:00", SECOND, "20")]))
    (raw / "2025.zip").write_bytes(b"no archive: opening it fails")
    return fitted_at / "statistics.json"


def test_the_years_held_unread_are_read_behind_their_door_in_adopted_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    tree, declaration = declared(tmp_path)
    monkeypatch.setattr(hill_of_towie_hours, "opened", lambda c: opened(c, tree=tree))
    monkeypatch.setattr(fleet_hours, "opening_of", lambda d: opening_of(d, tree=tree))
    statistics = held_farm(tmp_path / "farm")
    stated = (str(statistics), digest_of(statistics))
    raw, out = tmp_path / "farm" / "raw", tree / "data" / "hourly-held"

    held_hours(raw, out, 1, which="unread", opened_by=declaration, statistics=stated)
    held_hours(
        raw, out.with_name("known"), 1, which="read", opened_by=declaration, statistics=stated
    )

    first, last = hour_of(READ_UNTIL), hour_of(HELD_UNTIL) - 1
    assert sorted(p.name for p in out.glob("hourly-*.npz")) == ["hourly-T02.npz"]
    with np.load(out / "hourly-T02.npz") as arrays:
        assert arrays["hours"].tolist() == [first, last]
        wind = SIEMENS.channels.index("wtc_AcWindSp_mean")
        assert arrays["counts"][:, wind].tolist() == [2, 1]
    (turbine,) = loaded(out, ["T02"])
    assert turbine.values.shape[0] == hour_of(HELD_UNTIL)
    assert np.isfinite(turbine.values[first, wind])
    assert json.loads((out / SIDECAR).read_text())["declaration"] == declaration
    assert sorted(p.name for p in out.with_name("known").glob("hourly-*.npz")) == ["hourly-T01.npz"]
    rows = [json.loads(line) for line in (tree / LOG).read_text().splitlines()]
    assert [(r["purpose"], r.get("turbines"), r.get("hours")) for r in rows] == [
        ("opened", None, None),
        ("hours", 10, 2),
        ("hours", 11, 1),
    ]
    assert "lowest_kept" not in (out / "values.csv").read_text()


def test_the_years_held_unread_stay_closed_where_the_door_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pyarrow")
    tree, declaration = declared(tmp_path)
    monkeypatch.setattr(hill_of_towie_hours, "opened", lambda c: opened(c, tree=tree))
    statistics = held_farm(tmp_path / "farm")
    out = tree / "data" / "hourly-held"
    before = git(tree, "rev-parse", f"{declaration}^")

    with pytest.raises(HeldUnreadError, match="holds no"):
        held_hours(
            tmp_path / "farm" / "raw",
            out,
            1,
            which="unread",
            opened_by=before,
            statistics=(str(statistics), digest_of(statistics)),
        )
    assert not out.exists()
    with pytest.raises(SystemExit):
        main(["hours", "--root", str(tmp_path), "--out", str(out), "--held", "unread"])
    assert not out.exists()


def test_two_files_that_disagree_on_the_instant_they_share_are_refused(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    written_farm(tmp_path / "raw", boundary="21")

    with pytest.raises(ValueError, match="2020-01 disagrees with the file before"):
        hours(tmp_path / "raw", tmp_path / "out", workers=1)


def test_a_channel_is_scored_by_the_packages_rule_floored_bounded_or_in_standard_units() -> None:
    width = len(SIEMENS.channels)
    values = np.full((hour_of(READ_UNTIL) * 6, width), np.nan)
    rng = np.random.default_rng(2)
    spread, held, level = 0, 1, 2
    values[:1000, spread] = rng.normal(40.0, 5.0, size=1000)
    # Held within a hair of 30 but for a few readings far off: its robust deviation lies under
    # the floor. And one that never moved but twice: its robust deviation vanishes.
    near = 30.0 + rng.normal(0, 0.01, 1000)
    values[:1000, held] = np.where(np.arange(1000) % 100 == 0, 60.0, near)
    values[:1000, level] = np.where(np.arange(1000) < 2, 9.0, 5.0)
    values[:1000, 3:] = rng.normal(size=(1000, width - 3))
    values[-1, :3] = (1000.0, 31.0, 6.0)

    statistics = fitted({"T01": values})
    scores = scored(values, statistics)

    assert {(s.bound, s.floor, s.normalisation) for s in statistics} == {
        (100.0, 0.05, Normalisation.ROBUST)
    }
    assert statistics[held].count == 1000
    assert 1.4826 * (statistics[held].mad or 0.0) < 0.05 * statistics[held].std
    assert statistics[level].mad == 0.0
    for column in (spread, held, level):
        for row in (0, 1, 100, -1):
            expected = statistics[column].normalise(float(values[row, column]))
            assert scores[row, column] == pytest.approx(expected, abs=1e-9)
    # Far past its bound; a degree off under the floored deviation; a unit off in standard ones.
    assert scores[-1, spread] == 100.0
    assert scores[-1, held] == pytest.approx(1.0 / (0.05 * statistics[held].std), rel=1e-3)
    assert scores[-1, level] == pytest.approx(1.0 / statistics[level].std)
    with pytest.raises(ValueError, match="holds no reading before 2020-01-01"):
        fitted({"T01": np.full_like(values, np.nan)})


def test_a_reading_outside_its_units_range_is_removed_and_one_of_no_range_kept() -> None:
    values = np.zeros((4, len(SIEMENS.channels)))
    ranged = (HUB, "wtc_AcWindSp_mean", "wtc_MainSRpm_mean")
    hub, wind, shaft = (SIEMENS.channels.index(channel) for channel in ranged)
    power, pitch = SIEMENS.power, SIEMENS.channels.index("wtc_PitcPosA_mean")
    values[0, [hub, wind, shaft, power, pitch]] = (150.1, 60.5, 2500.5, 1e6, 400.0)
    values[1, [hub, wind, shaft, power, pitch]] = (-50.1, -0.1, -10.5, -1e6, -400.0)
    values[2, [hub, wind, shaft]] = (150.0, 60.0, 2500.0)

    out, below, above = cleaned(values)

    assert np.isnan(out[:2, [hub, wind, shaft]]).all()
    assert out[2, [hub, wind, shaft]].tolist() == [150.0, 60.0, 2500.0]
    assert out[:2, [power, pitch]].tolist() == [[1e6, 400.0], [-1e6, -400.0]]
    assert below[[hub, wind, shaft, power]].tolist() == [1, 1, 1, 0]
    assert above[[hub, wind, shaft, pitch]].tolist() == [1, 1, 1, 0]
    assert int(below.sum() + above.sum()) == 6
