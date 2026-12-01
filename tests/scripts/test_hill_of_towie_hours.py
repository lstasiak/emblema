"""A farm of another maker read from its archives: what they hold, and the turbines held unread."""

import zipfile
from pathlib import Path

import pytest

from scripts.hill_of_towie_hours import (
    DESCRIPTION,
    TURBINES,
    Member,
    column_rows,
    counted,
    held_unread,
    members_of,
    station_of,
    structure,
)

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
