"""The audit of the fault benchmark's readings a failed sensor wrote."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from scripts.care_excerpts import SPAN_MARGIN, Event, Filed
from scripts.care_value_audit import (
    BANDS,
    RULES,
    Read,
    Span,
    band_names,
    banded,
    commonest,
    distinct,
    hourly_means,
    input_rows,
    sensor_rows,
)
from tests.scripts.test_care_excerpts import START, excerpt

ROWS = 6 * 48
FITTED = 6 * 36
EVENT = (FITTED + 6, ROWS - 1)
WIDEST = f"typical+{SPAN_MARGIN:g}"


def steady(rows: int = ROWS) -> np.ndarray:
    """Two sensors: the first's hours step through 20 to 40 degrees, the second stands at 5."""
    hour = np.arange(rows) // 6
    return np.column_stack([20.0 + 5.0 * (hour % 5), np.full(rows, 5.0)])


def read_of(
    values: np.ndarray, turbine: int, number: int | None = None, largest: np.ndarray | None = None
) -> Read:
    """An excerpt of a turbine whose first sensor is in degrees, as the audit reads it."""
    raw = excerpt(values, fitted_rows=FITTED, event_rows=EVENT)
    event = replace(raw.event, turbine=turbine, event=turbine if number is None else number)
    missing = np.full(values.shape, np.nan)
    return Read.of(
        replace(raw, event=event), [True, False], missing, missing if largest is None else largest
    )


def test_the_commonest_value_is_told_to_a_tenth() -> None:
    assert commonest(np.array([850.0, 850.04, 849.96, 2088.7, np.nan])) == (850.0, 3)
    assert commonest(np.array([np.nan])) == ("", 0)


def test_every_reading_falls_in_one_band_and_the_bands_are_named_in_order() -> None:
    values = np.array(
        [
            -3276.7,
            -125.0,
            -1.0,
            20.0,
            120.0,
            160.0,
            190.0,
            205.0,
            220.0,
            300.0,
            500.0,
            850.0,
            2088.0,
        ]
    )

    counts = banded(np.append(values, np.nan))

    assert counts == [1] * (len(BANDS) + 1)
    assert len(band_names()) == len(counts)
    assert band_names()[0] == "below -273.15"
    assert band_names()[6:8] == ["180 to 200", "200 to 210"]
    assert band_names()[-2:] == ["849.5 to 850.5", "from 850.5"]


def test_a_row_two_excerpts_hold_is_counted_where_it_first_stands() -> None:
    rows = np.array([[1.0, 2.0], [np.nan, 2.0], [1.0, 2.0], [3.0, 4.0], [np.nan, 2.0]])

    assert distinct(rows).tolist() == [0, 1, 3]


def test_a_file_s_wanted_averages_are_read_in_its_order_with_their_own_extremes() -> None:
    values = np.column_stack([np.full(ROWS, 7.0), steady(), np.full(ROWS, 9.0)])
    # A row dropped by the averages the audit does not want, a code, and an extreme over a code.
    values[4] = [0.0, values[4, 1], 0.0, 0.0]
    values[5, 1] = 850.0
    values[6, 3] = 850.0
    largest = np.full(values.shape, np.nan)
    largest[7, 1] = 850.0
    largest[8, 0] = 850.0
    held = Filed(
        event=Event("C", 1, 3, True, *EVENT),
        averages=tuple(f"sensor_{column}_avg" for column in range(4)),
        degrees=(True, True, False, False),
        stamps=(START + np.arange(ROWS) * np.timedelta64(600, "s")).astype("datetime64[s]"),
        ids=np.arange(ROWS, dtype=np.int64),
        training=("train",) * FITTED + ("prediction",) * (ROWS - FITTED),
        status=np.zeros(ROWS, dtype=np.int64),
        values=values,
        least=np.full(values.shape, np.nan),
        largest=largest,
    )

    read = Read.of_file(held, ["sensor_3_avg", "sensor_1_avg", "sensor_9_avg"])

    assert read.excerpt.columns == ("sensor_1_avg", "sensor_3_avg")
    assert np.isnan(read.excerpt.values[4]).all()
    # The last sensor is not in degrees, and the first sensor's extreme is not the second's.
    assert np.argwhere(read.failed).tolist() == [[5, 0], [7, 0]]
    assert np.argwhere(read.by_extreme).tolist() == [[7, 0]]
    assert read.excerpt.values[6, 1] == 850.0


def test_what_the_reader_takes_is_told_apart_by_the_range_and_by_an_extreme_alone() -> None:
    values = steady()
    values[0, 0] = 850.0
    values[1, 1] = 850.0
    largest = np.full(values.shape, np.nan)
    largest[2, 0] = 850.0

    read = read_of(values, 1, largest=largest)

    # The second sensor is in no degrees; the third row's average is inside the range.
    assert np.argwhere(read.failed).tolist() == [[0, 0], [2, 0]]
    assert np.argwhere(read.by_extreme).tolist() == [[2, 0]]
    assert np.isnan(read.cleaned[[0, 2], 0]).all()
    assert read.cleaned[1, 1] == 850.0
    assert read.excerpt.in_event.sum() == ROWS - EVENT[0]


def test_one_turbine_with_a_failed_sensor_widens_every_span_but_not_the_typical_one() -> None:
    healthy = [np.array([0.0, 30.0 + turbine]) for turbine in (1, 2, 3)]
    span = Span.of([*healthy, np.array([60.0, 150.0])])

    assert span.every == (0.0, 150.0)
    assert span.typical == (0.0, 32.5)
    # Ninety degrees lies inside what every other turbine read, the failed one among them.
    assert not span.outside(np.array([90.0]), "every")[0]
    assert span.outside(np.array([90.0]), WIDEST)[0]
    # A quarter of the typical span's width past its end is about forty-one.
    assert span.outside(np.array([40.0, 42.0]), "typical+0.25").tolist() == [False, True]
    assert span.outside(np.array([33.0]), "typical+0").tolist() == [True]


def test_the_reader_s_margin_is_among_the_rules_tried() -> None:
    assert list(RULES) == ["every", "typical+0", "typical+0.25", WIDEST]


def test_a_farm_s_count_takes_a_turbine_s_rows_once_and_an_excerpt_s_count_its_file() -> None:
    failed = steady()
    failed[:12, 0] = 850.0
    failed[EVENT[0] : EVENT[0] + 3, 0] = -3276.7
    # Two excerpts of one turbine hold the same rows; a second turbine's sensor works.
    reads = [read_of(failed, 1, 11), read_of(failed, 1, 12), read_of(steady(), 2)]
    described = {"sensor_0_avg": "degrees"}

    sensors, outside, bins = sensor_rows("C", described, reads)

    assert [row["sensor"] for row in sensors] == ["sensor_0_avg"]  # the second is not shown
    row = sensors[0]
    # The steady rows repeat, so few are distinct; the failed ones are counted once.
    assert (row["turbines"], row["failed"], row["above_range"], row["below_range"]) == (2, 2, 1, 1)
    assert [
        (shown["excerpt"], shown["failed_fitted"], shown["failed_scored"], shown["failed_in_event"])
        for shown in outside
    ] == [("C-11", 12, 3, 3), ("C-12", 12, 3, 3)]
    assert (outside[0]["commonest_failed"], outside[0]["readings_at_it"]) == (850.0, 12)
    at_code = next(shown for shown in bins if shown["band"] == "849.5 to 850.5")
    assert at_code["readings"] == 1


def test_a_sensor_failed_through_most_of_its_fitted_year_is_named() -> None:
    mostly = steady()
    mostly[: FITTED // 2 + 6, 0] = 850.0
    half = steady()
    half[: FITTED // 2, 0] = 850.0
    reads = [read_of(mostly, 1), read_of(half, 2), read_of(steady(), 3)]

    _, outside, _ = sensor_rows("C", {"sensor_0_avg": "degrees"}, reads)

    kept = ("excerpt", "readings_fitted", "failed_fitted", "failed_for_good")
    assert [tuple(shown[name] for name in kept) for shown in outside] == [
        ("C-1", FITTED, FITTED // 2 + 6, True),
        ("C-2", FITTED, FITTED // 2, False),
    ]


def test_the_audit_keeps_what_the_reader_keeps() -> None:
    values = np.column_stack([steady(), np.full(ROWS, 7.0), np.full(ROWS, 9.0)])
    # A dropped row, readings the file does not hold, codes, and extremes over a code. The first
    # sensor holds 156 fitted readings and 88 of them failed, 18 by their largest alone: more
    # than half only of what it holds and only with those. The third fails in fewer.
    values[0] = 0.0
    values[1:60, 0] = np.nan
    values[60:130, 0] = 850.0
    values[:40, 2] = 850.0
    largest = np.full(values.shape, np.nan)
    largest[130:148, 0] = 850.0
    least = np.full(values.shape, np.nan)
    degrees = [True, False, True, False]

    read_by = excerpt(
        values, fitted_rows=FITTED, event_rows=EVENT, degrees=degrees, least=least, largest=largest
    )
    audited = Read.of(
        excerpt(values, fitted_rows=FITTED, event_rows=EVENT), degrees, least, largest
    )

    assert audited.for_good.tolist() == [True, False, False, False]
    assert np.array_equal(np.isnan(audited.cleaned), np.isnan(read_by.values))
    held = ~np.isnan(audited.excerpt.values)
    assert np.array_equal(audited.failed | (audited.for_good & held), read_by.failed)


def test_a_reading_failed_by_its_extreme_alone_is_counted_apart() -> None:
    values = steady()
    largest = np.full(values.shape, np.nan)
    largest[3, 0] = 850.0

    _, outside, _ = sensor_rows(
        "C",
        {"sensor_0_avg": "degrees"},
        [read_of(values, 1, largest=largest), read_of(steady(), 2)],
    )

    (shown,) = outside
    assert (shown["failed_fitted"], shown["by_extreme_alone_fitted"]) == (1, 1)
    assert shown["commonest_failed"] == ""


def test_only_the_excerpt_with_a_dead_input_loses_hours_under_the_reader_s_rule() -> None:
    dead = steady()
    dead[:, 0] = 110.0
    low = steady()
    low[:6, 0] = 19.0
    reads = [read_of(steady(), 1), read_of(steady(), 2), read_of(low, 3), read_of(dead, 4)]
    names = list(reads[0].excerpt.columns)

    inputs, losses = input_rows("C", hourly_means(reads, names), names)

    widest = {row["excerpt"]: row for row in losses if row["rule"] == WIDEST}
    assert [(label, row["lost_fitted"], row["lost_scored"]) for label, row in widest.items()] == [
        ("C-1", 0, 0),
        ("C-2", 0, 0),
        ("C-3", 0, 0),
        ("C-4", FITTED // 6, (ROWS - FITTED) // 6),
    ]
    assert [row["dead_inputs"] for row in widest.values()] == ["", "", "", "sensor_0_avg"]
    # The strict rule takes the hour a healthy turbine read a degree below the others' least.
    strict = {row["excerpt"]: row for row in losses if row["rule"] == "every"}
    assert [strict[label]["lost_fitted"] for label in ("C-1", "C-2", "C-3")] == [0, 0, 1]
    own = next(
        row for row in inputs if row["excerpt"] == "C-4" and row["condition"] == "sensor_0_avg"
    )
    assert own["own_median"] == 110.0


def test_an_input_most_of_whose_year_a_failed_sensor_wrote_is_dead_too() -> None:
    failed = steady()
    failed[: FITTED - 12, 0] = 850.0
    failed[FITTED - 12 :, 0] = 110.0
    reads = [read_of(steady(), 1), read_of(steady(), 2), read_of(failed, 3)]
    names = list(reads[0].excerpt.columns)

    _, losses = input_rows("C", hourly_means(reads, names), names)

    row = next(row for row in losses if row["excerpt"] == "C-3" and row["rule"] == "every")
    assert row["dead_inputs"] == "sensor_0_avg"
    # The reader keeps no reading of such a sensor, the two hours inside the range included.
    assert (row["failed_fitted"], row["failed_scored"]) == (FITTED // 6, (ROWS - FITTED) // 6)
