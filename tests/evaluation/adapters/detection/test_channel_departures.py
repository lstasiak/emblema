import numpy as np
import pytest

from emblema.evaluation.adapters.detection.channel_departures import ChannelDepartures
from emblema.evaluation.domain.detection.channel_history import ChannelHistory
from emblema.evaluation.domain.detection.departure_cells import DepartureCells
from emblema.evaluation.domain.exceptions import OverlappingWindowsError
from emblema.shared.adapters.arrays.binned_tokens import BinnedTokens

F = BinnedTokens.N_FEATURES
PRESENCE, LOG_COUNT = BinnedTokens.PRESENCE, BinnedTokens.LOG_COUNT
MEAN_AT, MIN_AT, MAX_AT, LAST_AT = (
    BinnedTokens.FEATURE_NAMES.index(name) for name in ("mean", "minimum", "maximum", "last")
)
BINS = 6


def cell(bins: list[tuple[float, float, float, float, int] | None]) -> np.ndarray:
    """One channel's cells over the bins: (mean, min, max, last, readings) or an empty bin."""
    out = np.zeros((len(bins), F))
    for place, each in enumerate(bins):
        if each is None:
            continue
        mean, least, most, last, readings = each
        out[place, PRESENCE] = 1.0
        out[place, LOG_COUNT] = np.log1p(readings)
        out[place, MEAN_AT], out[place, MIN_AT], out[place, MAX_AT], out[place, LAST_AT] = (
            mean,
            least,
            most,
            last,
        )
    return out


def hourly_cells(values: list[float | None], readings: int = 2) -> np.ndarray:
    """One channel, one window per hour, every bin at the hour's value, or an empty hour."""
    out = np.zeros((len(values), 1, BINS, F))
    for hour, value in enumerate(values):
        if value is not None:
            out[hour, 0] = cell([(value, value - 0.5, value + 0.5, value, readings)] * BINS)
    return out


def test_a_window_is_summarised_over_its_present_spans_and_missing_where_none_is() -> None:
    cells = np.stack(
        [
            cell([(1.0, 0.0, 2.0, 1.5, 3), None, (3.0, 2.0, 4.0, 3.5, 1)]),
            cell([None, None, None]),
        ]
    )[None]

    summaries = ChannelDepartures.summaries_of(cells)

    assert summaries.shape == (1, 2, 5)
    np.testing.assert_allclose(summaries[0, 0], [2.0, 0.0, 4.0, 3.5, np.log1p(4.0)])
    assert np.isnan(summaries[0, 1]).all()


def test_the_spans_values_are_missing_where_the_span_holds_nothing() -> None:
    values = ChannelDepartures.bin_values_of(cell([(1.0, 0.0, 2.0, 1.5, 3), None])[None, None])

    assert values.shape == (1, 1, 2, 5)
    np.testing.assert_allclose(values[0, 0, 0], [1.0, 0.0, 2.0, 1.5, np.log1p(3.0)])
    assert np.isnan(values[0, 0, 1]).all()


def laid(summaries: np.ndarray) -> ChannelDepartures:
    return ChannelDepartures(
        history=ChannelHistory(),
        summaries=summaries,
        bins=None,
        before=np.full((len(summaries), 5), -1, dtype=np.int64),
    )


def test_a_value_is_floored_in_its_own_channels_unit_and_the_count_in_its_own() -> None:
    summaries = np.full((6, 5, 5), np.nan)
    # Channel 0's mean, held in five windows of six, its least and its largest value spread; its
    # last does not, and takes a tenth of the median of the channel's own three spreads, not of
    # every channel's.
    summaries[:5, 0, 0] = [1.0, 2.0, 3.0, 4.0, 5.0]
    summaries[:, 0, 1] = [0.0, 10.0, 20.0, 30.0, 40.0, 20.0]
    summaries[:, 0, 2] = [0.0, 100.0, 200.0, 300.0, 400.0, 200.0]
    summaries[:, 0, 3] = 50.0
    summaries[:, 4, :4] = [[0.0], [1e3], [2e3], [3e3], [4e3], [2e3]]
    # Channel 1, absent from the first window, rests at 7 in three of the five it holds, so no
    # value spreads: its readings step by a quarter at least, while its mean, which is no
    # reading, comes within a tenth of the rest.
    summaries[1:, 1, 1:4] = [[7.0], [7.0], [7.0], [7.25], [8.0]]
    summaries[1:, 1, 0] = [7.0, 7.0, 7.0, 7.1, 7.5]
    # Channel 2 took one reading throughout and channel 3 none: neither has a step.
    summaries[:, 2, :4] = 2.0
    # The count spreads widely on one channel and not on the others: either way it is floored
    # in its own unit.
    summaries[:, [0, 2, 4], 4] = np.log1p(40.0)
    summaries[1:, 1, 4] = np.log1p([40.0, 400.0, 4e3, 4e4, 4e5])

    floor = laid(summaries).floor_over(np.arange(6))

    mean, least, largest = 1.4826 * np.array([1.0, 10.0, 100.0])
    np.testing.assert_allclose(floor[0, :4], [0.1 * mean, 0.1 * least, 0.1 * largest, 0.1 * least])
    np.testing.assert_allclose(floor[4, :4], [0.1 * 1.4826e3] * 4)
    np.testing.assert_allclose(floor[1, :4], [0.25] * 4)
    assert np.isinf(floor[2:4, :4]).all()
    np.testing.assert_allclose(floor[:, 4], [np.log1p(0.1)] * 5)


def random_cells(
    rng: np.random.Generator, windows: int, channels: int, *, counts: bool
) -> np.ndarray:
    """Cells of several channels whose every value spreads and whose every span is held: forty
    readings a span throughout, or forty over the fitting windows and a varying count after,
    as regular sampling that later drops readings."""
    out = np.zeros((windows, channels, BINS, F))
    held = np.ones((windows, channels, BINS), dtype=bool)
    level = rng.normal(0.0, 1.0, (windows, channels, BINS))
    readings = np.full(held.shape, 40)
    if counts:
        readings[FITTING:] = rng.integers(10, 60, readings[FITTING:].shape)
    out[..., PRESENCE] = held
    out[..., LOG_COUNT] = np.where(held, np.log1p(readings), 0.0)
    out[..., MEAN_AT] = level
    out[..., MIN_AT] = level - rng.random(level.shape)
    out[..., MAX_AT] = level + rng.random(level.shape)
    out[..., LAST_AT] = level
    return np.where(held[..., None], out, 0.0)


def resting_cells(rng: np.random.Generator, windows: int, *, counts: bool) -> np.ndarray:
    """Three channels with values that do not spread over the fitting windows, held and counted
    as ``random_cells`` holds and counts its own: one rests at nought, one span of every third
    window a step of one or two above; one keeps one reading, and another after window 50; one
    spreads but for its largest value, held at a bound until window 50 and above it after."""
    values = np.zeros((windows, 3, BINS, 4))
    for window in range(0, windows, 3):
        values[window, 0, window % BINS] = 1.0 + window % 2
    values[:, 1] = np.where(np.arange(windows) < 50, 3.0, 5.0)[:, None, None]
    level = rng.normal(0.0, 1.0, (windows, BINS))
    values[:, 2] = level[..., None]
    values[:, 2, :, 1] = level - rng.random(level.shape)
    values[:, 2, :, 2] = np.where(
        np.arange(windows)[:, None] < 50, 3.0, 3.0 + rng.random(level.shape)
    )
    readings = np.full((windows, 3, BINS), 40)
    if counts:
        readings[FITTING:] = rng.integers(10, 60, readings[FITTING:].shape)
    out = np.zeros((windows, 3, BINS, F))
    out[..., PRESENCE] = 1.0
    out[..., LOG_COUNT] = np.log1p(readings)
    for at, value in enumerate((MEAN_AT, MIN_AT, MAX_AT, LAST_AT)):
        out[..., value] = values[..., at]
    return out


FITTING = 40


@pytest.mark.parametrize(
    "counts", [False, True], ids=["values-alone", "count-steady-then-dropping"]
)
@pytest.mark.parametrize("departure", list(DepartureCells))
def test_departures_do_not_depend_on_how_a_publication_scales_any_channel(
    departure: DepartureCells, counts: bool
) -> None:
    rng = np.random.default_rng(50)
    cells = np.concatenate(
        [random_cells(rng, 60, 4, counts=counts), resting_cells(rng, 60, counts=counts)], axis=1
    )
    a = np.array([0.05, 1.0, 37.0, 3.0, 250.0, 0.01, 4.0])
    b = np.array([-5.0, 0.0, 2.5, 100.0, -40.0, 7.0, -1.0])
    moved = cells.copy()
    for value in (MEAN_AT, MIN_AT, MAX_AT, LAST_AT):
        moved[..., value] = np.where(
            cells[..., PRESENCE] > 0, cells[..., value] * a[:, None] + b[:, None], 0.0
        )

    def scored(laid_cells: np.ndarray) -> np.ndarray:
        departures = ChannelDepartures.laid(
            ChannelHistory(span=6, departure=departure),
            [laid_cells],
            ends_at=[float(h) for h in range(60)],
            units=["m"] * 60,
            window_length=1.0,
        )
        return departures.of(np.arange(60), departures.floor_over(np.arange(FITTING)))

    plain = scored(cells)
    # With the readings held at forty the values alone depart, so the map is put to them: the
    # spreading channels' in most windows, the resting channel's over its own step in some; with
    # the count steady over the fitting windows, its floor is its own and not the values'.
    assert (plain[:, :4] > 0.0).mean() > 0.5
    assert (plain[:, 4] > 0.0).any()
    np.testing.assert_allclose(scored(moved), plain, rtol=1e-9, atol=1e-12)


def test_a_channel_of_one_reading_on_the_fitting_side_departs_in_its_count_alone() -> None:
    # A channel without a step on the fitting side has no unit its values could depart in: a
    # move to another reading departs nought, half its readings lost departs as any count does.
    cells = np.zeros((10, 1, BINS, F))
    for hour, (value, readings) in enumerate([(2.0, 4)] * 8 + [(9.0, 4), (9.0, 2)]):
        cells[hour, 0] = cell([(value, value, value, value, readings)] * BINS)
    departures = ChannelDepartures.laid(
        ChannelHistory(span=4),
        [cells],
        ends_at=[float(h) for h in range(10)],
        units=["m"] * 10,
        window_length=1.0,
    )

    found = departures.of(np.arange(10), departures.floor_over(np.arange(8)))

    assert found[:9, 0].tolist() == [0.0] * 9
    assert found[9, 0] == pytest.approx(np.log(25.0 / 13.0) / np.log(1.1))


def test_half_the_readings_lost_departs_by_log_two_over_log_one_point_one_at_any_density() -> None:
    def lost_half(readings: int) -> float:
        cells = hourly_cells([1.0] * 8, readings=readings)
        cells[7, 0, :, LOG_COUNT] = np.log1p(readings // 2)
        departures = ChannelDepartures.laid(
            ChannelHistory(span=4),
            [cells],
            ends_at=[float(h) for h in range(8)],
            units=["m"] * 8,
            window_length=1.0,
        )
        return float(departures.of(np.array([7]), departures.floor_over(np.arange(7)))[0, 0])

    sparse, dense = lost_half(40), lost_half(176)
    # Half the readings is about log 2 below the history, over a floor of log 1.1: about 7.
    assert sparse == pytest.approx(dense, rel=0.02)
    assert sparse == pytest.approx(np.log(2.0) / np.log1p(0.1), rel=0.03)


def test_a_departure_is_the_distance_from_the_recent_median_over_the_floored_spread() -> None:
    # Window 4 reads windows 0-3: channel 0 at 9, 10, 11, 10 then 13; channel 1 constant at 5,
    # then one above, read over the floor; channel 2 absent from the window; channel 3 held in
    # one earlier window of four, fewer than the half it needs.
    summaries = np.full((5, 4, 5), np.nan)
    summaries[:4, 0, 0] = [9.0, 10.0, 11.0, 10.0]
    summaries[4, 0, 0] = 13.0
    summaries[:4, 1, 0] = 5.0
    summaries[4, 1, 0] = 6.0
    summaries[:4, 2, 0] = 1.0
    summaries[0, 3, 0] = 1.0
    summaries[4, 3, 0] = 100.0
    departures = ChannelDepartures(
        history=ChannelHistory(span=5),
        summaries=summaries,
        bins=None,
        before=np.array([[-1] * 4] * 4 + [[3, 2, 1, 0]], dtype=np.int64),
    )

    found = departures.of(np.array([4]), np.full((4, 5), 0.5))

    assert found.shape == (1, 4)
    assert found[0, 0] == pytest.approx(3.0 / max(1.4826 * 0.5, 0.5))
    assert found[0, 1] == pytest.approx(1.0 / 0.5)
    assert found[0, 2] == 0.0
    assert found[0, 3] == 0.0
    assert departures.present(np.array([4])).tolist() == [[True, True, False, True]]


@pytest.mark.parametrize("departure", list(DepartureCells))
def test_every_window_departs_from_the_windows_before_it_over_the_fitting_floor(
    departure: DepartureCells,
) -> None:
    values: list[float | None] = [1.0, 1.0, 1.0, 1.0, 1.0, None, 1.0, 4.0]
    cells = hourly_cells(values)
    history = ChannelHistory(span=4, departure=departure)

    departures = ChannelDepartures.laid(
        history,
        [cells[:3], cells[3:6], cells[6:]],
        ends_at=[float(h) for h in range(8)],
        units=["m1"] * 5 + ["m2"] * 3,
        window_length=1.0,
    )
    floor = departures.floor_over(np.arange(5))
    found = departures.of(np.arange(8), floor)

    # No value varies over the fitting windows, so each is floored at the step the channel's
    # readings take, a half, and the count in its own unit; the last window reads windows 4 and 6,
    # window 5 being empty, and every value of it lies three above theirs, six steps. Window 1
    # has one earlier window of the two it needs; window 5 is empty.
    np.testing.assert_allclose(floor, [[0.5] * 4 + [np.log1p(0.1)]])
    assert departures.before[7].tolist() == [6, 5, 4]
    assert departures.before[1].tolist() == [0, -1, -1]
    assert found[:, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0]
    assert departures.present(np.arange(8))[:, 0].tolist() == [v is not None for v in values]


def test_the_history_counts_earlier_windows_held_not_their_spans() -> None:
    # Two of three earlier windows hold a reading, in one span each: enough under the bins.
    cells = np.zeros((4, 1, BINS, F))
    cells[0, 0, 0] = cell([(1.0, 1.0, 1.0, 1.0, 1)])[0]
    cells[1, 0, 2] = cell([(1.0, 1.0, 1.0, 1.0, 1)])[0]
    cells[3, 0] = cell([(5.0, 5.0, 5.0, 5.0, 1)] * BINS)
    history = ChannelHistory(span=4, departure=DepartureCells.BINS)

    departures = ChannelDepartures.laid(
        history, [cells], ends_at=[0.0, 1.0, 2.0, 3.0], units=["m"] * 4, window_length=1.0
    )

    assert departures.of(np.array([3]), np.full((1, 5), 1.0))[0, 0] == pytest.approx(4.0)


def test_a_window_off_the_others_by_seconds_takes_its_place_in_their_history() -> None:
    # A month published 16 seconds off the hour, then one on it, on one axis.
    off = 16.0 / 3600.0
    ends = np.array([0.0 + off, 1.0 + off, 2.0 + off, 3.0, 4.0])

    before = ChannelDepartures.windows_before(ends, length=1.0, count=3)

    assert before[3].tolist() == [2, 1, 0]
    assert before[4].tolist() == [3, 2, 1]
    assert before[0].tolist() == [-1, -1, -1]


def test_a_missing_window_leaves_its_place_in_the_history_empty_in_any_order() -> None:
    ends = np.array([5.0, 0.0, 1.0, 3.0])

    before = ChannelDepartures.windows_before(ends, length=1.0, count=4)

    assert before[0].tolist() == [-1, 3, -1, 2]


def test_a_window_nearest_each_earlier_length_is_taken_where_windows_overlap() -> None:
    # Windows of ten every five: the history steps a whole length back each time.
    ends = np.array([10.0, 15.0, 20.0, 25.0, 30.0])

    assert ChannelDepartures.windows_before(ends, length=10.0, count=2)[4].tolist() == [2, 0]


@pytest.mark.parametrize(
    ("ends", "units"),
    [
        ([0.0, 1.0, 0.5, 2.0], ["a", "a", "b", "b"]),
        ([3.0, 3.0], ["a", "b"]),
        ([0.0, 5.0, 2.0], ["a", "a", "b"]),
        ([0.0, 10.0, 1.0, 2.0, 3.0], ["a", "a", "b", "b", "c"]),
    ],
)
def test_units_whose_windows_interleave_in_time_are_refused(
    ends: list[float], units: list[str]
) -> None:
    with pytest.raises(OverlappingWindowsError, match="interleave in time"):
        ChannelDepartures.refuse_interleaved(np.array(ends), units)


def test_units_one_after_another_on_one_axis_are_read_as_one_history() -> None:
    ChannelDepartures.refuse_interleaved(np.array([0.0, 1.0, 2.0, 3.0]), ["a", "a", "b", "b"])


def test_cells_and_ends_naming_different_windows_are_refused() -> None:
    with pytest.raises(ValueError, match="2 windows were laid for 3 ends"):
        ChannelDepartures.laid(
            ChannelHistory(),
            [hourly_cells([1.0, 1.0])],
            ends_at=[0.0, 1.0, 2.0],
            units=["m"] * 3,
            window_length=1.0,
        )


def test_no_window_has_no_history_and_no_departure() -> None:
    assert ChannelDepartures.windows_before(np.array([]), length=1.0, count=3).shape == (0, 3)
    departures = laid(np.full((2, 3, 5), 1.0))
    assert departures.of(np.array([], dtype=np.int64), np.ones((3, 5))).shape == (0, 3)


def test_interleaved_units_are_refused_before_a_cell_is_laid() -> None:
    cells = iter([hourly_cells([1.0, 1.0])])

    with pytest.raises(OverlappingWindowsError, match="interleave in time"):
        ChannelDepartures.laid(
            ChannelHistory(), cells, ends_at=[0.0, 0.0], units=["a", "b"], window_length=1.0
        )
    with pytest.raises(ValueError, match="2 ends were given for 1 units"):
        ChannelDepartures.laid(
            ChannelHistory(), cells, ends_at=[0.0, 1.0], units=["a"], window_length=1.0
        )
    # Neither refusal laid the cells it was handed.
    assert next(cells).shape == (2, 1, BINS, F)
