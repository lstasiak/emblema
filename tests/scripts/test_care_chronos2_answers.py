"""The forecaster as a model of normal behaviour on the fault benchmark: what an hour is handed."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import (
    GAP,
    LEAST_KNOWN,
    RECENT,
    VARIANTS,
    Frame,
    HourlyInputs,
    Input,
    Provenance,
    Ramp,
    Reference,
    answered_from,
    answers_name,
    answers_of,
    chunk_holding,
    chunks_of,
    clean_name,
    early_name,
    early_rise,
    early_rows,
    file_digest,
    holds_stop,
    hours_to_answer,
    input_digest,
    kept,
    least_known,
    reach_of,
    reference_answers,
    reference_hours,
    reference_input,
    saved,
    stops_of,
    stretch_end,
    strict_input,
    write_answers,
    write_rises,
)
from scripts.chronos2_ladder import CONTEXT
from scripts.fleet_chronos2_answers import NBM, nbm_input
from scripts.fleet_hours import Layout
from tests.support.pinned import digest_of, patterned

TEMPERATURES, CONDITIONS = 4, 3
HOURS, FITTED = 600, 400
QUANTILES = (0.1, 0.5, 0.9)
CARE = Layout(
    maker="care",
    targets=tuple(f"t{i}" for i in range(TEMPERATURES)),
    context=tuple(f"c{i}" for i in range(CONDITIONS)),
    operating_point=(),
    currents=(),
    known=tuple(f"c{i}" for i in range(CONDITIONS)),
    load="c1",
)


def context(hours: int = HOURS) -> NDArray[np.float64]:
    values = patterned(hours, TEMPERATURES + CONDITIONS)
    return np.where(np.isnan(values), 1.0, values)


def hourly(values: NDArray[np.float64] | None = None) -> HourlyInputs:
    laid = context() if values is None else values
    return HourlyInputs(
        context=laid,
        targets=laid[:, :TEMPERATURES].copy(),
        whole=np.ones(len(laid), dtype=np.bool_),
    )


class Echo:
    """A model standing in that answers from all it is handed, so any value moved shows."""

    def __init__(self) -> None:
        self.horizons: list[int] = []
        self.batches: list[int] = []

    def __call__(self, batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        self.horizons.append(horizon)
        self.batches.append(len(batch))
        out = []
        for handed in batch:
            target = handed["target"]
            covariates = sum(
                float(np.nansum(series))
                for kind in ("past_covariates", "future_covariates")
                for series in handed[kind].values()
            )
            # A temperature handed no known hour is answered missing, as nothing says its level.
            held = np.isfinite(target).any(axis=1)
            level = np.full(len(target), np.nan)
            level[held] = np.nanmean(target[held], axis=1) + covariates / 1000.0
            steps = np.repeat(level[:, None], horizon, axis=1)
            out.append(np.stack([steps - 1.0, steps, steps + 1.0], axis=1).astype(np.float32))
        return out


def handed_digest(values: NDArray[np.float64], hour: int, variant: str, chunk: list[int]) -> str:
    handed, _ = strict_input(values, TEMPERATURES, hour, VARIANTS[variant], np.asarray(chunk))
    return input_digest(handed)


def test_a_farms_temperatures_are_chunked_with_every_condition_within_32_variates() -> None:
    assert [len(chunk) for chunk in chunks_of(74, 7)] == [25, 25, 24]
    assert [len(chunk) for chunk in chunks_of(24, 5)] == [24]
    assert np.concatenate(chunks_of(74, 7)).tolist() == list(range(74))
    with pytest.raises(ValueError, match="no room"):
        chunks_of(3, 32)


def test_the_hour_variant_is_the_fleets_form_of_normal_behaviour() -> None:
    values = context()
    every = np.arange(TEMPERATURES)

    for hour in (CONTEXT, 100, HOURS - 1):
        handed, _ = strict_input(values, TEMPERATURES, hour, 0, every)
        fleet = nbm_input(NBM, hour, 0, values, cap=8192, layout=CARE)
        assert fleet is not None
        assert np.array_equal(handed["target"], fleet["target"], equal_nan=True)
        for kind in ("past_covariates", "future_covariates"):
            assert list(handed[kind]) == list(fleet[kind])
            for name, series in handed[kind].items():
                assert np.array_equal(series, fleet[kind][name], equal_nan=True)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_nothing_from_the_hour_on_or_inside_the_delay_is_handed(variant: str) -> None:
    delay, hour, chunk = VARIANTS[variant], 450, [0, 1, 2, 3]
    plain = handed_digest(context(), hour, variant, chunk)
    moved_inputs = [
        (slice(hour, hour + 1), slice(0, TEMPERATURES)),
        (slice(hour + 1, hour + 2), slice(None)),
        (slice(hour - delay, hour), slice(0, TEMPERATURES)),
    ]
    for rows, columns in moved_inputs:
        values = context()
        values[rows, columns] += 100.0
        assert handed_digest(values, hour, variant, chunk) == plain, (variant, rows)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_last_temperature_hour_read_and_the_conditions_through_the_hour_are_handed(
    variant: str,
) -> None:
    delay, hour = VARIANTS[variant], 450
    end = hour - delay
    values = context()
    plain, _ = strict_input(values, TEMPERATURES, hour, delay, np.arange(TEMPERATURES))

    temperature = context()
    temperature[end - 1, 0] += 100.0
    later, _ = strict_input(temperature, TEMPERATURES, hour, delay, np.arange(TEMPERATURES))
    assert not np.array_equal(later["target"], plain["target"])

    condition = context()
    condition[hour, TEMPERATURES] += 100.0
    known, _ = strict_input(condition, TEMPERATURES, hour, delay, np.arange(TEMPERATURES))
    assert np.array_equal(known["target"], plain["target"])
    assert input_digest(known) != input_digest(plain)
    name = f"s{TEMPERATURES}"
    assert np.array_equal(known["past_covariates"][name], plain["past_covariates"][name])
    assert len(known["future_covariates"][name]) == delay + 1


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_the_past_conditions_reach_back_the_contexts_47_hours_and_no_further(variant: str) -> None:
    delay, hour, chunk = VARIANTS[variant], 450, [0, 1]
    end = hour - delay
    plain = handed_digest(context(), hour, variant, chunk)

    edge, beyond = context(), context()
    edge[end - CONTEXT, TEMPERATURES + 1] += 100.0
    beyond[end - CONTEXT - 1, :] += 100.0

    assert handed_digest(edge, hour, variant, chunk) != plain
    assert handed_digest(beyond, hour, variant, chunk) == plain


def test_a_chunk_is_handed_none_of_another_chunks_temperatures() -> None:
    values = context()
    plain = handed_digest(values, 300, "hour", [0, 1])
    values[:, 2:TEMPERATURES] += 100.0

    assert handed_digest(values, 300, "hour", [0, 1]) == plain


def test_a_temperature_with_fewer_than_24_of_its_47_hours_known_is_not_answered() -> None:
    values = context()
    hour = 300
    values[hour - CONTEXT : hour - LEAST_KNOWN + 1, 1] = np.nan
    values[hour - CONTEXT : hour - LEAST_KNOWN, 2] = np.nan

    _, known = strict_input(values, TEMPERATURES, hour, 0, np.arange(TEMPERATURES))

    assert known.tolist() == [True, False, True, True]


def test_an_hour_held_back_before_the_excerpts_first_hour_is_refused() -> None:
    with pytest.raises(ValueError, match="before the first hour"):
        strict_input(context(), TEMPERATURES, 100, VARIANTS["week"], np.arange(TEMPERATURES))


def test_an_hour_is_answered_with_its_conditions_whole_a_temperature_scored_and_hours_known() -> (
    None
):
    read = hourly()
    read.whole[300] = False
    read.targets[301] = np.nan

    hours = hours_to_answer(read, VARIANTS["day"], np.arange(TEMPERATURES), span=(0, 320))

    assert hours[0] == VARIANTS["day"] + LEAST_KNOWN
    assert 300 not in hours
    assert 301 not in hours
    assert hours[-1] == 320


def test_the_fitted_hours_answers_hold_to_the_bit_when_the_scored_window_moves() -> None:
    plain, moved = context(), context()
    moved[FITTED:] += 25.0

    for delay in VARIANTS.values():
        first = answers_of(hourly(plain), delay, Echo(), 1)
        later = answers_of(hourly(moved), delay, Echo(), 1)
        assert np.array_equal(first[:FITTED], later[:FITTED], equal_nan=True)
        assert not np.array_equal(first[FITTED + delay + 1 :], later[FITTED + delay + 1 :])


def test_a_variants_calls_reach_through_the_hour_and_answer_each_temperature_once() -> None:
    model = Echo()
    read = hourly()

    answers = answers_of(read, VARIANTS["week"], model, 1, batch=50)

    assert set(model.horizons) == {VARIANTS["week"] + 1}
    assert max(model.batches) == 50
    answered = hours_to_answer(read, VARIANTS["week"], np.arange(TEMPERATURES))
    assert np.isfinite(answers[answered]).all()
    assert np.isnan(np.delete(answers, answered, axis=0)).all()


def test_an_answer_of_the_wrong_width_or_not_finite_is_refused() -> None:
    def narrow(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        return [np.zeros((1, 3, horizon), dtype=np.float32) for _ in batch]

    def missing(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        return [np.full((TEMPERATURES, 3, horizon), np.nan, dtype=np.float32) for _ in batch]

    with pytest.raises(ValueError, match="variates answered"):
        answers_of(hourly(), 0, narrow, 1)
    with pytest.raises(ValueError, match="not finite"):
        answers_of(hourly(), 0, missing, 1)


def test_what_each_variant_hands_holds_to_the_bit() -> None:
    values = patterned(HOURS, TEMPERATURES + CONDITIONS)
    parts: list[NDArray[np.float64] | str] = []
    for variant, delay in VARIANTS.items():
        handed, known = strict_input(values, TEMPERATURES, 450, delay, np.arange(TEMPERATURES))
        parts += [variant, handed["target"], known.astype(np.float64)]
        for kind in ("past_covariates", "future_covariates"):
            parts += [part for name, series in handed[kind].items() for part in (name, series)]

    assert digest_of(*parts) == "7dbbe90aebd3c30da7468b56b4684e386ece5dbbec07cbade76b065a5bf0ec22"


def test_a_rise_is_laid_into_the_hours_read_and_scored_from_its_first_hour() -> None:
    read = hourly()
    rise = Ramp(temperature=2, first=300, last=309, amplitude=5.0)

    risen = rise.laid_into(read)

    assert np.array_equal(risen.context[:300], read.context[:300])
    assert risen.context[300, 2] - read.context[300, 2] == pytest.approx(0.5)
    assert risen.targets[309, 2] - read.targets[309, 2] == pytest.approx(5.0)
    assert np.array_equal(np.delete(risen.context, 2, axis=1), np.delete(read.context, 2, axis=1))


FORM = Reference(48)
# The year ends at hour 500 and is cut back into segments of 96 hours.
FRAME = Frame(anchor=500, segment=96)


def reference_digest(read: HourlyInputs, hour: int, form: Reference = FORM) -> str:
    handed, _ = reference_input(read, form, FRAME, hour, np.arange(TEMPERATURES))
    return input_digest(handed)


def test_a_reference_forms_name_stands_for_it() -> None:
    assert Reference.named("reference-720") == Reference(720)
    assert Reference.named(Reference(168, aligned=False).name) == Reference(168, aligned=False)
    assert Reference(720).tokens == 49
    for name in ("hour", "reference-", "reference-0", "reference-48-early"):
        with pytest.raises(ValueError, match="names no reference form"):
            Reference.named(name)


def test_the_year_is_cut_back_from_its_end_and_the_hours_after_it_are_one_segment() -> None:
    assert [FRAME.start_of(hour) for hour in (500, 501, 5000)] == [500, 500, 500]
    assert [FRAME.start_of(hour) for hour in (499, 404, 403, 308)] == [404, 404, 308, 308]


@pytest.mark.parametrize("hour", [308, 331, 403, 404, 450, 499, 500, 523, 599])
def test_a_stretch_ends_a_week_before_its_segment_at_the_hour_of_day_the_missing_hours_begin(
    hour: int,
) -> None:
    start = FRAME.start_of(hour)

    end = stretch_end(FORM, FRAME, hour)

    assert start - GAP - 24 < end <= start - GAP
    assert (hour - RECENT - end) % 24 == 0
    assert stretch_end(Reference(48, aligned=False), FRAME, hour) == start - GAP


@pytest.mark.parametrize("hour", [404, 450, 499, 500, 599])
def test_the_reference_form_hands_no_temperature_since_its_stretch_and_nothing_after_the_hour(
    hour: int,
) -> None:
    read = hourly()
    end = stretch_end(FORM, FRAME, hour)
    stretch = set(range(end - FORM.length, end))
    recent = set(range(hour - RECENT, hour + 1))
    kept = reference_digest(read, hour)

    scored: set[int] = set()
    handed: set[tuple[int, int]] = set()
    for moved in range(HOURS):
        targets = read.targets.copy()
        targets[moved] += 1.0
        if reference_digest(HourlyInputs(read.context, targets, read.whole), hour) != kept:
            scored.add(moved)
        for column in range(TEMPERATURES + CONDITIONS):
            context = read.context.copy()
            context[moved, column] += 1.0
            if reference_digest(HourlyInputs(context, read.targets, read.whole), hour) != kept:
                handed.add((moved, column))

    # The temperatures as they are scored, over the stretch alone; the conditions over the
    # stretch, the 24 hours before the hour and the hour, and never a temperature's every-row
    # mean.
    assert scored == stretch
    assert handed == {
        (moved, column)
        for moved in stretch | recent
        for column in range(TEMPERATURES, TEMPERATURES + CONDITIONS)
    }
    assert max(stretch) < FRAME.start_of(hour) - GAP


def test_the_reference_form_hands_the_temperatures_missing_for_the_day_before_the_hour() -> None:
    handed, known = reference_input(hourly(), FORM, FRAME, 450, np.asarray([1, 3], np.int64))

    assert handed["target"].shape == (2, FORM.length + RECENT)
    assert np.isfinite(handed["target"][:, : FORM.length]).all()
    assert np.isnan(handed["target"][:, FORM.length :]).all()
    assert {len(series) for series in handed["past_covariates"].values()} == {72}
    assert {len(series) for series in handed["future_covariates"].values()} == {1}
    assert known.all()


def test_what_the_reference_form_hands_holds_to_the_bit() -> None:
    values = patterned(HOURS, TEMPERATURES + CONDITIONS)
    read = HourlyInputs(values, values[:, :TEMPERATURES].copy(), np.ones(HOURS, dtype=np.bool_))
    parts: list[NDArray[np.float64] | str] = []
    for form in (FORM, Reference(48, aligned=False)):
        handed, known = reference_input(read, form, FRAME, 450, np.arange(TEMPERATURES))
        parts += [form.name, handed["target"], known.astype(np.float64)]
        for kind in ("past_covariates", "future_covariates"):
            parts += [part for name, series in handed[kind].items() for part in (name, series)]

    assert digest_of(*parts) == "044812daa1d98ace2051560aa82759c7f33762a415272942d56037471dce6258"


def test_a_temperature_known_in_under_half_its_stretch_is_not_answered() -> None:
    read = hourly()
    end = stretch_end(FORM, FRAME, 450)
    read.targets[end - FORM.length : end - 23, 2] = np.nan
    read.targets[end - FORM.length : end - 24, 0] = np.nan

    _, known = reference_input(read, FORM, FRAME, 450, np.arange(TEMPERATURES))

    assert known.tolist() == [True, True, False, True]


def test_half_a_week_known_is_enough_of_a_stretch_longer_than_a_week() -> None:
    long = Reference(200)
    read = hourly()
    end = stretch_end(long, FRAME, 450)
    read.targets[end - 200 : end, 0] = np.nan
    read.targets[end - 84 : end, 0] = 1.0
    read.targets[end - 200 : end, 1] = np.nan
    read.targets[end - 83 : end, 1] = 1.0

    _, known = reference_input(read, long, FRAME, 450, np.arange(TEMPERATURES))

    assert least_known(200) == least_known(8192) == 84
    assert least_known(48) == 24
    assert known.tolist() == [True, False, True, True]


def test_an_hour_no_temperature_is_known_for_is_not_handed_to_the_model() -> None:
    read = hourly()
    end = stretch_end(FORM, FRAME, 450)
    read.targets[end - FORM.length : end] = np.nan
    model = Counting()

    answers = reference_answers(read, FORM, FRAME, model, 1, span=(449, 451))

    # The hours of one day share a stretch's end: hour 450's and its neighbours' are unknown.
    assert model.inputs == 0
    assert np.isnan(answers).all()
    # One temperature known again: the hours are handed, and it alone is answered.
    read.targets[end - FORM.length : end, 2] = 1.0
    answers = reference_answers(read, FORM, FRAME, model, 1, span=(449, 451))
    assert model.inputs == 3
    assert np.isfinite(answers[449:452, 2]).all()
    assert np.isnan(np.delete(answers[449:452], 2, axis=1)).all()


def test_an_hour_whose_stretch_begins_with_the_excerpt_is_the_first_answered() -> None:
    # The hours from 216 on read the 48 hours that end a week before, at their hour of day:
    # only at midnight of the frame is that the excerpt's first 48.
    hours = reference_hours(
        hourly(), FORM, Frame(anchor=216, segment=1000), np.arange(TEMPERATURES)
    )

    assert hours.tolist() == list(range(216, HOURS, 24))
    assert stretch_end(FORM, Frame(anchor=216, segment=1000), 216) == FORM.length


def test_a_reference_forms_hour_is_answered_where_its_whole_stretch_lies_in_the_excerpt() -> None:
    read = hourly()
    read.whole[420] = False
    read.targets[430] = np.nan

    hours = reference_hours(read, FORM, FRAME, np.arange(TEMPERATURES))

    # The segment from hour 212 would read a stretch that starts before the first hour; within
    # the next the stretch of the last hours of each day starts earliest.
    assert hours.min() == 308
    assert set(range(308, HOURS)) - set(hours.tolist()) == {420, 430}
    with pytest.raises(ValueError, match="starts before the first hour"):
        reference_input(read, FORM, FRAME, 307, np.arange(TEMPERATURES))
    assert reference_hours(read, FORM, FRAME, np.arange(TEMPERATURES), (400, 410)).tolist() == list(
        range(400, 411)
    )


def test_the_reference_forms_answers_are_one_call_an_hour_whatever_the_batch() -> None:
    read = hourly()
    model = Echo()

    answers = reference_answers(read, FORM, FRAME, model, 1, batch=7, span=(440, 520))
    alone = reference_answers(read, FORM, FRAME, Echo(), 1, batch=1, span=(440, 520))

    assert set(model.horizons) == {1}
    assert sum(model.batches) == 81
    assert np.array_equal(answers, alone, equal_nan=True)
    assert np.isfinite(answers[440:521]).all()
    assert np.isnan(np.delete(answers, np.arange(440, 521), axis=0)).all()
    handed, _ = reference_input(read, FORM, FRAME, 450, np.arange(TEMPERATURES))
    assert np.allclose(answers[450], Echo()([handed], 1)[0][:, 1, -1])


def test_a_rise_that_begins_where_the_year_ends_is_in_nothing_the_reference_form_is_handed() -> (
    None
):
    read = hourly()
    after = Ramp(temperature=1, first=FRAME.anchor, last=HOURS - 1, amplitude=40.0)
    before = Ramp(temperature=1, first=FRAME.anchor - 200, last=HOURS - 1, amplitude=40.0)

    clean = [reference_digest(read, hour) for hour in range(FRAME.anchor, HOURS)]
    risen = [reference_digest(after.laid_into(read), hour) for hour in range(FRAME.anchor, HOURS)]
    early = [reference_digest(before.laid_into(read), hour) for hour in range(FRAME.anchor, HOURS)]

    assert risen == clean
    # A rise already growing a week before the year ends lies in the stretch: read as normal.
    assert all(a != b for a, b in zip(early, clean, strict=True))


class Counting(Echo):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = 0

    def __call__(self, batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        self.inputs += len(batch)
        return super().__call__(batch, horizon)


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_an_input_handed_before_is_answered_from_what_it_was_answered(variant: str) -> None:
    delay = VARIANTS[variant]
    whole = hourly()
    # Another excerpt of the turbine, 100 hours later: the hours they share are inputs met before.
    later_values = context()[100:]
    later = hourly(later_values)
    alone, shared = Counting(), Counting()

    expected = answers_of(later, delay, alone, 1)
    answered: dict[str, NDArray[np.float64]] = {}
    answers_of(whole, delay, shared, 1, answered=answered)
    before = shared.inputs
    again = answers_of(later, delay, shared, 1, answered=answered)

    assert np.array_equal(again, expected, equal_nan=True)
    assert shared.inputs - before < alone.inputs / 4


def test_the_answers_an_excerpt_holds_stand_for_its_inputs_when_a_run_takes_up_again() -> None:
    delay = VARIANTS["day"]
    read = hourly()
    answers = answers_of(read, delay, Echo(), 1)
    model = Counting()

    again = answers_of(read, delay, model, 1, answered=answered_from(read, answers, delay))

    assert model.inputs == 0
    assert np.array_equal(again, answers, equal_nan=True)


def test_a_stopped_hour_is_handed_as_every_rows_mean_though_it_is_not_scored() -> None:
    values = context()
    read = hourly(values)
    stopped = 430
    # A stop: every row's mean reads the turbine cooling, no whole hour of normal operation.
    read.targets[stopped] = np.nan
    read.context[stopped, :TEMPERATURES] = 3.0

    seen: list[Input] = []

    def recording(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        seen.extend(batch)
        return Echo()(batch, horizon)

    answers_of(read, 0, recording, 1, span=(450, 450))

    assert stopped not in hours_to_answer(read, 0, np.arange(TEMPERATURES))
    (handed,) = seen
    assert np.all(handed["target"][:, stopped - (450 - CONTEXT)] == 3.0)


def test_the_answers_of_a_run_over_some_hours_stand_for_those_hours_alone() -> None:
    delay = VARIANTS["hour"]
    read = hourly()
    span = (300, 320)
    answers = answers_of(read, delay, Echo(), 1, span=span)
    model = Counting()

    answers_of(read, delay, model, 1, answered=answered_from(read, answers, delay, span))

    every = sum(len(hours_to_answer(read, delay, chunk)) for chunk in chunks_of(4, 3))
    assert model.inputs == every - (span[1] - span[0] + 1)


def test_a_stop_is_six_hours_of_a_rotor_still_or_unrecorded_by_the_fitted_hours_speed() -> None:
    speed = np.full(60, 10.0)
    speed[5:10] = 0.0  # five hours: no stop
    speed[20:26] = 0.9  # six hours under a tenth of the fitted hours' 99th percentile
    speed[40:48] = 1.1  # slow, yet over a tenth: no stop
    speed[30:33] = np.nan
    speed[33:37] = 0.0  # unrecorded and still, seven hours together
    speed[50:] = 1000.0  # after the fitted hours: sets no threshold

    stop = stops_of(speed, fitted=50)

    assert np.flatnonzero(stop).tolist() == [*range(20, 26), *range(30, 37)]
    with pytest.raises(ValueError, match="no fitted hour"):
        stops_of(np.full(10, np.nan), fitted=5)


def test_an_hour_holds_a_stop_where_one_lies_in_the_hours_its_input_reaches() -> None:
    stop = np.zeros(100, dtype=np.bool_)
    stop[10:16] = True

    held = holds_stop(stop, reach_of(VARIANTS["hour"]))

    assert reach_of(VARIANTS["week"]) == 215
    # The stop's own hours, whose conditions the horizon holds, and the 47 after it.
    assert np.flatnonzero(held).tolist() == list(range(10, 16 + 47))


SOURCE = ("c" * 40, False)


def hours_file(directory: Path, label: str = "A-1") -> Path:
    """An excerpt's hours as the trees' run writes what the forecaster reads of them."""
    values = context()
    path = directory / f"hourly-{label}.npz"
    np.savez_compressed(
        path,
        context=values,
        targets=values[:, :TEMPERATURES],
        features=values[:, TEMPERATURES:],
        conditions=np.asarray([f"c{i}" for i in range(CONDITIONS)]),
    )
    return path


def test_answers_are_kept_with_what_they_were_answered_from(tmp_path: Path) -> None:
    path = hours_file(tmp_path)

    write_answers([path], tmp_path, "day", Echo(), 1, source=SOURCE)

    held = np.load(tmp_path / answers_name("day", "A-1"))
    assert Provenance.of(held) == Provenance(file_digest(path), "day", *SOURCE)
    assert np.array_equal(held["answers"], answers_of(hourly(), 24, Echo(), 1), equal_nan=True)
    assert not list(tmp_path.glob("partial-*"))


def test_an_excerpt_written_by_the_same_run_is_not_asked_again_and_seeds_its_farm(
    tmp_path: Path,
) -> None:
    first = hours_file(tmp_path)
    write_answers([first], tmp_path, "day", Echo(), 1, source=SOURCE)
    model = Counting()

    # Another excerpt of the farm with the same hours: every input was answered before.
    write_answers([first, hours_file(tmp_path, "A-2")], tmp_path, "day", model, 1, source=SOURCE)

    assert model.inputs == 0
    again = np.load(tmp_path / answers_name("day", "A-2"))["answers"]
    kept = np.load(tmp_path / answers_name("day", "A-1"))["answers"]
    assert np.array_equal(again, kept, equal_nan=True)


@pytest.mark.parametrize(
    ("source", "span", "message"),
    [
        (SOURCE, (300, 320), r"answered the hours \(300, 320\), not None"),
        (("c" * 40, True), None, "tracked changes"),
        (("d" * 40, False), None, "ran at ddddddddd, not ccccccccc"),
    ],
)
def test_a_file_this_run_would_not_write_stops_it(
    tmp_path: Path, source: tuple[str, bool], span: tuple[int, int] | None, message: str
) -> None:
    path = hours_file(tmp_path)
    # A run over some hours, a trial with changes, a run at another commit: none is this run's.
    write_answers([path], tmp_path, "day", Echo(), 1, source=source, span=span)

    with pytest.raises(SystemExit, match=message):
        write_answers([path], tmp_path, "day", Echo(), 1, source=SOURCE)


def test_answers_of_other_hours_another_form_or_other_segments_are_refused() -> None:
    held = Provenance("a" * 64, "day", *SOURCE)
    framed = Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 96), runtime="as run")

    assert held.refusal(held) is None
    assert "other hours" in str(held.refusal(Provenance("b" * 64, "day", *SOURCE)))
    assert "the form day, not week" in str(held.refusal(Provenance("a" * 64, "week", *SOURCE)))
    assert "on a clean tree" in str(held.refusal(Provenance("a" * 64, "day", "c" * 40, True)))
    assert "cut the hours as (500, 96), not (500, 720)" in str(
        framed.refusal(Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 720)))
    )
    # A reading names no runtime and takes any; a run takes only its own.
    assert framed.refusal(Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 96))) is None
    assert "ran as as run, not otherwise" in str(
        framed.refusal(
            Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 96), runtime="otherwise")
        )
    )


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_a_file_written_before_the_forms_had_names_reads_as_its_variant(
    tmp_path: Path, variant: str
) -> None:
    np.savez_compressed(
        tmp_path / "old.npz",
        hourly_sha256="a" * 64,
        delay=VARIANTS[variant],
        commit="c" * 40,
        dirty=False,
    )

    assert Provenance.of(np.load(tmp_path / "old.npz")) == Provenance("a" * 64, variant, *SOURCE)


def test_a_trial_takes_a_file_of_any_source_but_of_no_other_hours_or_segments(
    tmp_path: Path,
) -> None:
    written = Provenance("a" * 64, "reference-48", "d" * 40, True, frame=(500, 96))
    saved(tmp_path / "answers.npz", written, answers=np.zeros(3))
    wanted = Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 96))

    with pytest.raises(SystemExit, match=r"answers\.npz: the forecaster ran at ddddddddd"):
        kept(tmp_path / "answers.npz", wanted)
    assert kept(tmp_path / "answers.npz", wanted, any_source=True)["answers"].tolist() == [0, 0, 0]
    with pytest.raises(SystemExit, match="cut the hours as"):
        kept(tmp_path / "answers.npz", replace(wanted, frame=(500, 720)), any_source=True)
    with pytest.raises(SystemExit, match="other hours"):
        kept(tmp_path / "answers.npz", replace(wanted, hourly_sha256="b" * 64), any_source=True)


LONG = 1000


def long_file(directory: Path) -> Path:
    """Hours enough for a rise half grown a week and more before the year ends."""
    values = patterned(LONG, TEMPERATURES + CONDITIONS)
    values = np.where(np.isnan(values), 1.0, values)
    path = directory / "hourly-A-1.npz"
    np.savez_compressed(
        path,
        context=values,
        targets=values[:, :TEMPERATURES],
        features=values[:, TEMPERATURES:],
        conditions=np.asarray([f"c{i}" for i in range(CONDITIONS)]),
    )
    return path


def planned(amplitude: float = 4.0, last: int = 899) -> list[dict[str, str]]:
    """An excerpt's rises in its second temperature: two lengths by three sizes, as the plan's."""
    return [
        {
            "farm": "A",
            "event": "1",
            "temperature": "1",
            "days": str(days),
            "amplitude_sd": str(size),
            "amplitude": str(amplitude * size),
            "first": str(last - days * 24 + 1),
            "last": str(last),
            "reference_first": "320",
            "reference_last": str(last - 400),
        }
        for days in (7, 16)
        for size in (1.0, 2.0, 4.0)
    ]


def test_an_early_rise_is_the_longest_of_the_middle_size_half_grown_where_the_year_ends() -> None:
    rows = planned()

    (row,) = early_rows(rows)
    rise = early_rise(row)

    assert (row["days"], row["amplitude_sd"]) == ("16", "2.0")
    assert rise == Ramp(temperature=1, first=300, last=699, amplitude=8.0)
    assert rise.over(LONG)[499] == pytest.approx(4.0)


def test_a_reference_forms_files_hold_its_clean_answers_and_its_early_rises(tmp_path: Path) -> None:
    path = long_file(tmp_path)
    rows = planned()
    frame = Frame(anchor=500, segment=400)

    write_rises(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE, runtime="as run")

    read = HourlyInputs.read(path)
    clean = np.load(tmp_path / clean_name(FORM.name, "A-1"))
    assert Provenance.of(clean) == Provenance(
        file_digest(path),
        "reference-48",
        *SOURCE,
        span=(320, 899),
        frame=(500, 400),
        runtime="as run",
    )
    expected = reference_answers(read, FORM, frame, Echo(), 1, span=(320, 899))
    assert np.array_equal(clean["answers"], expected, equal_nan=True)
    assert np.isfinite(clean["answers"][500:900]).all()
    (row,) = early_rows(rows)
    early = np.load(tmp_path / early_name(FORM.name, row))
    rise = early_rise(row)
    assert Provenance.of(early).rise == (1, 300, 699, 8.0)
    assert Provenance.of(early).span == (500, 699)
    assert early["chunk"].tolist() == list(range(TEMPERATURES))
    fresh = reference_answers(rise.laid_into(read), FORM, frame, Echo(), 1, span=(500, 699))
    assert np.array_equal(early["answers"], fresh[500:700], equal_nan=True)
    # The rise lies in the stretch: the answers after the year are not the clean ones.
    assert not np.array_equal(early["answers"], clean["answers"][500:700])
    model = Counting()
    write_rises(rows, tmp_path, tmp_path, FORM, model, 1, source=SOURCE, runtime="as run")
    assert model.inputs == 0


def test_a_reference_form_answers_only_the_chunks_its_rises_lie_in(tmp_path: Path) -> None:
    wide = patterned(LONG, 40 + 2)
    wide = np.where(np.isnan(wide), 1.0, wide)
    np.savez_compressed(
        tmp_path / "hourly-A-1.npz",
        context=wide,
        targets=wide[:, :40],
        features=wide[:, 40:],
        conditions=np.asarray(["c0", "c1"]),
    )
    rows = [row | {"temperature": "35"} for row in planned()]

    write_rises(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE)

    answers = np.load(tmp_path / clean_name(FORM.name, "A-1"))["answers"]
    assert chunk_holding(40, 2, 35).tolist() == list(range(20, 40))
    assert np.isnan(answers[:, :20]).all()
    assert np.isfinite(answers[500:900, 20:]).all()


@pytest.mark.parametrize(
    ("rows", "source", "runtime", "message"),
    [
        (planned(last=923), SOURCE, "as run", r"cut the hours as \(500, 400\), not \(524, 400\)"),
        (planned(amplitude=5.0), SOURCE, "as run", r"early-reference-48-A-1-1.npz: .* the rise"),
        (planned(), ("d" * 40, False), "as run", "ran at ccccccccc, not ddddddddd"),
        (planned(), SOURCE, "otherwise", "ran as as run, not otherwise"),
    ],
)
def test_a_plan_laid_anew_or_another_run_stops_on_the_files_of_the_old_one(
    tmp_path: Path, rows: list[dict[str, str]], source: tuple[str, bool], runtime: str, message: str
) -> None:
    long_file(tmp_path)
    write_rises(planned(), tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE, runtime="as run")

    with pytest.raises(SystemExit, match=message):
        write_rises(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=source, runtime=runtime)
