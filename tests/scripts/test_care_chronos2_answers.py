"""The forecaster as a model of normal behaviour on the fault benchmark: what an hour is handed."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import (
    GAP,
    RECENT,
    SEGMENT,
    Frame,
    HourlyInputs,
    Input,
    Provenance,
    Reference,
    chunks_of,
    holds_stop,
    least_known,
    reference_answers,
    reference_hours,
    reference_input,
    stops_of,
    stretch_end,
    write_years,
)
from tests.support.pinned import digest_of, patterned

TEMPERATURES, CONDITIONS = 4, 3
HOURS, FITTED = 600, 400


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


def test_a_farms_temperatures_are_chunked_with_every_condition_within_32_variates() -> None:
    assert [len(chunk) for chunk in chunks_of(74, 7)] == [25, 25, 24]
    assert [len(chunk) for chunk in chunks_of(24, 5)] == [24]
    assert np.concatenate(chunks_of(74, 7)).tolist() == list(range(74))
    with pytest.raises(ValueError, match="no room"):
        chunks_of(3, 32)


def test_an_answer_of_the_wrong_width_or_not_finite_is_refused() -> None:
    def narrow(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        return [np.zeros((1, 3, horizon), dtype=np.float32) for _ in batch]

    def missing(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        return [np.full((TEMPERATURES, 3, horizon), np.nan, dtype=np.float32) for _ in batch]

    with pytest.raises(ValueError, match="variates answered"):
        reference_answers(hourly(), FORM, FRAME, narrow, 1)
    with pytest.raises(ValueError, match="not finite"):
        reference_answers(hourly(), FORM, FRAME, missing, 1)


FORM = Reference(48)
# The hours before hour 500 are cut back into segments of 96 hours.
FRAME = Frame(anchor=500, segment=96)


def reference_digest(read: HourlyInputs, hour: int, form: Reference = FORM) -> str:
    handed, _ = reference_input(read, form, FRAME, hour, np.arange(TEMPERATURES))
    parts: list[NDArray[np.float64] | str] = [handed["target"]]
    for kind in ("past_covariates", "future_covariates"):
        parts += [part for name, series in handed[kind].items() for part in (name, series)]
    return digest_of(*parts)


def test_a_reference_forms_name_stands_for_it() -> None:
    assert Reference.named("reference-720") == Reference(720)
    assert Reference(720).tokens == 49
    for name in ("hour", "reference-", "reference-0", "reference-48-unaligned"):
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

    end = stretch_end(FRAME, hour)

    assert start - GAP - 24 < end <= start - GAP
    assert (hour - RECENT - end) % 24 == 0


@pytest.mark.parametrize("hour", [404, 450, 499, 500, 599])
def test_the_reference_form_hands_no_temperature_since_its_stretch_and_nothing_after_the_hour(
    hour: int,
) -> None:
    read = hourly()
    end = stretch_end(FRAME, hour)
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
    handed, known = reference_input(read, FORM, FRAME, 450, np.arange(TEMPERATURES))
    parts += [FORM.name, handed["target"], known.astype(np.float64)]
    for kind in ("past_covariates", "future_covariates"):
        parts += [part for name, series in handed[kind].items() for part in (name, series)]

    assert digest_of(*parts) == "96614839f551150b6e44075acef164d1bf22f7b5cf04a954d79675193a9a5319"


def test_a_temperature_known_in_under_half_its_stretch_is_not_answered() -> None:
    read = hourly()
    end = stretch_end(FRAME, 450)
    read.targets[end - FORM.length : end - 23, 2] = np.nan
    read.targets[end - FORM.length : end - 24, 0] = np.nan

    _, known = reference_input(read, FORM, FRAME, 450, np.arange(TEMPERATURES))

    assert known.tolist() == [True, True, False, True]


def test_half_a_week_known_is_enough_of_a_stretch_longer_than_a_week() -> None:
    long = Reference(200)
    read = hourly()
    end = stretch_end(FRAME, 450)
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
    end = stretch_end(FRAME, 450)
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
    assert stretch_end(Frame(anchor=216, segment=1000), 216) == FORM.length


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


class Counting(Echo):
    def __init__(self) -> None:
        super().__init__()
        self.inputs = 0

    def __call__(self, batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
        self.inputs += len(batch)
        return super().__call__(batch, horizon)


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

    held = holds_stop(stop, RECENT)

    # The stop's own hours and the 24 after it, whose input holds its last hour.
    assert np.flatnonzero(held).tolist() == list(range(10, 16 + RECENT))


SOURCE = ("c" * 40, False)


def test_answers_of_other_hours_another_form_or_other_segments_are_refused() -> None:
    held = Provenance("a" * 64, "reference-24", *SOURCE)
    framed = Provenance("a" * 64, "reference-48", *SOURCE, frame=(500, 96), runtime="as run")

    assert held.refusal(held) is None
    assert "other hours" in str(held.refusal(Provenance("b" * 64, "reference-24", *SOURCE)))
    assert "the form reference-24, not reference-96" in str(
        held.refusal(Provenance("a" * 64, "reference-96", *SOURCE))
    )
    assert "on a clean tree" in str(
        held.refusal(Provenance("a" * 64, "reference-24", "c" * 40, True))
    )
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


LONG = 2700
STARTS = (1200, 1920)


def planned_year(
    directory: Path, fault: tuple[int, ...] = (), temperatures: int = TEMPERATURES
) -> list[dict[str, str]]:
    """An excerpt's hours and its sibling's fault hours as the forecaster reads them, planned."""
    values = patterned(LONG, temperatures + CONDITIONS)
    values = np.where(np.isnan(values), 1.0, values)
    np.savez_compressed(
        directory / "hourly-A-1.npz",
        context=values,
        targets=values[:, :temperatures],
        features=values[:, temperatures:],
        conditions=np.asarray([f"c{i}" for i in range(CONDITIONS)]),
    )
    mask = np.zeros(LONG, dtype=np.bool_)
    mask[list(fault)] = True
    masks: dict[str, Any] = {"A-1": mask}
    np.savez_compressed(directory / "siblings.npz", **masks)
    return [{"label": "A-1", "starts": " ".join(str(start) for start in STARTS)}]


def test_a_planned_years_segments_are_answered_and_kept_with_what_they_were_answered_from(
    tmp_path: Path,
) -> None:
    rows = planned_year(tmp_path)

    write_years(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE, runtime="as run")

    held = np.load(tmp_path / "answers-A-1.npz")
    answered = np.isfinite(held["answers"]).any(axis=1)
    # The segments' hours and no other: the first begins 1,200 hours in, the last ends 2,640.
    assert np.flatnonzero(answered)[[0, -1]].tolist() == [STARTS[0], STARTS[-1] + SEGMENT - 1]
    assert held["starts"].tolist() == list(STARTS)
    assert not list(tmp_path.glob("partial-*"))
    found = Provenance.of(held)
    assert (found.form, found.commit, found.dirty, found.runtime) == (FORM.name, *SOURCE, "as run")
    assert (found.span, found.frame) == ((1200, 2639), (2640, SEGMENT))
    frame = Frame(STARTS[-1] + SEGMENT, SEGMENT)
    read = HourlyInputs.read(tmp_path / "hourly-A-1.npz")
    whole = reference_answers(read, FORM, frame, Echo(), 1, span=(1200, 2639))
    assert np.array_equal(held["answers"], whole, equal_nan=True)
    model = Counting()
    # A file this very run would write is passed over.
    write_years(rows, tmp_path, tmp_path, FORM, model, 1, source=SOURCE, runtime="as run")
    assert model.inputs == 0


def test_an_hour_of_a_siblings_fault_is_handed_to_the_forecaster_as_missing(tmp_path: Path) -> None:
    # An hour in the first segment's stretch, which ends a week before it.
    fault = STARTS[0] - GAP - 30
    rows = planned_year(tmp_path, fault=(fault,))
    out = tmp_path / "out"
    out.mkdir()
    write_years(rows, tmp_path, out, FORM, Echo(), 1, source=SOURCE)
    plain = np.load(out / "answers-A-1.npz")["answers"]
    held = dict(np.load(tmp_path / "hourly-A-1.npz"))
    held["targets"] = held["targets"].copy()
    held["targets"][fault] += 100.0
    np.savez_compressed(tmp_path / "hourly-A-1.npz", **held)
    other = tmp_path / "other"
    other.mkdir()

    write_years(rows, tmp_path, other, FORM, Echo(), 1, source=SOURCE)

    # What the turbine read in that hour reaches no answer.
    assert np.array_equal(np.load(other / "answers-A-1.npz")["answers"], plain, equal_nan=True)
    unmasked = tmp_path / "unmasked"
    unmasked.mkdir()
    none: dict[str, Any] = {"A-1": np.zeros(LONG, dtype=np.bool_)}
    np.savez_compressed(tmp_path / "siblings.npz", **none)
    write_years(rows, tmp_path, unmasked, FORM, Echo(), 1, source=SOURCE)
    assert not np.array_equal(
        np.load(unmasked / "answers-A-1.npz")["answers"], plain, equal_nan=True
    )
    # Answers of other fault hours are not this run's.
    with pytest.raises(SystemExit, match="other hours"):
        write_years(rows, tmp_path, other, FORM, Echo(), 1, source=SOURCE)


@pytest.mark.parametrize(
    ("starts", "source", "runtime", "message"),
    [
        ("1224 1944", SOURCE, "as run", r"cut the hours as \(2640, 720\), not \(2664, 720\)"),
        ("1200 1944", SOURCE, "as run", "do not lie 720 hours apart"),
        ("", SOURCE, "as run", "do not lie 720 hours apart"),
        ("1200 1920", ("d" * 40, False), "as run", "ran at ccccccccc, not ddddddddd"),
        ("1200 1920", ("c" * 40, True), "as run", "on a clean tree"),
        ("1200 1920", SOURCE, "otherwise", "ran as as run, not otherwise"),
    ],
)
def test_a_plan_laid_anew_or_another_run_stops_on_the_files_of_the_old_one(
    tmp_path: Path, starts: str, source: tuple[str, bool], runtime: str, message: str
) -> None:
    rows = planned_year(tmp_path)
    write_years(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE, runtime="as run")

    with pytest.raises(SystemExit, match=message):
        write_years(
            [rows[0] | {"starts": starts}],
            tmp_path,
            tmp_path,
            FORM,
            Echo(),
            1,
            source=source,
            runtime=runtime,
        )


def test_a_planned_year_is_answered_for_the_temperatures_of_the_first_call_alone(
    tmp_path: Path,
) -> None:
    # Forty temperatures beside three conditions take two calls of twenty temperatures each.
    rows = planned_year(tmp_path, temperatures=40)

    write_years(rows, tmp_path, tmp_path, FORM, Echo(), 1, source=SOURCE)

    answered = np.isfinite(np.load(tmp_path / "answers-A-1.npz")["answers"]).any(axis=0)
    assert answered.tolist() == [True] * 20 + [False] * 20
