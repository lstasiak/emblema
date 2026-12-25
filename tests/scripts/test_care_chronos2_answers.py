"""The forecaster as a model of normal behaviour on the fault benchmark: what an hour is handed."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import (
    GAP,
    RECENT,
    Frame,
    HourlyInputs,
    Input,
    Provenance,
    Ramp,
    Reference,
    chunk_holding,
    chunks_of,
    clean_name,
    early_name,
    early_rise,
    early_rows,
    file_digest,
    holds_stop,
    kept,
    least_known,
    reference_answers,
    reference_hours,
    reference_input,
    saved,
    stops_of,
    stretch_end,
    write_rises,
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
    parts: list[NDArray[np.float64] | str] = [handed["target"]]
    for kind in ("past_covariates", "future_covariates"):
        parts += [part for name, series in handed[kind].items() for part in (name, series)]
    return digest_of(*parts)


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
