"""The forecaster as a model of normal behaviour on the fault benchmark: what an hour is handed."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import (
    LEAST_KNOWN,
    VARIANTS,
    HourlyInputs,
    Input,
    Provenance,
    Ramp,
    answered_from,
    answers_name,
    answers_of,
    chunk_holding,
    chunks_of,
    clean_name,
    file_digest,
    gap_input,
    holds_stop,
    hours_to_answer,
    input_digest,
    ramp_answers,
    ramp_name,
    reach_of,
    stops_of,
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
            level = np.nanmean(target, axis=1) + covariates / 1000.0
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


def test_the_other_form_holds_the_same_hours_back_one_hour_ahead() -> None:
    values = context()
    hour, delay = 450, VARIANTS["day"]
    strict, _ = strict_input(values, TEMPERATURES, hour, delay, np.arange(TEMPERATURES))
    gap, _ = gap_input(values, TEMPERATURES, hour, delay, np.arange(TEMPERATURES))

    assert np.array_equal(gap["target"][:, :CONTEXT], strict["target"])
    assert np.isnan(gap["target"][:, CONTEXT:]).all()
    assert gap["target"].shape[1] == CONTEXT + delay
    assert len(gap["future_covariates"][f"s{TEMPERATURES}"]) == 1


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


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_a_rises_answers_are_the_clean_ones_until_the_rise_is_handed(variant: str) -> None:
    delay = VARIANTS[variant]
    read = hourly()
    clean = answers_of(read, delay, Echo(), 1)
    rise = Ramp(temperature=1, first=300, last=360 + delay, amplitude=40.0)

    answers = ramp_answers(read, clean, rise, delay, Echo(), 1)
    fresh = answers_of(rise.laid_into(read), delay, Echo(), 1)

    assert answers.shape == (rise.last - rise.first + 1, TEMPERATURES)
    assert np.array_equal(answers, fresh[rise.first : rise.last + 1], equal_nan=True)
    assert np.array_equal(answers[: delay + 1], clean[rise.first : rise.first + delay + 1])
    assert not np.array_equal(answers[delay + 1 :], clean[rise.first + delay + 1 : rise.last + 1])


def test_a_rises_answers_are_its_chunks_alone() -> None:
    wide = patterned(HOURS, 40 + 2)
    read = HourlyInputs(
        context=np.where(np.isnan(wide), 1.0, wide),
        targets=np.where(np.isnan(wide[:, :40]), 1.0, wide[:, :40]),
        whole=np.ones(HOURS, dtype=np.bool_),
    )
    clean = answers_of(read, 0, Echo(), 1)
    rise = Ramp(temperature=35, first=300, last=320, amplitude=4.0)

    answers = ramp_answers(read, clean, rise, 0, Echo(), 1)

    assert chunk_holding(40, 2, 35).tolist() == list(range(20, 40))
    assert answers.shape == (21, 20)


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


def planned(amplitude: float = 4.0, last: int = 323) -> list[dict[str, str]]:
    """One rise of a day in an excerpt's second temperature, as a row of the plan."""
    return [
        {
            "farm": "A",
            "event": "1",
            "temperature": "1",
            "days": "1",
            "amplitude_sd": "2.0",
            "amplitude": str(amplitude),
            "first": str(last - 23),
            "last": str(last),
            "reference_first": "200",
        }
    ]


def test_answers_are_kept_with_what_they_were_answered_from(tmp_path: Path) -> None:
    path = hours_file(tmp_path)

    write_answers([path], tmp_path, "day", Echo(), 1, source=SOURCE)

    held = np.load(tmp_path / answers_name("day", "A-1"))
    assert Provenance.of(held) == Provenance(file_digest(path), 24, *SOURCE)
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


def test_answers_of_other_hours_or_another_delay_are_refused() -> None:
    held = Provenance("a" * 64, 24, *SOURCE)

    assert held.refusal(held) is None
    assert "other hours" in str(held.refusal(Provenance("b" * 64, 24, *SOURCE)))
    assert "24 hours, not 168" in str(held.refusal(Provenance("a" * 64, 168, *SOURCE)))
    assert "on a clean tree" in str(held.refusal(Provenance("a" * 64, 24, "c" * 40, True)))


def test_a_rises_file_holds_its_chunks_answers_through_the_rise(tmp_path: Path) -> None:
    path = hours_file(tmp_path)
    rows = planned()
    ramp = Ramp.planned(rows[0])

    write_rises(rows, tmp_path, tmp_path, "hour", Echo(), 1, source=SOURCE)

    clean = np.load(tmp_path / clean_name("hour", "A-1"))
    risen = np.load(tmp_path / ramp_name("hour", rows[0]))
    assert ramp == Ramp(temperature=1, first=300, last=323, amplitude=4.0)
    assert Provenance.of(clean) == Provenance(file_digest(path), 0, *SOURCE, span=(200, 323))
    assert Provenance.of(risen).rise == (1, 300, 323, 4.0)
    expected = ramp_answers(HourlyInputs.read(path), clean["answers"], ramp, 0, Echo(), 1)
    assert np.array_equal(risen["answers"], expected, equal_nan=True)
    assert risen["chunk"].tolist() == list(range(TEMPERATURES))
    model = Counting()
    write_rises(rows, tmp_path, tmp_path, "hour", model, 1, source=SOURCE)
    assert model.inputs == 0


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (planned(amplitude=5.0), r"answered the rise \(1.0, 300.0, 323.0, 4.0\)"),
        (planned(last=347), r"answered the hours \(200, 323\), not \(200, 347\)"),
    ],
)
def test_a_plan_laid_anew_stops_on_the_files_of_the_old_one(
    tmp_path: Path, rows: list[dict[str, str]], message: str
) -> None:
    hours_file(tmp_path)
    write_rises(planned(), tmp_path, tmp_path, "hour", Echo(), 1, source=SOURCE)

    # The rise's size or its place moved: its file's name is the old one's.
    with pytest.raises(SystemExit, match=message):
        write_rises(rows, tmp_path, tmp_path, "hour", Echo(), 1, source=SOURCE)


def test_clean_answers_over_another_span_are_not_read_for_a_plan_laid_anew(tmp_path: Path) -> None:
    hours_file(tmp_path)
    write_rises(planned(), tmp_path, tmp_path, "hour", Echo(), 1, source=SOURCE)
    for path in tmp_path.glob("ramp-*"):
        path.unlink()

    # A run stopped before its rises, the plan moved since: the clean answers are the old span's.
    with pytest.raises(SystemExit, match=r"clean-hour-A-1.npz: the forecaster answered the hours"):
        write_rises(planned(last=347), tmp_path, tmp_path, "hour", Echo(), 1, source=SOURCE)
