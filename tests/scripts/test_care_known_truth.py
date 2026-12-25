"""The known truth for a model of normal behaviour: slow rises a detector must find."""

import csv
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts.care_chronos2_answers import (
    Frame,
    Input,
    Ramp,
    Reference,
    early_rows,
    write_rises,
)
from scripts.care_detection_reading import Reading
from scripts.care_excerpts import Event, Hours
from scripts.care_known_truth import (
    CLEARANCE,
    COMMON,
    COPY,
    DAYS,
    LEAST_REFERENCE,
    REFERENCE_FIRST,
    TEMPERATURE,
    TREES,
    Gathered,
    Laid,
    Span,
    chosen_excerpts,
    chosen_temperatures,
    chosen_variant,
    common_cells,
    concluded,
    faults_beside,
    gathered,
    judged,
    main,
    reach_named,
    retention,
    rise_statistic,
    sibling_hours,
    stop_echo,
    stretch_answers,
    unread,
    view_series,
    with_rise,
    write_plan,
)
from scripts.care_normal_behaviour_scores import HOURS_PER_WEEK
from tests.scripts.test_care_excerpts import excerpt

FITTED = 24 * 7 * 52
SIX = [f"A-{n}" for n in range(6)]


def residuals(seed: int = 2, temperatures: int = 6) -> NDArray[np.float64]:
    return np.random.default_rng(seed).standard_normal((FITTED, temperatures))


def laid(stop: NDArray[np.bool_] | None = None) -> Laid:
    values = residuals()
    return Laid(
        label="A-1",
        targets=values,
        trees=values,
        conditions=3,
        fitted=FITTED,
        span=Span.of(FITTED),
        stop=np.zeros(FITTED, dtype=np.bool_) if stop is None else stop,
    )


def test_a_rise_ends_a_month_before_the_year_and_the_reference_ends_where_the_longest_begins() -> (
    None
):
    span = Span.of(FITTED)

    assert span.last == FITTED - 1 - CLEARANCE
    assert span.first_of(7) == span.last - 7 * 24 + 1
    assert span.reference_last == span.first_of(max(DAYS)) - 1
    assert span.reference_first == REFERENCE_FIRST == 168 + 24
    assert Span.of(FITTED, weeks_back=3).last == span.last - 3 * HOURS_PER_WEEK


def test_a_large_slow_rise_reads_beyond_the_years_blocks_and_none_reads_as_chance() -> None:
    span = Span.of(FITTED)
    nulls, risen = [], []
    for seed in range(8):
        plain = residuals(seed)
        nulls.append(rise_statistic(plain, span, 15, TEMPERATURE, Reading.LEVEL, 0))
        lifted = plain.copy()
        lifted[:, 0] += Ramp(0, span.first_of(15), span.last, 30.0).over(FITTED)
        risen.append(rise_statistic(lifted, span, 15, TEMPERATURE, Reading.LEVEL, 0))

    assert all(value is not None for value in nulls + risen)
    assert np.mean([v for v in risen if v is not None]) > 0.9
    assert 0.2 < np.mean([v for v in nulls if v is not None]) < 0.8


def test_the_scale_is_the_references_and_nothing_of_the_rise() -> None:
    span = Span.of(FITTED)
    plain = residuals()
    moved = plain.copy()
    moved[span.reference_last + 1 :] *= 50.0
    reference = span.reference_last + 1 - span.reference_first

    before = view_series(plain, span, "mean", 0)
    after = view_series(moved, span, "mean", 0)

    assert np.array_equal(before[:reference], after[:reference], equal_nan=True)


def test_the_hours_a_stop_holds_scale_nothing_and_are_not_read() -> None:
    span = Span.of(FITTED)
    held = np.zeros(FITTED, dtype=np.bool_)
    held[1000:1080] = True
    plain = residuals()
    echoing = plain.copy()
    echoing[held] *= 30.0

    read = view_series(unread(plain, held), span, "mean", 0)
    echoed = view_series(unread(echoing, held), span, "mean", 0)

    assert np.array_equal(read, echoed, equal_nan=True)
    # Unread: the stop's hours and the day the reading settles after them.
    missing = np.flatnonzero(np.isnan(read[24:])) + 24 + span.reference_first
    assert missing.tolist() == list(range(1000, 1080 + 24))


def test_the_share_of_a_rise_kept_is_one_for_a_residual_that_takes_it_all() -> None:
    clean = np.r_[0.5, np.nan, -1.0, 2.0]
    rise = np.r_[1.0, 2.0, 3.0, 4.0]

    assert retention(clean, clean + rise, rise) == 1.0
    assert retention(clean, clean + rise / 4, rise) == pytest.approx(0.25)


def test_a_costlier_variant_is_chosen_only_ahead_by_the_margin_in_all_excerpts_but_one() -> None:
    cost = ["hour", "day", "week"]

    def even(lift: float, **apart: float) -> dict[str, float]:
        return dict.fromkeys(SIX, lift) | {f"A-{k[1:]}": v for k, v in apart.items()}

    clear = {"hour": even(0.10), "day": even(0.12), "week": even(0.40)}
    one_excerpt = {"hour": even(0.10), "week": even(0.10, e0=1.0)}
    close = {"hour": even(0.30), "day": even(0.33)}
    behind_in_one = {"hour": even(0.10), "day": even(0.30, e0=0.05)}
    behind_in_two = {"hour": even(0.10), "day": even(0.40, e0=0.05, e1=0.05)}

    assert chosen_variant(clear, cost) == "week"
    assert chosen_variant(one_excerpt, cost) == "hour"
    assert chosen_variant(close, cost) == "hour"
    assert chosen_variant(behind_in_one, cost) == "day"
    assert chosen_variant(behind_in_two, cost) == "hour"
    assert chosen_variant({v: clear[v] for v in ("day", "week")}, cost) == "week"
    # The cheapest stands first whatever the order it is handed in.
    assert chosen_variant(dict(reversed(close.items())), cost) == "hour"
    assert chosen_variant({}, cost) is None


def test_an_excerpt_where_a_variant_gives_no_lift_counts_as_not_ahead() -> None:
    cost = ["hour", "day"]
    hour = dict.fromkeys(SIX, 0.10)
    ahead = dict.fromkeys(SIX, 0.40)

    missing_one = {"hour": hour, "day": {e: v for e, v in ahead.items() if e != "A-0"}}
    missing_two = {"hour": hour, "day": ahead | {"A-0": float("nan"), "A-1": float("nan")}}

    assert chosen_variant(missing_one, cost) == "day"
    assert chosen_variant(missing_two, cost) == "hour"


def test_a_score_after_a_stop_is_set_beside_the_hours_long_after_one() -> None:
    series = np.ones(800)
    stop = np.zeros(800, dtype=np.bool_)
    stop[100:110] = True
    series[109 + 25 : 109 + 216] = 3.0

    assert stop_echo(series, stop) == 3.0
    assert np.isnan(stop_echo(series, np.zeros(800, dtype=np.bool_)))


def test_a_fitted_row_equal_to_a_siblings_fault_row_marks_its_hour() -> None:
    values = 10.0 + np.arange(6 * 8 * 2, dtype=np.float64).reshape(6 * 8, 2)
    own = excerpt(values, fitted_rows=6 * 6, event_rows=(6 * 6, 6 * 8 - 1))
    shared = values[6 * 2 + 3]
    fault_values = np.full((6 * 8, 2), 99.0)
    fault_values[40] = shared
    fault = excerpt(fault_values, fitted_rows=6 * 6, event_rows=(38, 45))

    marked = sibling_hours(own, Hours.of(own), [fault])

    assert marked.tolist() == [False, False, True, False, False, False, False, False]


def test_a_turbines_other_faults_are_its_siblings() -> None:
    own = Event("C", 1, 12, False, 0, 1)
    every = [own, Event("C", 2, 12, True, 0, 1), Event("C", 3, 12, False, 0, 1)]
    every += [Event("C", 4, 13, True, 0, 1)]

    assert [e.event for e in faults_beside(own, every)] == [2]


def test_two_quiet_excerpts_a_farm_are_chosen_those_without_a_siblings_hours_first() -> None:
    events = [Event("A", n, n, n % 3 == 0, 0, 1) for n in range(1, 10)]
    siblings = {f"A-{e.event}": np.zeros(10, dtype=np.bool_) for e in events}
    siblings["A-1"][3] = True

    picked = chosen_excerpts(events, siblings, seed=1)

    assert len(picked) == 2
    assert all(not e.anomaly for e in picked)
    assert all(e.event != 1 for e in picked)
    assert picked == chosen_excerpts(list(reversed(events)), siblings, seed=1)


def test_a_later_draw_takes_the_next_excerpts_in_the_same_order() -> None:
    events = [Event("A", n, n, n % 3 == 0, 0, 1) for n in range(1, 10)]
    siblings = {f"A-{e.event}": np.zeros(10, dtype=np.bool_) for e in events}

    first = chosen_excerpts(events, siblings, seed=1)
    later = chosen_excerpts(events, siblings, seed=1, skip=2, count=1)

    assert len(later) == 1
    assert later[0] not in first
    assert chosen_excerpts(events, siblings, seed=1, count=3) == [*first, *later]
    # Six are quiet: a draw past them takes none.
    assert chosen_excerpts(events, siblings, seed=1, skip=6, count=1) == []


def test_two_temperatures_of_one_chunk_whose_residuals_hold_the_reference() -> None:
    span = Span.of(FITTED)
    values = residuals(temperatures=74)
    # The turbine stands still a fifth of its reference: no temperature is scored then.
    values[span.reference_first : span.reference_first + 1500] = np.nan
    values[span.reference_first + 1500 : span.reference_first + 2500, 5] = np.nan

    chosen = chosen_temperatures(values, span, 7, "C-1", seed=1)

    assert len(chosen) == 2
    assert 5 not in chosen
    assert (chosen[0] < 25) == (chosen[1] < 25)


def test_a_form_reads_the_trees_hours_but_those_whose_input_holds_a_stop() -> None:
    stop = np.zeros(FITTED, dtype=np.bool_)
    stop[2000:2010] = True
    read = laid(stop)

    # The stop's ten hours, the 24 after them and the day the reading settles then, of the
    # hours of the fitted year the trees read settled.
    hours = FITTED - REFERENCE_FIRST - 24
    assert reach_named("reference-168") == reach_named("reference-720") == 24
    assert read.read_share(24) == pytest.approx(1 - (10 + 24 + 24) / hours)
    assert read.read_share(71) < read.read_share(24)
    assert laid().read_share(24) == 1.0


def test_the_rises_end_where_the_most_of_the_longest_ones_hours_are_read() -> None:
    plain = laid()
    stop = np.zeros(FITTED, dtype=np.bool_)
    # Stops through the last three months before the clearance: the latest ends read little.
    stop[FITTED - CLEARANCE - 90 * 24 : FITTED - CLEARANCE : 30] = True
    stopped = laid(stop)

    kept = plain.placed(plain.held(71))
    moved = stopped.placed(stopped.held(71))

    # With no stop every end reads alike, and the latest is taken.
    assert kept.span == Span.of(FITTED)
    assert moved.span.last <= FITTED - 1 - CLEARANCE - 90 * 24
    assert (Span.of(FITTED).last - moved.span.last) % HOURS_PER_WEEK == 0
    assert moved.span.reference_last + 1 - moved.span.reference_first >= LEAST_REFERENCE


def test_a_reference_of_so_many_days_ends_where_the_longest_rise_begins() -> None:
    span = Span.of(FITTED, reference_days=90)

    assert span.last == Span.of(FITTED).last
    assert span.reference_hours == 90 * 24
    # No reference begins before the first hour a reference may hold.
    assert Span.of(FITTED, reference_days=400).reference_first == REFERENCE_FIRST
    stop = np.zeros(FITTED, dtype=np.bool_)
    stop[FITTED - CLEARANCE - 90 * 24 : FITTED - CLEARANCE : 30] = True
    short = replace(laid(stop), reference_days=90)
    moved = short.placed(short.held(24))
    assert moved.span.reference_hours == 90 * 24
    assert moved.span.last < span.last


def test_a_name_that_is_no_forms_has_no_reach() -> None:
    with pytest.raises(ValueError, match="names no reference form"):
        reach_named("weeek")


def test_a_rise_is_added_whole_to_a_residual_and_a_copy_of_the_hour_before_keeps_its_growth() -> (
    None
):
    clean = residuals()[:400]
    ramp = Ramp(temperature=2, first=100, last=199, amplitude=50.0)

    risen = with_rise(clean, ramp)
    copied = with_rise(clean, ramp, copied=True)

    assert np.allclose((risen - clean)[:, 2], ramp.over(400))
    assert np.array_equal(np.delete(risen, 2, axis=1), np.delete(clean, 2, axis=1))
    # The copy is handed the rise's last hour: it keeps the half degree an hour grows by, and
    # in the hour after the rise ends reads the whole of it the other way.
    assert np.allclose((copied - clean)[100:200, 2], 0.5)
    assert (copied - clean)[200, 2] == pytest.approx(-50.0)
    assert np.allclose(np.delete(copied - clean, np.arange(100, 201), axis=0), 0.0)


SHORT, LONG = Reference(168), Reference(720)
FORM, OTHER = "chronos2_reference-168", "chronos2_reference-720"
RIDGE = "ridge_168"


def truth_rows(
    lift: float,
    retention_kept: float = 1.0,
    *,
    detectors: tuple[str, ...] = (TREES, FORM),
    beside: float | None = 0.2,
    trees: float | None = None,
    excerpts: int = 2,
) -> list[dict[str, object]]:
    """Each form lifted by a rise in proportion to its size; the ridge and the trees by theirs."""
    lift_of = {RIDGE: beside or 0.0, TREES: lift if trees is None else trees}
    rows: list[dict[str, object]] = []
    for detector in (*detectors, RIDGE) if beside is not None else detectors:
        for excerpt_name in [f"A-{n + 1}" for n in range(excerpts)]:
            for days in DAYS:
                for view in (TEMPERATURE, "max", "mean", COMMON):
                    if detector == RIDGE and view != COMMON:
                        continue
                    common = {
                        "detector": detector,
                        "excerpt": excerpt_name,
                        "temperature": 3,
                        "days": days,
                    }
                    rows.append(common | {"amplitude_sd": 0.0, "view": view, "statistic": 0.5})
                    for size in (2.0, 4.0, 8.0):
                        risen: dict[str, object] = common | {
                            "amplitude_sd": size,
                            "view": view,
                            "statistic": 0.5 + lift_of.get(detector, lift) * size / 8.0,
                        }
                        if view != COMMON and detector == TREES:
                            risen |= {"retention": retention_kept}
                        rows.append(risen)
    return rows


def judged_alone(
    rows: list[dict[str, object]], *, read: float = 1.0, echo: float = 0.02
) -> tuple[list[dict[str, object]], dict[tuple[str, str], float], dict[str, dict[str, float]]]:
    return judged(
        rows,
        [{"ratio": 1.1}, {"ratio": 0.9}],
        {TREES: [1.0], FORM: [read]},
        {TREES: [0.0], FORM: [echo]},
        {FORM: SHORT},
        [RIDGE],
    )


def checked(
    rows: list[dict[str, object]], *, read: float = 1.0, echo: float = 0.02
) -> list[dict[str, object]]:
    return judged_alone(rows, read=read, echo=echo)[0]


def failed(checks: list[dict[str, object]]) -> dict[str, object]:
    return {str(c["check"]): c["kind"] for c in checks if not c["passed"]}


def test_a_test_that_holds_and_a_form_that_reads_the_rises_and_leads_the_ridge_pass() -> None:
    checks, lifts, by_excerpt = judged_alone(truth_rows(0.48))

    assert failed(checks) == {}
    assert {c["kind"] for c in checks} == {"test", "layout", "floor", "note"}
    mean = 0.48 * (2 + 4 + 8) / 3 / 8
    assert lifts[(TREES, TEMPERATURE)] == pytest.approx(mean)
    assert lifts[(FORM, f"{COMMON}:size 4")] == pytest.approx(0.24)
    assert by_excerpt[FORM] == {"A-1": pytest.approx(mean), "A-2": pytest.approx(mean)}
    assert by_excerpt[RIDGE]["A-1"] == pytest.approx(0.2 * (2 + 4 + 8) / 3 / 8)


def test_a_form_that_reads_too_little_is_not_laid_soundly() -> None:
    checks = checked(truth_rows(0.48), read=0.4, echo=0.6)

    assert failed(checks) == {
        "P2 the hours read beside the trees'": "layout",
        "P7a a stop's echo beyond the trees'": "note",
    }
    # Trees that do not keep a rise whole void the test: their residual is theirs and the rise.
    assert failed(checked(truth_rows(0.48, 0.9))) == {"P1 trees keep the whole rise": "test"}


@pytest.mark.parametrize(("apart", "sound"), [(0.35, True), (0.36, False)])
def test_a_form_whose_spans_without_a_rise_read_apart_from_the_trees_is_not_laid_soundly(
    apart: float, sound: bool
) -> None:
    rows = truth_rows(0.48)
    for row in rows:
        # The year's hours answered worse than the hours after it: every span reads lower. Of
        # two excerpts, half over the root of two is allowed.
        if row["detector"] == FORM and row["view"] == COMMON:
            row["statistic"] = float(str(row["statistic"])) - apart

    missed = {} if sound else {"P8 the spans without a rise read as the trees' do": "layout"}
    assert failed(checked(rows)) == missed


def test_a_forms_spans_are_set_beside_the_trees_on_the_cells_both_answer() -> None:
    rows = truth_rows(0.48, excerpts=8)
    for row in rows:
        # The trees' own hours read their spans without a rise higher than the common cells do.
        if row["detector"] == TREES and row["view"] == TEMPERATURE:
            row["statistic"] = float(str(row["statistic"])) + 0.2

    assert failed(checked(rows)) == {}


def test_a_form_too_many_of_whose_spans_read_beyond_every_block_is_not_laid_soundly() -> None:
    rows = truth_rows(0.48)
    nulls = [
        r
        for r in rows
        if r["detector"] == FORM and r["view"] == TEMPERATURE and r["amplitude_sd"] == 0.0
    ]
    # Two of six spans beyond every block of the year, the others lower: chance on average.
    for row in nulls[:2]:
        row["statistic"] = 1.0
    for row in nulls[2:]:
        row["statistic"] = 0.25

    assert failed(checked(rows)) == {
        "P3 few spans without a rise read beyond every block": "layout"
    }


def test_trees_that_do_not_read_a_larger_rise_higher_void_the_test() -> None:
    checks = checked(truth_rows(0.0))

    voided = [c for c in checks if c["kind"] == "test" and not c["passed"]]
    assert {c["check"] for c in voided} == {
        "P4 the trees read a larger rise higher",
        "P4 the trees read the middle rise above chance",
    }


def test_a_form_that_gives_too_few_rises_a_statistic_is_not_laid_soundly() -> None:
    def given(missing: int) -> bool:
        rows = truth_rows(0.48)
        risen = [
            r
            for r in rows
            if r["detector"] == FORM and r["view"] == TEMPERATURE and r["amplitude_sd"] != 0.0
        ]
        for row in risen[:missing]:
            row["statistic"] = None
        (check,) = [c for c in checked(rows) if c["check"] == "P2 the rises given a statistic"]
        return bool(check["passed"])

    assert given(9) is True
    assert given(10) is False


@pytest.mark.parametrize(
    ("lift", "beside", "missed"),
    [
        # The middle size lifted by under 0.2: no yardstick, whatever it leads.
        (0.38, 0.0, {"F1 the middle rise is lifted"}),
        # As far as the ridge on the same stretch, or under 0.05 ahead of it.
        (
            0.48,
            0.48,
            {"F2 the lead over the ridge on its stretch", "F2 the excerpts it leads the ridge in"},
        ),
        (0.48, 0.40, {"F2 the lead over the ridge on its stretch"}),
        (0.48, 0.38, set()),
    ],
)
def test_the_floor_is_the_rises_read_as_a_yardstick_must_and_a_lead_over_the_ridge(
    lift: float, beside: float, missed: set[str]
) -> None:
    checks = checked(truth_rows(lift, beside=beside, trees=0.48))

    assert set(failed(checks)) == missed
    assert set(failed(checks).values()) <= {"floor"}


def test_a_form_that_reads_a_larger_rise_lower_or_leads_in_too_few_excerpts_misses() -> None:
    def largest_read(statistic: float) -> set[str]:
        rows = truth_rows(0.48)
        for row in rows:
            if row["detector"] == FORM and row["view"] == COMMON and row["amplitude_sd"] == 8.0:
                row["statistic"] = statistic
        return set(failed(checked(rows)))

    # Two sizes read alike stand, as two read beyond every block of the year would; a larger
    # one read lower does not.
    assert largest_read(0.5 + 0.24) == set()
    assert largest_read(0.5 + 0.20) == {"F1 a larger rise reads higher"}
    # Every size read alike, however high: nothing rises with the rise.
    alike = truth_rows(0.48)
    for row in alike:
        if row["detector"] == FORM and row["view"] == COMMON and row["amplitude_sd"] != 0.0:
            row["statistic"] = 0.5 + 0.48
    assert set(failed(checked(alike))) == {"F1 a larger rise reads higher"}

    behind = truth_rows(0.48)
    for row in behind:
        if row["detector"] == RIDGE and row["excerpt"] == "A-2" and row["amplitude_sd"] != 0.0:
            row["statistic"] = float(str(row["statistic"])) + 0.2
    # Ahead by far in one excerpt of two, which is all but one; behind in the other of three.
    assert set(failed(checked(behind))) == set()
    third = [r | {"excerpt": "A-3"} for r in behind if r["excerpt"] == "A-2"]
    assert set(failed(checked(behind + third))) == {
        "F2 the lead over the ridge on its stretch",
        "F2 the excerpts it leads the ridge in",
    }


def test_the_forms_are_set_beside_one_another_on_the_rises_every_one_reads() -> None:
    detectors = (TREES, FORM, OTHER)
    rows = truth_rows(0.48, detectors=detectors)
    # On A-2 the costlier form reads only the largest rises; on them every detector is lifted
    # alike, so the lifts by excerpt must agree, whatever the others read beside. A rise the
    # ridge does not read is still read: a control takes no rise from the forms.
    for row in rows:
        size = float(str(row["amplitude_sd"]))
        costlier = row["detector"] == OTHER and row["excerpt"] == "A-2" and row["view"] == COMMON
        if costlier and size in (2.0, 4.0):
            row["statistic"] = None
        if row["excerpt"] == "A-1" and row["detector"] == RIDGE and size == 8.0:
            row["statistic"] = None

    _, _, by_excerpt = judged(
        rows,
        [{"ratio": 1.0}],
        {d: [1.0] for d in detectors},
        {d: [0.0] for d in detectors},
        {FORM: SHORT, OTHER: LONG},
        [RIDGE],
    )

    assert by_excerpt[FORM]["A-1"] == pytest.approx(0.48 * (2 + 4 + 8) / 3 / 8)
    for detector in detectors:
        assert by_excerpt[detector]["A-2"] == pytest.approx(0.48)
    assert by_excerpt[RIDGE]["A-1"] == pytest.approx(0.2 * (2 + 4) / 2 / 8)


def test_a_rise_is_not_moved_back_past_the_least_reference() -> None:
    stop = np.zeros(FITTED, dtype=np.bool_)
    # Stops through the later half of the year: only ends that leave too short a reference
    # would be read, and none of them is taken.
    stop[4000::30] = True
    stopped = laid(stop)

    moved = stopped.placed(stopped.held(71))

    assert moved.span == Span.of(FITTED)


def test_an_excerpt_with_no_rise_every_detector_reads_stands_and_counts_against_the_costlier() -> (
    None
):
    detectors = (TREES, FORM, OTHER)
    rows = truth_rows(0.2, detectors=detectors, beside=None)
    for row in rows:
        if row["detector"] == OTHER:
            if row["excerpt"] == "A-2" and row["view"] == COMMON:
                row["statistic"] = None
            elif float(str(row["amplitude_sd"])) > 0.0:
                row["statistic"] = float(str(row["statistic"])) + 0.3

    _, _, by_excerpt = judged(
        rows,
        [{"ratio": 1.0}],
        {d: [1.0] for d in detectors},
        {d: [0.0] for d in detectors},
        {FORM: SHORT, OTHER: LONG},
    )

    # The costlier form leads by far where it reads, and reads nothing of the other excerpt:
    # of two excerpts it is ahead in one, which is all but one; of three it would not be.
    for detector in detectors:
        assert sorted(by_excerpt[detector]) == ["A-1", "A-2"]
        assert np.isnan(by_excerpt[detector]["A-2"])
    lifts = {form.name: by_excerpt[detector] for detector, form in ((FORM, SHORT), (OTHER, LONG))}
    cost = [SHORT.name, LONG.name]
    assert chosen_variant(lifts, cost) == LONG.name
    third = {name: lift | {"A-3": float("nan")} for name, lift in lifts.items()}
    assert chosen_variant(third, cost) == SHORT.name


def test_the_common_cells_are_those_every_detector_answers_off_the_hours_held() -> None:
    trees, forecaster = np.zeros((6, 2)), np.zeros((6, 2))
    trees[1, 0] = np.nan
    forecaster[2, 1] = np.nan
    held = np.array([False, False, False, True, False, False])

    cells = common_cells({"trees": trees, "forecaster": forecaster}, held)

    assert cells.tolist() == [
        [True, True],
        [False, True],
        [True, False],
        [False, False],
        [True, True],
        [True, True],
    ]


def test_a_stretch_alone_answers_a_segment_with_its_median_and_a_ridge_on_it() -> None:
    hours, frame, span = 2000, Frame(1200, 400), Span(last=1599, reference_first=600)
    draws = np.random.default_rng(3)
    features = draws.standard_normal((hours, 2))
    targets = np.column_stack([5.0 + 2.0 * features[:, 0], np.full(hours, 7.0)])
    targets[:, 0] += 0.01 * draws.standard_normal(hours)
    targets[700:800, 1] = np.nan
    features[1300] = np.nan

    median, ridge = stretch_answers(features, targets, frame, 100, span)

    # The segment from hour 400 holds the reference's first hours and reads the 100 hours that
    # end a week before it; the hours after the year read those that end a week before it ends.
    assert np.allclose(median[400:800, 1], 7.0)
    assert median[1200, 0] == pytest.approx(np.median(targets[932:1032, 0]))
    answered = np.isfinite(ridge[1200:1600, 0])
    missed = np.abs(ridge[1200:1600, 0] - targets[1200:1600, 0])[answered]
    # The ridge reads the line the first temperature follows; past the stretch's range it holds.
    assert answered.sum() == 399
    assert np.median(missed) < 0.02
    assert np.isnan(ridge[1300]).all()
    assert np.isfinite(median[1300]).all()
    assert np.isnan(median[:400]).all()
    assert np.isnan(median[1600:]).all()
    # The segment from hour 800 reads the hours 532 to 631 and the next 932 to 1031: a
    # temperature missing in the stretch of the second through hours 700 to 799 is known there.
    assert np.isfinite(median[800:1200, 1]).all()


def test_a_temperature_known_in_under_half_a_stretch_is_answered_by_neither() -> None:
    hours, frame, span = 2000, Frame(1200, 400), Span(last=1599, reference_first=600)
    features = np.random.default_rng(3).standard_normal((hours, 2))
    targets = np.full((hours, 1), 7.0)
    targets[932:983] = np.nan

    median, ridge = stretch_answers(features, targets, frame, 100, span)

    assert np.isnan(median[1200:1600]).all()
    assert np.isnan(ridge[1200:1600]).all()
    assert np.isfinite(median[800:1200]).all()


COMMIT = "c" * 40
YEAR, SCORED = 4000, 100
TEMPERATURES, CONDITIONS = 3, 3
SMALL = Reference(48)


def shaped(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
    """A forecaster standing in that knows how a temperature bends with the first condition.

    Each temperature's level over its stretch, less the bend there, and the bend of the hour.
    """
    out = []
    for handed in batch:
        (first, *_) = handed["past_covariates"].values()
        (now, *_) = handed["future_covariates"].values()
        known = np.isfinite(handed["target"]).all(axis=0)
        level = np.mean(handed["target"][:, known], axis=1) - np.mean(bend(first[known]))
        out.append(np.repeat((level + bend(now[-1]))[:, None, None], horizon, axis=2))
    return [answer.astype(np.float32) for answer in out]


def level(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
    """A forecaster standing in that reads no condition: each temperature's mean as handed."""
    return [
        np.repeat(np.nanmean(handed["target"], axis=1)[:, None, None], horizon, axis=2).astype(
            np.float32
        )
        for handed in batch
    ]


def bend(condition: NDArray[np.float64]) -> NDArray[np.float64]:
    """How far a temperature lies above its level at a condition: no line follows it."""
    bent: NDArray[np.float64] = 3.0 * np.abs(condition - 10.0)
    return bent


def trees_files(directory: Path, label: str, seed: int) -> None:
    """An excerpt's hours and the trees' answers of them, a stop of six hours every 300."""
    draws = np.random.default_rng(seed)
    hours = YEAR + SCORED
    stop = (np.arange(hours) % 300) < 6
    conditions = np.column_stack(
        [draws.uniform(8.0, 12.0, hours), np.full(hours, 10.0), np.full(hours, 10.0)]
    )
    shape = 50.0 + bend(conditions[:, 0])[:, None]
    temperatures = shape + 0.3 * draws.standard_normal((hours, TEMPERATURES))
    conditions[stop] = 0.0
    # A stopped hour is no whole hour of normal operation: every row's mean reads it cooling.
    context = np.concatenate([np.where(stop[:, None], 20.0, temperatures), conditions], axis=1)
    # One hour of the reference whose rows hold no temperature, though the hour after is scored.
    context[1450, :TEMPERATURES] = np.nan
    targets = np.where(stop[:, None], np.nan, temperatures)
    np.savez_compressed(
        directory / f"hourly-{label}.npz",
        context=context,
        targets=targets,
        features=conditions,
        conditions=np.asarray([f"c{i}" for i in range(CONDITIONS)]),
        fitted=YEAR,
    )
    fleet = shape + 0.3 * draws.standard_normal((hours, TEMPERATURES))
    np.savez_compressed(directory / f"answers-{label}.npz", fleet=fleet)


def laid_and_answered(
    directory: Path, model: Any, source: tuple[str, bool] = (COMMIT, False)
) -> tuple[Path, Path, Path, list[dict[str, str]]]:
    """An excerpt's files, its plan and a reference form's answers of it by a model standing in."""
    trees, plan, chronos = (directory / name for name in ("trees", "plan", "chronos"))
    for made in (trees, chronos):
        made.mkdir()
    # A seed whose few spans without a rise read as chance, as the test's own checks ask.
    trees_files(trees, "A-1", seed=SEED)
    siblings: dict[str, Any] = {"A-1": np.zeros(YEAR + SCORED, dtype=np.bool_)}
    np.savez_compressed(trees / "siblings.npz", **siblings)
    # A shorter reference than a reading's, so the year laid here can be short.
    write_plan(trees, ["A-1"], siblings, 1, plan, [SMALL.name], reference_days=75)
    with (plan / "ramps.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    write_rises(rows, trees, chronos, SMALL, model, 0, source=source)
    return trees, plan, chronos, rows


SEED = 2


def test_a_plan_a_forms_answers_and_their_reading_choose_the_form_that_passes_the_floor(
    tmp_path: Path,
) -> None:
    trees, plan, chronos, rows = laid_and_answered(tmp_path, shaped)
    out = tmp_path / "out"

    assert (plan / "coverage.csv").read_text().splitlines()[1].startswith("reference-48,0.9")
    read = gathered(trees, plan, chronos, COMMIT, False, [SMALL.name])
    chosen = concluded(read, out, trial=False)

    def kept(name: str) -> list[dict[str, str]]:
        with (out / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    form = f"chronos2_{SMALL.name}"
    controls = [COPY, "median_48", "ridge_48"]
    assert read.controls == controls
    # The trees and the form in four views, the controls on the common cells alone: two
    # temperatures, three lengths, and a span without a rise beside its three sizes.
    assert len(read.truth) == len(kept("known-truth.csv")) == (2 * 4 + 3) * 2 * 3 * 4
    assert {"statistic", "retention"} <= set(kept("known-truth.csv")[0])
    assert all(c["passed"] == "True" for c in kept("checks.csv") if c["kind"] != "note")
    assert {r["detector"] for r in kept("errors.csv")} == {TREES, form, *controls}
    assert chosen == SMALL.name
    assert kept("chosen.csv") == [{"chosen": SMALL.name, "left_in": SMALL.name}]
    by_excerpt = {
        r["detector"]: float(r["lift"]) for r in kept("lifts.csv") if r["view"] == f"{COMMON}:A-1"
    }
    assert list(by_excerpt) == [TREES, form, *controls]
    # The form reads the bend no line follows, so it is lifted as the trees are and the ridge
    # and the median are not; the copy of the hour before follows the rise and reads none.
    assert by_excerpt[form] > by_excerpt["ridge_48"] + 0.05
    assert by_excerpt[form] > by_excerpt["median_48"] + 0.05
    assert abs(by_excerpt[COPY]) < 0.1
    # A form's own hours are those no stop reaches for a day, which are the cells it shares
    # with the trees: its own view and the common one read alike, the trees' do not.
    for with_a_rise in (False, True):
        own, common = (
            {
                d: [
                    r["statistic"]
                    for r in kept("known-truth.csv")
                    if r["detector"] == d
                    and r["view"] == view
                    and (float(r["amplitude_sd"]) > 0.0) == with_a_rise
                ]
                for d in (TREES, form)
            }
            for view in (TEMPERATURE, COMMON)
        )
        assert own[form] == common[form]
        assert len(own[TREES]) == len(common[TREES])
        assert own[TREES] != common[TREES]
    # An error is taken on the cells the trees and the form answer off the stops a day reaches.
    laid = Laid.read(trees, "A-1", np.zeros(YEAR + SCORED, dtype=np.bool_))
    span = Span(last=int(rows[0]["last"]), reference_first=int(rows[0]["reference_first"]))
    off_stops = ~laid.held(24)[span.reference_first : span.reference_last + 1]
    assert {int(r["hours"]) for r in kept("errors.csv") if r["detector"] != COPY} == {
        int(off_stops.sum())
    }
    # The copy reads every row's mean of the hour before, missing once here: a cell fewer, and
    # none taken from the others, since a control is no part of the cells.
    assert {int(r["hours"]) for r in kept("errors.csv") if r["detector"] == COPY} == {
        int(off_stops.sum()) - 1
    }
    errors = {
        d: np.mean([float(r["ratio"]) for r in kept("errors.csv") if r["detector"] == d])
        for d in (form, "ridge_48", "median_48")
    }
    assert errors[form] < 1.5 < errors["ridge_48"]
    # A rise half grown where the year ends lies in the stretch: the form keeps less of it
    # than the trees, which keep it whole.
    early = kept("early.csv")
    assert [(r["detector"], r["temperature"]) for r in early] == [
        (d, row["temperature"])
        for row in early_rows(rows)
        for d in (TREES, form, "median_48", "ridge_48")
    ]
    assert all(float(r["retention"]) == pytest.approx(1.0) for r in early if r["detector"] == TREES)
    # The form, the median and the ridge all take their level from a stretch a quarter of the
    # way up the rise, and keep the rest of it.
    for detector in (form, "median_48", "ridge_48"):
        kept_shares = [float(r["retention"]) for r in early if r["detector"] == detector]
        assert all(0.5 < share < 0.9 for share in kept_shares), (detector, kept_shares)
    # The 15 days after the year are read against the year, with the rise and without: not
    # the plan's 15 days, which end where its rises do, and higher with the rise for the trees.
    plan_nulls = {
        r["statistic"]
        for r in kept("known-truth.csv")
        if r["detector"] == TREES and r["view"] == COMMON and r["days"] == "15"
    }
    for row in early:
        if row["detector"] == TREES:
            assert float(row["statistic"]) > float(row["without"])
            assert row["without"] not in plan_nulls

    # A trial sees the checks alone, and nothing that chooses.
    assert concluded(read, tmp_path / "trial", trial=True) is None
    assert [p.name for p in (tmp_path / "trial").iterdir()] == ["trial-checks.csv"]
    with (tmp_path / "trial" / "trial-checks.csv").open(newline="") as handle:
        assert "floor" not in {row["kind"] for row in csv.DictReader(handle)}


def test_a_form_that_reads_no_more_than_the_ridge_on_its_stretch_is_not_chosen(
    tmp_path: Path,
) -> None:
    trees, plan, chronos, _ = laid_and_answered(tmp_path, level)
    out = tmp_path / "out"

    read = gathered(trees, plan, chronos, COMMIT, False, [SMALL.name])
    chosen = concluded(read, out, trial=False)

    assert chosen is None
    assert (out / "chosen.csv").read_text().splitlines() == ["chosen,left_in", "none,"]
    with (out / "checks.csv").open(newline="") as handle:
        missed = {r["check"] for r in csv.DictReader(handle) if r["passed"] == "False"}
    assert "F2 the lead over the ridge on its stretch" in missed
    assert (out / "known-truth.csv").exists()


def test_a_form_not_laid_soundly_stops_the_reading_before_anything_chooses(tmp_path: Path) -> None:
    rows = truth_rows(0.48)
    for row in rows:
        if row["detector"] == FORM and row["view"] == COMMON:
            row["statistic"] = float(str(row["statistic"])) - 0.4
    median = [r | {"detector": "median_168"} for r in truth_rows(0.1) if r["detector"] == FORM]
    read = Gathered(
        forms={FORM: SHORT},
        controls=[RIDGE, "median_168"],
        truth=rows + [r for r in median if r["view"] == COMMON],
        errors=[{"ratio": 1.0}],
        early=[],
        coverage={TREES: [1.0], FORM: [1.0]},
        echo={TREES: [0.0], FORM: [0.0]},
    )

    with pytest.raises(SystemExit, match=r"a form is not laid soundly: P8 .* \(chronos2_ref"):
        concluded(read, tmp_path, trial=False)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["checks.csv"]
    with (tmp_path / "checks.csv").open(newline="") as handle:
        assert {row["kind"] for row in csv.DictReader(handle)} == {"test", "layout", "note"}

    # A screen on a few excerpts reports the layout and sets the form beside its controls.
    assert concluded(read, tmp_path / "screen", trial=False, screen=True) is None
    assert not (tmp_path / "screen" / "chosen.csv").exists()
    with (tmp_path / "screen" / "screen.csv").open(newline="") as handle:
        (row,) = csv.DictReader(handle)
    lift = 0.48 * (2 + 4 + 8) / 3 / 8
    assert row == {
        "form": "reference-168",
        "tokens": "14",
        "lift": f"{lift:.2f}",
        "ridge": f"{0.2 * (2 + 4 + 8) / 3 / 8:.4f}",
        "median": f"{0.1 * (2 + 4 + 8) / 3 / 8:.4f}",
        "trees": f"{lift:.2f}",
    }


def two_forms(longer_ahead: float, *, trees: float = 0.48, ridge_ahead: float = 0.0) -> Gathered:
    """Two forms that pass the floor, the longer stretch lifted further by ``longer_ahead``.

    ``ridge_ahead`` lifts the ridge on the week's stretch further in one excerpt.
    """
    detectors = (TREES, FORM, OTHER)
    rows = truth_rows(0.48, detectors=detectors, trees=trees)
    for row in rows:
        if row["amplitude_sd"] == 0.0:
            continue
        if row["detector"] == OTHER:
            row["statistic"] = float(str(row["statistic"])) + longer_ahead
        if row["detector"] == RIDGE and row["excerpt"] == "A-2":
            row["statistic"] = float(str(row["statistic"])) + ridge_ahead
    beside = [r | {"detector": "ridge_720"} for r in rows if r["detector"] == RIDGE]
    for name, lift in (("median_168", 0.1), ("median_720", 0.1)):
        beside += [
            r | {"detector": name}
            for r in truth_rows(lift, beside=None)
            if r["detector"] == FORM and r["view"] == COMMON
        ]
    return Gathered(
        forms={OTHER: LONG, FORM: SHORT},
        controls=[RIDGE, "ridge_720", "median_168", "median_720"],
        truth=rows + beside,
        errors=[{"ratio": 1.0}],
        early=[],
        coverage={d: [1.0] for d in detectors},
        echo={d: [0.0] for d in detectors},
    )


@pytest.mark.parametrize(
    ("longer_ahead", "chosen"), [(0.04, "reference-168"), (0.06, "reference-720")]
)
def test_of_two_forms_that_pass_the_shorter_stretch_is_chosen_unless_the_longer_leads(
    tmp_path: Path, longer_ahead: float, chosen: str
) -> None:
    assert concluded(two_forms(longer_ahead), tmp_path, trial=False) == chosen
    assert (tmp_path / "chosen.csv").read_text().splitlines()[1] == (
        f"{chosen},reference-720 reference-168"
    )


def test_a_screen_sets_each_form_beside_its_controls_and_stops_only_on_the_tests_own_checks(
    tmp_path: Path,
) -> None:
    read = two_forms(0.06, ridge_ahead=0.2)

    assert concluded(read, tmp_path, trial=False, screen=True) is None

    with (tmp_path / "screen.csv").open(newline="") as handle:
        screen = {row["form"]: row for row in csv.DictReader(handle)}
    lift = 0.48 * (2 + 4 + 8) / 3 / 8
    assert list(screen) == ["reference-720", "reference-168"]
    assert screen["reference-168"] == {
        "form": "reference-168",
        "tokens": "14",
        "lift": f"{lift:.2f}",
        "ridge": f"{0.2 * (2 + 4 + 8) / 3 / 8 + 0.1:.4f}",
        "median": f"{0.1 * (2 + 4 + 8) / 3 / 8:.4f}",
        "trees": f"{lift:.2f}",
    }
    assert screen["reference-720"]["lift"] == f"{lift + 0.06:.2f}"
    assert screen["reference-720"]["tokens"] == "49"
    assert not (tmp_path / "chosen.csv").exists()
    # Trees that read no rise void a screen as they void the test.
    with pytest.raises(SystemExit, match="the test does not hold"):
        concluded(two_forms(0.06, trees=0.0), tmp_path / "void", trial=False, screen=True)


def test_a_reading_that_chooses_refuses_the_answers_of_another_commit_and_a_trial_does_not(
    tmp_path: Path,
) -> None:
    trees, plan, chronos, _ = laid_and_answered(tmp_path, shaped, source=("d" * 40, True))
    arguments = ["read", "--trees", str(trees), "--chronos", str(chronos), "--plan", str(plan)]
    arguments += ["--out", str(tmp_path / "read"), "--forms", SMALL.name]

    with pytest.raises(SystemExit, match="ran at ddddddddd, not ccccccccc"):
        main([*arguments, "--commit", COMMIT])
    main([*arguments, "--trial"])

    assert (tmp_path / "read" / "trial-checks.csv").exists()
    assert not (tmp_path / "read" / "chosen.csv").exists()


@pytest.mark.parametrize(
    "flags",
    [[], ["--commit", ""], ["--commit", "c" * 40, "--trial"], ["--trial", "--screen"]],
)
def test_a_reading_names_the_declarations_commit_or_is_a_trial_and_a_trial_screens_nothing(
    tmp_path: Path, flags: list[str]
) -> None:
    directory = str(tmp_path)
    paths = ["--trees", directory, "--chronos", directory, "--plan", directory, "--out", directory]

    with pytest.raises(SystemExit) as stopped:
        main(["read", *paths, "--forms", SMALL.name, *flags])

    assert stopped.value.code == 2
    assert not list(tmp_path.iterdir())


def test_a_planned_rise_that_begins_before_the_year_ends_is_refused(tmp_path: Path) -> None:
    trees, plan, chronos, rows = laid_and_answered(tmp_path, shaped)
    moved = [row | {"first": str(int(row["first"]) - 800)} for row in rows]
    with (plan / "ramps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(moved[0]))
        writer.writeheader()
        writer.writerows(moved)

    with pytest.raises(ValueError, match="before the year ends"):
        gathered(trees, plan, chronos, COMMIT, False, [SMALL.name])
