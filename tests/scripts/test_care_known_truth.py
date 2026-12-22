"""The known truth for a model of normal behaviour: slow rises a detector must find."""

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scripts import care_known_truth
from scripts.care_chronos2_answers import Input, Ramp, write_rises
from scripts.care_detection_reading import Reading
from scripts.care_excerpts import Event, Hours
from scripts.care_known_truth import (
    CLEARANCE,
    COMMON,
    DAYS,
    HOURS_PER_WEEK,
    LEAST_REFERENCE,
    REFERENCE_FIRST,
    TEMPERATURE,
    TREES,
    Laid,
    Span,
    admitted_variants,
    chosen_excerpts,
    chosen_temperatures,
    chosen_variant,
    common_cells,
    concluded,
    faults_beside,
    gathered,
    judged,
    main,
    retention,
    rise_statistic,
    sibling_hours,
    stop_echo,
    unread,
    view_series,
    write_plan,
)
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

    assert chosen_variant(clear, cost, cost) == "week"
    assert chosen_variant(one_excerpt, cost, ["hour", "week"]) == "hour"
    assert chosen_variant(close, cost, ["hour", "day"]) == "hour"
    assert chosen_variant(behind_in_one, cost, ["hour", "day"]) == "day"
    assert chosen_variant(behind_in_two, cost, ["hour", "day"]) == "hour"
    assert chosen_variant(clear, cost, ["day", "week"]) == "week"
    assert chosen_variant(clear, cost, []) is None


def test_an_excerpt_where_a_variant_gives_no_lift_counts_as_not_ahead() -> None:
    cost = ["hour", "day"]
    hour = dict.fromkeys(SIX, 0.10)
    ahead = dict.fromkeys(SIX, 0.40)

    missing_one = {"hour": hour, "day": {e: v for e, v in ahead.items() if e != "A-0"}}
    missing_two = {"hour": hour, "day": ahead | {"A-0": float("nan"), "A-1": float("nan")}}

    assert chosen_variant(missing_one, cost, cost) == "day"
    assert chosen_variant(missing_two, cost, cost) == "hour"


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


def test_a_variant_reads_the_trees_hours_but_those_whose_input_holds_a_stop() -> None:
    stop = np.zeros(FITTED, dtype=np.bool_)
    stop[2000:2010] = True
    read = laid(stop)

    # The stop's ten hours, the 47 after them and the day the reading settles then, of the
    # hours of the fitted year the trees read settled.
    hours = FITTED - REFERENCE_FIRST - 24
    assert read.read_share("hour") == pytest.approx(1 - (10 + 47 + 24) / hours)
    assert read.read_share("week") < read.read_share("day") < read.read_share("hour")
    assert laid().read_share("week") == 1.0


def test_the_rises_end_where_the_most_of_the_longest_ones_hours_are_read() -> None:
    plain = laid()
    stop = np.zeros(FITTED, dtype=np.bool_)
    # Stops through the last three months before the clearance: the latest ends read little.
    stop[FITTED - CLEARANCE - 90 * 24 : FITTED - CLEARANCE : 30] = True
    stopped = laid(stop)

    kept = plain.placed(plain.held("day"))
    moved = stopped.placed(stopped.held("day"))

    # With no stop every end reads alike, and the latest is taken.
    assert kept.span == Span.of(FITTED)
    assert moved.span.last <= FITTED - 1 - CLEARANCE - 90 * 24
    assert (Span.of(FITTED).last - moved.span.last) % HOURS_PER_WEEK == 0
    assert moved.span.reference_last + 1 - moved.span.reference_first >= LEAST_REFERENCE


def test_the_variants_left_in_are_read_from_the_coverage(tmp_path: Path) -> None:
    (tmp_path / "coverage.csv").write_text(
        "variant,read,admitted\nhour,0.85,True\nday,0.76,True\nweek,0.44,False\n"
    )

    assert admitted_variants(tmp_path) == ["hour", "day"]


def truth_rows(
    lift: float, retention_kept: float, *, detectors: tuple[str, ...] = (TREES, "chronos2_hour")
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for detector in detectors:
        for excerpt_name in ("A-1", "A-2"):
            for days in DAYS:
                for view in (TEMPERATURE, "max", "mean", COMMON):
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
                            "statistic": 0.5 + lift * size / 8.0,
                        }
                        if view != COMMON:
                            risen |= {
                                "retention": 1.0 if detector == TREES else retention_kept,
                                "settled": 1.0,
                            }
                        rows.append(risen)
    return rows


def judged_alone(
    rows: list[dict[str, object]], *, read: float = 1.0, echo: float = 0.02
) -> tuple[list[dict[str, object]], dict[tuple[str, str], float], dict[str, dict[str, float]]]:
    return judged(
        rows,
        [{"ratio": 1.1}, {"ratio": 0.9}],
        {TREES: [1.0], "chronos2_hour": [read]},
        {TREES: [0.0], "chronos2_hour": [echo]},
        [TREES, "chronos2_hour"],
    )


def checked(
    rows: list[dict[str, object]], *, read: float = 1.0, echo: float = 0.02
) -> list[dict[str, object]]:
    return judged_alone(rows, read=read, echo=echo)[0]


def test_a_test_that_holds_and_a_variant_that_keeps_its_rise_pass_every_check() -> None:
    checks, lifts, by_excerpt = judged_alone(truth_rows(0.48, 0.6))

    assert all(check["passed"] for check in checks), [c for c in checks if not c["passed"]]
    mean = 0.48 * (2 + 4 + 8) / 3 / 8
    assert lifts[(TREES, TEMPERATURE)] == pytest.approx(mean)
    assert by_excerpt["chronos2_hour"] == {"A-1": pytest.approx(mean), "A-2": pytest.approx(mean)}


def test_a_variant_that_reads_too_little_or_keeps_more_than_the_rise_is_left_out() -> None:
    checks = checked(truth_rows(0.48, 1.5), read=0.4, echo=0.6)

    failed = {str(c["check"])[:3]: c["kind"] for c in checks if not c["passed"]}
    assert failed == {"P2 ": "variant", "P5 ": "variant", "P7a": "note"}


def test_trees_that_do_not_read_a_larger_rise_higher_void_the_test() -> None:
    checks = checked(truth_rows(0.0, 0.6))

    voided = [c for c in checks if c["kind"] == "test" and not c["passed"]]
    assert {c["check"] for c in voided} == {
        "P4 the trees read a larger rise higher",
        "P4 the trees read the middle rise above chance",
    }


def test_a_variant_that_gives_too_few_rises_a_statistic_is_left_out() -> None:
    def given(missing: int) -> bool:
        rows = truth_rows(0.48, 0.6)
        risen = [
            r
            for r in rows
            if r["detector"] == "chronos2_hour" and r["view"] == TEMPERATURE and "settled" in r
        ]
        for row in risen[:missing]:
            row["statistic"] = None
        (check,) = [c for c in checked(rows) if c["check"] == "P2 the rises given a statistic"]
        return bool(check["passed"])

    assert given(9) is True
    assert given(10) is False


def test_the_variants_are_set_beside_one_another_on_the_rises_every_one_reads() -> None:
    detectors = (TREES, "chronos2_hour", "chronos2_day")
    rows = truth_rows(0.48, 0.6, detectors=detectors)
    # On A-2 the costlier variant reads only the largest rises; on them every detector is lifted
    # alike, so the lifts by excerpt must agree, whatever the others read beside.
    for row in rows:
        if (
            row["detector"] == "chronos2_day"
            and row["excerpt"] == "A-2"
            and row["view"] == COMMON
            and float(str(row["amplitude_sd"])) in (2.0, 4.0)
        ):
            row["statistic"] = None

    _, _, by_excerpt = judged(
        rows,
        [{"ratio": 1.0}],
        {d: [1.0] for d in detectors},
        {d: [0.0] for d in detectors},
        list(detectors),
    )

    assert by_excerpt["chronos2_hour"]["A-1"] == pytest.approx(0.48 * (2 + 4 + 8) / 3 / 8)
    for detector in detectors:
        assert by_excerpt[detector]["A-2"] == pytest.approx(0.48)


def test_a_rise_is_not_moved_back_past_the_least_reference() -> None:
    stop = np.zeros(FITTED, dtype=np.bool_)
    # Stops through the later half of the year: only ends that leave too short a reference
    # would be read, and none of them is taken.
    stop[4000::30] = True
    stopped = laid(stop)

    moved = stopped.placed(stopped.held("day"))

    assert moved.span == Span.of(FITTED)


def test_an_excerpt_with_no_rise_every_detector_reads_stands_and_counts_against_the_costlier() -> (
    None
):
    detectors = (TREES, "chronos2_hour", "chronos2_day")
    rows = truth_rows(0.2, 0.6, detectors=detectors)
    for row in rows:
        if row["detector"] == "chronos2_day":
            if row["excerpt"] == "A-2" and row["view"] == COMMON:
                row["statistic"] = None
            elif float(str(row["amplitude_sd"])) > 0.0:
                row["statistic"] = float(str(row["statistic"])) + 0.3

    _, _, by_excerpt = judged(
        rows,
        [{"ratio": 1.0}],
        {d: [1.0] for d in detectors},
        {d: [0.0] for d in detectors},
        list(detectors),
    )

    # The costlier variant leads by far where it reads, and reads nothing of the other excerpt:
    # of two excerpts it is ahead in one, which is all but one; of three it would not be.
    for detector in detectors:
        assert sorted(by_excerpt[detector]) == ["A-1", "A-2"]
        assert np.isnan(by_excerpt[detector]["A-2"])
    lifts = {v: by_excerpt[f"chronos2_{v}"] for v in ("hour", "day")}
    assert chosen_variant(lifts, ["hour", "day"], ["hour", "day"]) == "day"
    third = {v: by_excerpt[f"chronos2_{v}"] | {"A-3": float("nan")} for v in ("hour", "day")}
    assert chosen_variant(third, ["hour", "day"], ["hour", "day"]) == "hour"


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


COMMIT = "c" * 40
YEAR, SCORED = 3000, 100
TEMPERATURES, CONDITIONS = 3, 3


def level(batch: Sequence[Input], horizon: int) -> list[NDArray[np.float32]]:
    """A forecaster standing in: each temperature's mean over the hours it is handed."""
    return [
        np.repeat(np.nanmean(handed["target"], axis=1)[:, None, None], horizon, axis=2).astype(
            np.float32
        )
        for handed in batch
    ]


def trees_files(directory: Path, label: str, seed: int) -> None:
    """An excerpt's hours and the trees' answers of them, a stop of six hours every 300."""
    draws = np.random.default_rng(seed)
    hours = YEAR + SCORED
    stop = (np.arange(hours) % 300) < 6
    temperatures = 50.0 + draws.standard_normal((hours, TEMPERATURES))
    conditions = np.full((hours, CONDITIONS), 10.0)
    conditions[stop] = 0.0
    # A stopped hour is no whole hour of normal operation: every row's mean reads it cooling.
    context = np.concatenate([np.where(stop[:, None], 20.0, temperatures), conditions], axis=1)
    targets = np.where(stop[:, None], np.nan, temperatures)
    np.savez_compressed(
        directory / f"hourly-{label}.npz",
        context=context,
        targets=targets,
        features=conditions,
        conditions=np.asarray([f"c{i}" for i in range(CONDITIONS)]),
        fitted=YEAR,
    )
    fleet = 50.0 + 0.3 * draws.standard_normal((hours, TEMPERATURES))
    np.savez_compressed(directory / f"answers-{label}.npz", fleet=fleet)


def test_a_plan_the_answers_through_its_rises_and_their_reading_choose_a_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A shorter reference than a reading's, so the year laid here can be short.
    monkeypatch.setattr(care_known_truth, "LEAST_REFERENCE", 1200)
    trees, plan, chronos, out = (tmp_path / name for name in ("trees", "plan", "chronos", "out"))
    for directory in (trees, chronos):
        directory.mkdir()
    # A seed whose few spans without a rise read as chance, as the test's own checks ask.
    trees_files(trees, "A-1", seed=15)
    siblings: dict[str, Any] = {"A-1": np.zeros(YEAR + SCORED, dtype=np.bool_)}
    np.savez_compressed(trees / "siblings.npz", **siblings)

    write_plan(trees, ["A-1"], siblings, 1, plan)
    with (plan / "ramps.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    # A stop every 300 hours leaves a week's reach nothing to read.
    assert admitted_variants(plan) == ["hour", "day"]
    for variant in ("hour", "day"):
        write_rises(rows, trees, chronos, variant, level, 0, source=(COMMIT, False))
    read = gathered(trees, plan, chronos, COMMIT, trial=False)
    chosen = concluded(read, out, trial=False)

    def kept(name: str) -> list[dict[str, str]]:
        with (out / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    # Three detectors, two temperatures, three lengths, four views, and a span without a rise
    # beside its three sizes.
    assert len(read.truth) == len(kept("known-truth.csv")) == 3 * 2 * 3 * 4 * 4
    assert {"statistic", "retention", "settled"} <= set(kept("known-truth.csv")[0])
    assert all(c["passed"] == "True" for c in kept("checks.csv") if c["kind"] == "test")
    assert {r["detector"] for r in kept("errors.csv")} == {TREES, "chronos2_hour", "chronos2_day"}
    assert kept("chosen.csv") == [{"chosen": chosen, "left_in": "hour day"}]
    assert chosen in ("hour", "day")
    by_excerpt = [r for r in kept("lifts.csv") if r["view"] == f"{COMMON}:A-1"]
    assert [r["detector"] for r in by_excerpt] == [TREES, "chronos2_hour", "chronos2_day"]
    # The common view is no detector's own: the trees read every hour of theirs, and fewer
    # where a variant's stops and unanswered cells are left out, with a rise or without one.
    for with_rise in (False, True):
        own, common = (
            [
                r["statistic"]
                for r in kept("known-truth.csv")
                if r["detector"] == TREES
                and r["view"] == view
                and (float(r["amplitude_sd"]) > 0.0) == with_rise
            ]
            for view in (TEMPERATURE, COMMON)
        )
        assert len(own) == len(common)
        assert own != common
    # An error is taken on the cells every detector answers off the stops of the widest variant
    # left in: for each the reference's hours whose input holds no stop for a day's reach.
    laid = Laid.read(trees, "A-1", siblings["A-1"])
    span = Span(last=int(rows[0]["last"]), reference_first=int(rows[0]["reference_first"]))
    off_stops = ~laid.held("day")[span.reference_first : span.reference_last + 1]
    assert {int(r["hours"]) for r in kept("errors.csv")} == {int(off_stops.sum())}

    # A trial sees the checks alone, and nothing that chooses.
    assert concluded(read, tmp_path / "trial", trial=True) is None
    assert sorted(p.name for p in (tmp_path / "trial").iterdir()) == [
        "trial-checks.csv",
        "trial-settled.csv",
    ]


def test_a_reading_that_chooses_refuses_the_answers_of_another_commit_and_a_trial_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(care_known_truth, "LEAST_REFERENCE", 1200)
    trees_files(tmp_path, "A-1", seed=15)
    siblings: dict[str, Any] = {"A-1": np.zeros(YEAR + SCORED, dtype=np.bool_)}
    np.savez_compressed(tmp_path / "siblings.npz", **siblings)
    write_plan(tmp_path, ["A-1"], siblings, 1, tmp_path)
    with (tmp_path / "ramps.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for variant in ("hour", "day"):
        write_rises(rows, tmp_path, tmp_path, variant, level, 0, source=("d" * 40, True))
    arguments = ["read", "--trees", str(tmp_path), "--chronos", str(tmp_path)]
    arguments += ["--plan", str(tmp_path), "--out", str(tmp_path / "read")]

    with pytest.raises(SystemExit, match="ran at ddddddddd, not ccccccccc"):
        main([*arguments, "--commit", COMMIT])
    main([*arguments, "--trial"])

    assert (tmp_path / "read" / "trial-checks.csv").exists()
    assert not (tmp_path / "read" / "chosen.csv").exists()
