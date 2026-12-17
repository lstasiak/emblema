"""The one reading of the turbines held unread, as one definition writes its plan and rows."""

import argparse
import csv
import hashlib
import json
import re
import tomllib
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import cold_start_reading, fleet_held_out_reading
from scripts.fleet_adaptation import FitRecord, misplaced
from scripts.fleet_adaptation_reading import verdict_days
from scripts.fleet_chronos2_adapted import assigned
from scripts.fleet_cold_start_cells import VERDICT_DAYS, farm_seed, systematic_starts
from scripts.fleet_cold_start_reading import NBM_ALONE
from scripts.fleet_crossed_reading import HELD_YEARS, Rows
from scripts.fleet_held_out import (
    LOG,
    NOTE,
    SIDECAR,
    HeldUnreadError,
    mark,
    opened,
    read_for_a_loss,
    record,
)
from scripts.fleet_held_out_reading import (
    ANCHOR,
    FARMS,
    FITS,
    HELD,
    HILL_OF_TOWIE,
    KELMARSH,
    KNOWN,
    PARTS,
    PENMANSHIEL,
    ROWS,
    WORKS_ENDED,
    all_days,
    anchor_checked,
    answers,
    cells_checked,
    check,
    cut,
    digests,
    farms_read,
    files_of,
    fit_lines,
    fits_checked,
    machine_checked,
    main,
    months_checked,
    read,
    read_farms,
    readable,
    rehearsed,
    rows_file,
    scores_checked,
    seeds_of,
    series_checked,
    split_by_day,
    tuned,
    with_history,
    without,
    without_the_farm,
)
from scripts.fleet_held_out_recount import counted, differing, read_rows_of
from scripts.fleet_hours import HELD_UNREAD, HELD_UNTIL, READ_UNTIL, axis_of, hour_of
from scripts.fleet_hours import SENVION as SENVION_CHANNELS
from scripts.fleet_tree_answers import named_as
from scripts.forecaster_pins import pinned
from tests.scripts.test_fleet_adaptation import record as fit_record
from tests.support.held_out_tree import DECLARATION, cloned, committed
from tests.support.held_out_tree import declared as declared_tree

REPO = Path(__file__).resolve().parents[2]
FAMILY = [
    "a new turbine from the start",
    "a new farm of the same maker",
    "a farm of another maker read as new",
    "a new turbine of the other maker's farm from the start",
    "a new turbine of the other maker's farm from 47 hours",
]


def declared() -> Rows:
    return Rows.parsed(rows_file())


def test_the_rows_the_repository_keeps_are_the_ones_the_definition_writes() -> None:
    assert (REPO / ROWS).read_text() == rows_file()


def test_five_rows_carry_the_verdict_under_the_declared_settings() -> None:
    rows = declared()

    assert [row.name for row in rows.rows if row.verdict] == FAMILY
    assert len(rows.rows) == 34
    assert (rows.rules.alpha, rows.rules.least_gain) == (0.025, 0.8)
    assert rows.bootstrap.repeat_variance == pytest.approx(0.026**2 / 2)
    # The 47-hour row of the two farms of one maker stands beside the family.
    (beside,) = (row for row in rows.rows if row.name == "a new turbine from 47 hours")
    assert not beside.verdict


def test_an_answer_is_the_mean_of_three_adapters_of_two_seeds_but_the_short_fits() -> None:
    by_name = {row.name: row for row in declared().rows}

    (_, (kelmarsh, penmanshiel)) = by_name[FAMILY[0]].comparisons[0]
    assert (kelmarsh.farm, penmanshiel.farm) == ("kelmarsh", "penmanshiel")
    assert kelmarsh.of == "s_512000_nbm_own"
    assert kelmarsh.means[kelmarsh.of] == tuple(
        f"s{seed}_{steps}_nbm_own" for seed in (1, 2) for steps in (480000, 496000, 512000)
    )
    (_, (towie,)) = by_name[FAMILY[4]].comparisons[0]
    assert towie.means["c47_384000_nbm"] == tuple(
        f"c47{seed}_{steps}_nbm" for seed in (1, 2) for steps in (352000, 368000, 384000)
    )
    # A farm of the same maker reads the other's fit at 256,000; the third farm two seeds at
    # 16,000 steps, each against the bar and against the zero-shot model.
    bar, zero = by_name[FAMILY[1]].comparisons
    assert [name for name, _ in (bar, zero)] == [
        "against the best answer that reads no turbine of the farm",
        "against the zero-shot model",
    ]
    assert bar[1][0].means["o_256000_nbm_own"][:3] == (
        "o1_224000_nbm_own",
        "o1_240000_nbm_own",
        "o1_256000_nbm_own",
    )
    assert zero[1][0].against == ("chronos2_nbm_own",)
    across = by_name[FAMILY[2]].comparisons[0][1][0]
    assert across.means == {"w_16000_nbm_own": ("w1_16000_nbm_own", "w2_16000_nbm_own")}


def test_every_answer_a_row_reads_is_one_the_cards_plan_makes_for_those_cells() -> None:
    made = {(a.farm.name, a.cells, a.name) for a in answers()}
    bars = {"answers", "local", "chronos2"}
    read = set()
    for row in declared().rows:
        for _, groups in row.comparisons:
            for group in groups:
                cells = group.cells.name.split("-")[0]
                assert group.hourly == Path(f"data/report/l60c/hourly-{cells}/{group.farm}")
                for kind in group.kinds:
                    if kind in bars or kind.startswith("trees-"):
                        continue
                    read.add((group.farm, cells, kind))

    assert read <= made
    # What the plan makes beyond the rows is the short fits' curve, read beside by its steps.
    assert {kind.split("_")[0][:-1] for _, _, kind in made - read} == {"w"}
    assert len(made) == len(answers())
    assert {cells for _, cells, _ in made} == {HELD, KNOWN}


def test_no_fit_reads_a_turbine_held_unread_and_each_answers_only_what_it_did_not_read(
    tmp_path: Path,
) -> None:
    fits = fit_lines()

    assert len(fits) == 14
    assert len({line.split()[0] for line in fits}) == 14
    for line in fits:
        words = line.split()
        assert words[words.index("--until") + 1] == "2023-01-01"
        assert "hourly-held" not in line
        assert "hourly-known" not in line
    whole = [line for line in fits if "--whole" in line]
    assert len(whole) == 12
    (first,) = (line for line in fits if line.startswith("k-s-1 "))
    answered = first.split("--answers ")[1].split(" --context")[0].split()
    # Kelmarsh's fit answers its two turbines kept from it and every turbine of Penmanshiel.
    assert answered == [*KELMARSH.held, *PENMANSHIEL.turbines]
    assert not set(answered) & set(KELMARSH.known)
    (short,) = (line for line in fits if line.startswith("k-c47-1 "))
    assert short.split("--answers ")[1].split(" --context")[0].split() == list(KELMARSH.held)
    (across,) = (line for line in fits if line.startswith("h-w-2 "))
    assert "--draws kelmarsh=1/2 penmanshiel=1/2" in across
    assert "--steps 64000 --save-every 8000" in across
    assert {farm.held for farm in FARMS} == {
        ("2", "6"),
        ("05", "09", "11", "12"),
        ("T02", "T03", "T08", "T09", "T11", "T12", "T14", "T15", "T16", "T21"),
    }
    main(["plan", "--out", str(tmp_path)])
    assert (tmp_path / "fits.txt").read_text().splitlines()[1:] == fits
    lines = (tmp_path / "answers.txt").read_text().splitlines()[1:]
    assert len(lines) == len(answers()) + 3 == len({line.split()[0] for line in lines})
    # The anchors answer validation cells from read turbines, with adapters of validation.
    anchors = [line for line in lines if line.startswith("anchor-")]
    assert len(anchors) == 3
    assert all("l60c" not in line and "--as new-turbine" in line for line in anchors)
    (one,) = (line for line in lines if line.startswith("o1_256000-penmanshiel-held "))
    assert "--farm penmanshiel --as new-farm" in one
    assert "--fits @OUT@/fits/k-s-1 --checkpoint checkpoint-256000 --named o1_256000" in one
    assert "--hourly @IN@/l60c/hourly-held/penmanshiel" in one


def test_every_answer_of_the_plan_is_one_its_fits_declared_record_may_give_in_that_role_alone(
    tmp_path: Path,
) -> None:
    declared_fits = json.loads((REPO / FITS).read_text())
    start = date(2023, 1, 5)

    def record_of(label: str) -> FitRecord:
        (tmp_path / "fit.json").write_text(json.dumps(declared_fits[label]["record"]))
        return FitRecord.read(tmp_path)

    for answer in answers():
        fit = record_of(answer.fit)
        turbines = answer.farm.held if answer.cells == HELD else answer.farm.known
        cells = [(hour_of(start) + 48, axis_of(turbine, start), 0) for turbine in turbines]
        other = "new-farm" if answer.role == "new-turbine" else "new-turbine"

        assert assigned([fit], cells, answer.farm.name, answer.role) == {fit.name: cells}
        assert misplaced(fit, answer.farm.name, other), answer
        assert not {turbine.partition("/")[2] for turbine in fit.turbines} & HELD_UNREAD
        assert fit.until == READ_UNTIL.isoformat()


def test_each_fit_of_the_plan_has_its_declared_record_and_series() -> None:
    declared_fits = json.loads((REPO / FITS).read_text())
    labels = [line.split()[0] for line in fit_lines()]

    assert list(declared_fits) == labels
    for line in fit_lines():
        label, words = line.split()[0], line.split()
        stated = declared_fits[label]["record"]
        assert stated["name"] == label
        assert stated["until"] == "2023-01-01"
        assert stated["steps"] == int(words[words.index("--steps") + 1])
        assert (stated["schedule"], stated["mode"], stated["rank"]) == ("constant", "lora", 8)
        assert not {t.partition("/")[2] for t in stated["turbines"]} & HELD_UNREAD
    # A farm's fits read the same series whatever the arm and the seed: the draws differ.
    assert len({declared_fits[label]["digest"] for label in labels}) == 4
    whole = declared_fits["k-s-1"]["record"]
    assert whole["turbines"] == [f"kelmarsh/{t}" for t in KELMARSH.known]
    assert whole["answers"] == [*KELMARSH.held, *PENMANSHIEL.turbines]


def test_each_bars_members_are_named_as_the_trees_write_them() -> None:
    cut = date(2023, 1, 1)

    def tree(variant: str = "", suffix: str = "", other: bool = False) -> str:
        return named_as(
            "fleet_nbm_trees", cut=cut, folds=False, other=other, variant=variant, suffix=suffix
        )

    assert tuned(KELMARSH) == (tree(), tree("slow"), tree("gaps"), tree("both"))
    assert tuned(HILL_OF_TOWIE)[3:] == (tree("beside_p"), tree("beside_k"))
    assert with_history(KELMARSH)[4:] == (
        *(tree(suffix=s) for s in ("_offset", "_ridge", "_boosted")),
        *(tree("both", s) for s in ("_offset", "_ridge", "_boosted")),
    )
    assert with_history(PENMANSHIEL)[-1] == tree("gaps", "_boosted")
    assert with_history(HILL_OF_TOWIE)[-3] == tree("gaps", "_offset")
    assert without_the_farm(PENMANSHIEL) == (
        *NBM_ALONE,
        tree(other=True),
        *(tree(suffix=s, other=True) for s in ("_offset", "_ridge", "_boosted")),
    )
    assert without_the_farm(HILL_OF_TOWIE)[len(NBM_ALONE) :][::4] == (
        tree("p", other=True),
        tree("k", other=True),
        tree("kp", other=True),
    )
    # No alias stands for members: each is named, so that a missing one is refused.
    for row in declared().rows:
        for _, groups in row.comparisons:
            for group in groups:
                assert "normal behaviour without the farm" not in group.against


def test_the_driver_fits_every_kind_of_trees_the_rows_read() -> None:
    # The driver names the trees' kinds in the shell, the rows in Python: a kind renamed in one
    # alone would be met only by the check, after the hours of fitting.
    driver = (REPO / "scripts" / "fleet_held_out.sh").read_text().replace("${o:0:1}", "?")
    fitted = set(re.findall(r"\btrees (?:held|\$set) (trees-[a-z?-]+) ", driver))
    read = {
        re.sub(r"(?<=trees-beside-)[kp]$", "?", kind)
        for row in declared().rows
        for _, groups in row.comparisons
        for group in groups
        for kind in group.kinds
        if kind.startswith("trees")
    }

    assert fitted == read


def test_a_start_lies_within_an_intervention_only_where_its_whole_first_month_does() -> None:
    _, farms, works = PARTS["works"]
    _, _, campaign = PARTS["campaign"]

    assert farms == (HILL_OF_TOWIE,)
    # T11's blades were replaced to 18 May 2023, and a first month reads thirty days.
    assert works("T11", date(2023, 4, 19))
    assert not works("T11", date(2023, 4, 20))
    assert not works("T02", date(2023, 4, 19))
    # The campaign ran on T02 from 14 March 2024 and on T21 from 2 May, to 31 August.
    assert campaign("T02", date(2024, 3, 14))
    assert not campaign("T02", date(2024, 3, 13))
    assert campaign("T02", date(2024, 8, 2))
    assert not campaign("T02", date(2024, 8, 3))
    assert campaign("T21", date(2024, 5, 2))
    assert not campaign("T21", date(2024, 5, 1))
    assert not campaign("T11", date(2024, 6, 1))
    assert PARTS["2023"][2]("2", date(2023, 12, 31))
    assert not PARTS["2023"][2]("2", date(2024, 1, 1))


def test_beside_an_intervention_lie_the_same_starts_on_the_turbines_it_does_not_touch() -> None:
    _, _, ended = PARTS["works-beside"]
    _, _, out = PARTS["campaign-beside"]

    assert ended("T02", date(2023, 4, 19))
    assert out("T11", date(2024, 6, 1))
    assert out("T21", date(2024, 3, 14))
    # A first month that reads days of both lies in neither part.
    assert not ended("T11", date(2023, 4, 20))
    assert not out("T21", date(2024, 4, 12))
    assert not out("T02", date(2024, 8, 3))
    # A start no turbine reads within the intervention has nothing to stand beside.
    assert not ended("T02", date(2023, 6, 1))
    assert not out("T11", date(2024, 10, 1))


def test_the_parts_of_the_interventions_keep_the_starts_the_declaration_counts() -> None:
    starts = systematic_starts(farm_seed(1, HILL_OF_TOWIE.name), HELD_YEARS)

    kept = {
        name: sum(keep(turbine, start) for turbine in HILL_OF_TOWIE.held for start in starts)
        for name, (_, farms, keep) in PARTS.items()
        if farms == (HILL_OF_TOWIE,)
    }

    assert kept == {"works": 11, "works-beside": 18, "campaign": 23, "campaign-beside": 16}


def test_the_works_dates_are_the_publishers_table() -> None:
    table = REPO / "data" / "raw" / "hill_of_towie" / "Hill_of_Towie_AeroUp_install_dates.csv"
    if not table.exists():
        pytest.skip("the publisher's table of install dates is not on this machine")
    with table.open(newline="") as handle:
        published = list(csv.DictReader(handle))

    assert {
        row["Turbine"]: date.fromisoformat(row["Last date of AeroUp works"]) for row in published
    } == WORKS_ENDED
    # The works are read as going on from before the years held unread.
    assert all(
        date.fromisoformat(row["First date of AeroUp works"]) < READ_UNTIL for row in published
    )


STARTS = (date(2023, 2, 10), date(2023, 6, 1), date(2024, 4, 1))


def target_of(start: int, place: int, channel: int) -> float:
    return round(0.3 * start - 0.2 * place + 0.07 * channel, 6)


def cells_written(
    directory: Path,
    kind: str,
    answers_by_name: dict[str, dict[str, float | None]],
    *,
    farm: str = "farm",
    turbines: tuple[str, ...] = ("1", "3"),
    channels: int = 2,
) -> None:
    """A kind's files of the three days, as the scripts write them.

    Each answer misses its cell's target by its value on the turbine, and by one more on each
    further channel; None answers nothing. The targets differ from cell to cell and stand in
    the ``answers`` kind alone, so a reader that lines the files up wrongly reads other losses.
    """
    directory.mkdir(parents=True, exist_ok=True)
    names = list(answers_by_name)
    head = ("target_mean",) if kind == "answers" else ()
    for day in VERDICT_DAYS:
        with (directory / f"{kind}-{farm}-N{day}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("window", "axis", "channel", *head, *(f"mean_{n}" for n in names)))
            for at, start in enumerate(STARTS):
                for place, turbine in enumerate(turbines):
                    for channel in range(channels):
                        target = target_of(at + day, place, channel)
                        errors = [
                            answers_by_name[n].get("13"[place] if farm == "farm" else turbine)
                            for n in names
                        ]
                        writer.writerow(
                            (
                                100 + day,
                                axis_of(turbine, start),
                                channel,
                                *((f"{target:.6f}",) if head else ()),
                                *(
                                    "" if e is None else f"{target + e + channel:.6f}"
                                    for e in errors
                                ),
                            )
                        )


def rows_text(
    cells: Path | str,
    against: list[str],
    parts: list[str],
    kinds: list[str],
    hourly: Path | None = None,
) -> str:
    """One row of one comparison on one farm: a mean of ``parts`` against a bar."""
    more = f'hourly = "{hourly}"\n' if hourly else ""
    return (
        'resamples = 200\n[[row]]\nname = "a row"\n[[row.comparison]]\n'
        f'name = "against the bar"\n[[row.comparison.group]]\nfarm = "farm"\ncells = "{cells}"\n'
        f'{more}kinds = {json.dumps(kinds)}\nof = "fit_nbm_own"\nagainst = {json.dumps(against)}\n'
        f"[row.comparison.group.means]\nfit_nbm_own = {json.dumps(parts)}\n"
    )


def stated(cells: Path, against: list[str], parts: list[str], kinds: list[str]) -> Rows:
    return Rows.parsed(rows_text(cells, against, parts, kinds))


def read_beside(rows: Rows) -> Rows:
    """The same rows read beside the family: none carries the verdict."""
    return replace(rows, rows=tuple(replace(row, verdict=False) for row in rows.rows))


def both(value: float) -> dict[str, float | None]:
    return {"1": value, "3": value}


def test_the_cards_answers_are_laid_beside_the_cells_a_file_a_day(tmp_path: Path) -> None:
    cells, answered = tmp_path / "cells", tmp_path / "answers"
    cells_written(cells, "answers", {"last": both(1.0)})
    whole = all_days(cells, "farm")
    answered.mkdir()
    lines = whole.read_text().splitlines()
    one = answered / "s1_16000-farm-all.csv"
    head = "window,axis,channel,mean_s1_16000_nbm_own"
    body = [",".join([*line.split(",")[:3], "0.5"]) for line in lines[1:]]
    one.write_text("\n".join([head, *body]) + "\n")

    assert len(lines) == 1 + 3 * len(STARTS) * 2 * 2
    assert split_by_day(answered, cells) == 1
    day = (cells / "s1_16000-farm-N7.csv").read_text().splitlines()
    assert day[0] == head
    assert len(day) == 1 + len(STARTS) * 2 * 2
    assert {line.split(",")[0] for line in day[1:]} == {"107"}
    # A cell left unanswered, or an answer of no cell, is refused.
    one.write_text("\n".join([head, *body[:-1]]) + "\n")
    with pytest.raises(ValueError, match="1 cells of day 14 unanswered"):
        split_by_day(answered, cells)
    one.write_text("\n".join([head, *body, "999,1@2023-02-10,0,0.5"]) + "\n")
    with pytest.raises(ValueError, match=r"rows, .* cells of the three days"):
        split_by_day(answered, cells)


def test_a_part_of_the_cells_keeps_the_starts_asked_in_every_file(tmp_path: Path) -> None:
    cells = tmp_path / "cells"
    towie: dict[str, dict[str, float | None]] = {"last": {"T11": 1.0, "T02": 1.0}}
    cells_written(cells, "answers", towie, farm="hill_of_towie", turbines=("T11", "T02"))
    cells_written(cells, "chronos2", {"zero": both(1.0)}, farm="kelmarsh")

    kept = cut(cells, tmp_path / "works", HILL_OF_TOWIE, PARTS["works"][2])

    # T11's blades were replaced to 18 May 2023: its start of February lies within the works.
    files = sorted(p.name for p in (tmp_path / "works").iterdir())
    assert files == sorted(f"answers-hill_of_towie-N{day}.csv" for day in VERDICT_DAYS)
    assert kept == 3 * 2
    axes = {
        line.split(",")[1]
        for path in (tmp_path / "works").iterdir()
        for line in path.read_text().splitlines()[1:]
    }
    assert axes == {axis_of("T11", STARTS[0])}


def run_with(tmp_path: Path, **changed: Any) -> tuple[Path, dict[str, dict[str, object]]]:
    """A run holding one fit as its declared record says, with every adapter kept."""
    settings = {"name": "k-s-1", "steps": 48_000, "save_every": 16_000, "schedule": "constant"}
    stated_record = json.loads(json.dumps(asdict(fit_record(**settings))))
    fit = tmp_path / "run" / "fits" / "k-s-1"
    fit.mkdir(parents=True)
    fit_record(**{**settings, **changed}).write(fit)
    for steps in (16_000, 32_000, 48_000):
        kept = fit / f"checkpoint-{steps}"
        kept.mkdir()
        (kept / "adapter_model.safetensors").write_bytes(b"adapter")
        losses = [{"loss": 1.0 - step / 100} for step in range(12)]
        (kept / "trainer_state.json").write_text(
            json.dumps({"global_step": steps, "log_history": losses})
        )
    return tmp_path / "run", {"k-s-1": {"record": stated_record}}


def test_a_runs_fits_are_held_to_their_declared_records_adapters_and_losses(
    tmp_path: Path,
) -> None:
    run, declared_fits = run_with(tmp_path)
    fit = run / "fits" / "k-s-1"
    last = fit / "checkpoint-48000" / "trainer_state.json"

    assert fits_checked(run, declared_fits) == []
    assert fits_checked(run, {**declared_fits, "k-s-2": {}}) == [
        "fits ['k-s-1'], not ['k-s-1', 'k-s-2']"
    ]
    (fit / "checkpoint-32000" / "adapter_model.safetensors").unlink()
    assert "adapters kept" in fits_checked(run, declared_fits)[0]
    (fit / "checkpoint-32000" / "adapter_model.safetensors").write_bytes(b"a")
    # An interval with no adapter at all is no less a gap than one whose file is gone.
    (fit / "checkpoint-16000").rename(fit / "elsewhere")
    assert fits_checked(run, declared_fits) == ["k-s-1: adapters kept at 2 steps to [48000]"]
    (fit / "elsewhere").rename(fit / "checkpoint-16000")
    rising = [{"loss": 1.0 + step / 100} for step in range(12)]
    last.write_text(json.dumps({"global_step": 48_000, "log_history": rising}))
    assert fits_checked(run, declared_fits) == ["k-s-1: its losses did not fall"]
    last.write_text(json.dumps({"global_step": 47_000, "log_history": rising}))
    assert "step 47000 of 48000" in fits_checked(run, declared_fits)[0]


def test_a_fit_whose_record_is_not_the_declared_one_is_named(tmp_path: Path) -> None:
    run, declared_fits = run_with(tmp_path, seed=2)

    assert fits_checked(run, declared_fits) == ["k-s-1: its record is not the declared one"]


def test_opened_hours_stand_in_the_scores_the_read_turbines_hours_stand_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = {KELMARSH.scores(cells): {"Power": 1.0} for cells in (None, HELD, KNOWN)}
    monkeypatch.setattr(
        fleet_held_out_reading,
        "scores_of",
        lambda units, hourly, layout: scores[str(units.relative_to(tmp_path))],
    )
    for cells, turbines in ((HELD, KELMARSH.held), (KNOWN, KELMARSH.known)):
        hourly = tmp_path / KELMARSH.hours_of(cells)
        hourly.mkdir(parents=True)
        for turbine in turbines:
            (hourly / f"hourly-{turbine}.npz").touch()

    assert scores_checked(tmp_path, KELMARSH) == []
    scores[KELMARSH.scores(HELD)] = {"Power": 3.0}
    scores[KELMARSH.scores(KNOWN)] = {"Power": 2.0}
    said = "['Power'] scored otherwise than before"
    apart = [f"kelmarsh, {cells}: {said}" for cells in (HELD, KNOWN)]
    assert scores_checked(tmp_path, KELMARSH) == apart
    (tmp_path / KELMARSH.hours_of(HELD) / "hourly-6.npz").unlink()
    assert scores_checked(tmp_path, KELMARSH) == ["kelmarsh, held: no hours of ['6']", apart[1]]
    # A publication's manifest for a farm published, a file of statistics for one read from files.
    assert list(scores) == [
        "l60b/fix/manifest-kelmarsh.json",
        "l60c/publish/manifest-kelmarsh-held.json",
        "l60c/publish/manifest-kelmarsh-read.json",
    ]
    assert [HILL_OF_TOWIE.scores(cells) for cells in (None, HELD)] == [
        "l63/hourly/hill_of_towie/statistics.json",
        "l60c/hourly-held/hill_of_towie/statistics.json",
    ]


def test_the_read_turbines_still_give_the_series_the_fits_were_declared_to_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = {"k-s-1": {"series": 324, "digest": "a"}, "p-s-1": {"series": 793, "digest": "b"}}
    monkeypatch.setattr(fleet_held_out_reading, "records", lambda tree: found)
    named = ["p-s-1: the series read are not the declared ones"]

    assert series_checked(tmp_path, found) == []
    # As many series of other values are other series.
    assert series_checked(tmp_path, {**found, "p-s-1": {"series": 793, "digest": "c"}}) == named
    assert series_checked(tmp_path, {**found, "p-s-1": {"series": 792, "digest": "b"}}) == named


def machine(card: str, **changed: str) -> str:
    said = {**pinned(), "torch": pinned()["torch"] + "+cu130", **changed}
    return "\n".join([f"{card}, 97887 MiB", *(f"installed: {k} {v}" for k, v in said.items())])


def test_a_session_ran_on_a_declared_card_under_the_pinned_packages() -> None:
    first, other = "NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100-SXM4-40GB"

    assert machine_checked(machine(first)) == ([], False)
    assert machine_checked(machine(first) + "\n" + machine(other)) == ([], True)
    # A session the cell stopped at its gate, under the image's torch, is left out.
    stopped = machine("Tesla T4", torch="2.10.0+cu126")
    assert machine_checked(stopped + "\n" + machine(first)) == ([], False)
    assert machine_checked(stopped)[0] == ["no session ran under the pinned packages"]
    (card,) = machine_checked(machine("Tesla T4"))[0]
    assert "is none of" in card
    (packages,) = machine_checked(machine(first, peft="0.19.0"))[0]
    assert "peft" in packages


def anchor_file(path: Path, values: dict[int, str]) -> Path:
    lines = [f"window,axis,channel,mean_{ANCHOR}_nbm,mean_{ANCHOR}_nbm_own"]
    lines += [f"{window},1@2020-03-01,0,{value},{value}" for window, value in values.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_an_anchor_answers_validation_cells_as_it_did_then(tmp_path: Path) -> None:
    then = anchor_file(tmp_path / "then.csv", {1: "0.5", 2: "0.25", 3: "1.0", 4: "0.7"})
    # The anchor is asked a part of what validation answered: cell 4 is none of its cells.
    asked = anchor_file(tmp_path / "asked.csv", {1: "", 2: "", 3: ""})

    def checked_anchor(name: str, values: dict[int, str], *, elsewhere: bool = False) -> list[str]:
        return anchor_checked(
            anchor_file(tmp_path / name, values), then, asked, elsewhere=elsewhere
        )

    assert checked_anchor("now.csv", {1: "0.5004", 2: "0.25", 3: "1.0"}) == []
    moved = {1: "0.52", 2: "0.25", 3: "1.0"}
    assert "1 windows past" in checked_anchor("moved.csv", moved)[0]
    # A card of another kind may sum one window otherwise, within the wider bound.
    assert checked_anchor("moved.csv", moved, elsewhere=True) == []
    far = checked_anchor("far.csv", {1: "0.6", 2: "0.25", 3: "1.0"}, elsewhere=True)
    assert "1.0e-01 apart" in far[0]
    assert "2 left" in checked_anchor("left.csv", {1: "0.5", 2: "", 3: "1.0"})[0]
    # An anchor that answers a few of its cells says nothing of the rest.
    assert "4 left" in checked_anchor("few.csv", {1: "0.5"})[0]
    # An anchor that answers nothing, or cells it was not asked, agrees with nothing.
    assert "0 cells compared" in checked_anchor("none.csv", {})[0]
    other = checked_anchor("other.csv", {7: "0.5"})
    assert "0 cells compared" in other[0]
    assert "7 left" in other[0]
    assert "1 left" in checked_anchor("more.csv", {1: "0.5", 2: "0.25", 3: "1.0", 4: "0.7"})[0]
    # Asked only cells validation never answered, an anchor compares nothing and says nothing.
    unanswered = anchor_file(tmp_path / "unanswered.csv", {9: ""})
    empty = anchor_file(tmp_path / "empty.csv", {})
    assert "0 cells compared" in anchor_checked(empty, then, unanswered, elsewhere=False)[0]


def covered(tmp_path: Path) -> tuple[Path, list[str], list[str]]:
    cells = tmp_path / "cells"
    cells_written(cells, "answers", {"last": both(1.0)})
    cells_written(cells, "chronos2", {"chronos2_nbm_own": both(0.8)})
    cells_written(cells, "trees", {"trees": both(0.5), "sparse": {"1": 0.5, "3": None}})
    cells_written(cells, "a1", {"a1_nbm_own": both(0.4)})
    cells_written(cells, "a2", {"a2_nbm_own": both(0.3)})
    return cells, ["answers", "chronos2", "trees", "a1", "a2"], ["a1_nbm_own", "a2_nbm_own"]


def test_answers_and_members_cover_the_zero_shot_models_cells_by_counts_alone(
    tmp_path: Path,
) -> None:
    cells, kinds, parts = covered(tmp_path)

    assert cells_checked(stated(cells, ["trees"], parts, kinds)) == ([], [], {})
    # An answer or a member no file holds a column of is named, not met as a missing key.
    assert cells_checked(stated(cells, ["trees", "gone"], [*parts, "a3_nbm_own"], kinds))[0] == [
        "farm in cells: no answer of ['a3_nbm_own', 'gone']"
    ]
    # An adapter that answers as the zero-shot model, twice the same, or too few cells.
    cells_written(cells, "a2", {"a2_nbm_own": both(0.8)})
    assert cells_checked(stated(cells, ["trees"], parts, kinds))[0] == [
        "farm in cells: a2_nbm_own answers as the zero-shot model does"
    ]
    cells_written(cells, "a2", {"a2_nbm_own": both(0.4)})
    assert cells_checked(stated(cells, ["trees"], parts, kinds))[0] == [
        "farm in cells: a2_nbm_own is a1_nbm_own again"
    ]
    cells_written(cells, "a2", {"a2_nbm_own": {"1": 0.3, "3": None}})
    few, _, _ = cells_checked(stated(cells, ["trees"], parts, kinds))
    assert few[0] == "farm in cells: a2_nbm_own answers 18 of 36 cells"
    # A zero-shot model that answers nothing leaves nothing to count against.
    cells_written(cells, "chronos2", {"chronos2_nbm_own": {"1": None, "3": None}})
    assert cells_checked(stated(cells, ["trees"], parts, kinds))[0] == [
        "farm in cells: the zero-shot model answers no cell"
    ]


def test_a_member_under_its_share_stops_the_check_or_leaves_the_bar_by_the_rule(
    tmp_path: Path,
) -> None:
    cells, kinds, parts = covered(tmp_path)
    sparse = stated(cells, ["trees", "sparse"], parts, kinds)
    drop = ("cells", "farm", "sparse")

    assert cells_checked(sparse) == (
        [
            "farm in cells: the bar's sparse answers 0.500 of the cells",
            "a row, against the bar, farm in cells: 2 members, 1 turbines, 3 months of starts",
        ],
        [],
        {},
    )
    assert cells_checked(sparse, [drop]) == ([], [], {})
    assert without(sparse, [drop]).rows[0].comparisons[0][1][0].against == ("trees",)
    assert without(sparse, [("other", "farm", "sparse")]) == sparse
    # Only a member under its share is dropped, and only one a bar there holds.
    with pytest.raises(ValueError, match=r"name no member of a bar under 0\.95"):
        cells_checked(sparse, [("cells", "farm", "trees")])
    with pytest.raises(ValueError, match=r"name no member of a bar under 0\.95"):
        cells_checked(sparse, [("cells", "farm", "spurse")])
    # In a part read beside the family it leaves the bar by the same rule, and is named.
    part = tmp_path / "cells-2023"
    part.mkdir()
    for path in cells.iterdir():
        (part / path.name).write_bytes(path.read_bytes())
    beside = read_beside(stated(part, ["trees", "sparse"], parts, kinds))
    assert cells_checked(beside) == ([], [("cells-2023", "farm", "sparse")], {})
    # A row that carries the verdict is held to the whole cells' rule wherever its cells lie.
    assert cells_checked(stated(part, ["trees", "sparse"], parts, kinds))[0] == [
        "farm in cells-2023: the bar's sparse answers 0.500 of the cells",
        "a row, against the bar, farm in cells-2023: 2 members, 1 turbines, 3 months of starts",
    ]


def test_a_comparison_left_no_member_one_turbine_or_one_month_is_named_before_the_reading(
    tmp_path: Path,
) -> None:
    cells, kinds, parts = covered(tmp_path)

    # The only member of a bar dropped: the reading would have no bar to read.
    alone = stated(cells, ["sparse"], parts, kinds)
    broken, _, _ = cells_checked(alone, [("cells", "farm", "sparse")])
    assert broken == [
        "a row, against the bar, farm in cells: 0 members, 2 turbines, 3 months of starts"
    ]
    # One month of starts: the interval over months has nothing to draw.
    one = tmp_path / "one"
    one.mkdir()
    for path in cells.iterdir():
        lines = path.read_text().splitlines()
        (one / path.name).write_text(
            "\n".join(x for x in lines if "2024-04" not in x and "2023-06" not in x) + "\n"
        )
    broken, _, _ = cells_checked(stated(one, ["trees"], parts, kinds))
    assert broken == [
        "a row, against the bar, farm in one: 1 members, 2 turbines, 1 months of starts"
    ]


def test_a_part_read_beside_the_family_that_cannot_be_read_is_left_unread_and_stops_nothing(
    tmp_path: Path,
) -> None:
    cells, kinds, parts = covered(tmp_path)
    # One month of starts in a part: the interval over months has nothing to draw.
    one = tmp_path / "cells-one"
    one.mkdir()
    for path in cells.iterdir():
        lines = path.read_text().splitlines()
        (one / path.name).write_text(
            "\n".join(x for x in lines if "2024-04" not in x and "2023-06" not in x) + "\n"
        )
    few = "a row, against the bar, farm in cells-one: 1 members, 2 turbines, 1 months of starts"
    beside = read_beside(stated(one, ["trees"], parts, kinds))

    assert cells_checked(beside) == ([], [], {"a row": few})
    # A part no start falls in holds no cell.
    none = tmp_path / "cells-none"
    none.mkdir()
    for path in cells.iterdir():
        (none / path.name).write_text(path.read_text().splitlines()[0] + "\n")
    empty = "farm in cells-none: answers-farm-N2.csv holds no cell"
    assert cells_checked(read_beside(stated(none, ["trees"], parts, kinds))) == (
        [],
        [],
        {"a row": empty},
    )
    # The rows that carry the verdict stop the check there as anywhere.
    assert cells_checked(stated(none, ["trees"], parts, kinds)) == ([empty], [], {})
    assert cells_checked(stated(one, ["trees"], parts, kinds)) == ([few], [], {})
    # The reading and the second count leave a row left unread out, by its name.
    assert without(beside, [], ["a row"]).rows == ()
    assert without(beside, [], ["another"]) == beside


def test_an_answer_of_a_turbines_own_hours_that_misses_a_cell_takes_no_turbine_from_the_bar(
    tmp_path: Path,
) -> None:
    cells, kinds, parts = covered(tmp_path)
    cells_written(cells, "own", {"ridge": {"1": 0.5, "3": None}})

    # Such an answer is no member there, as the reading has it: the trees' two turbines stay.
    found = cells_checked(stated(cells, ["trees", "ridge"], parts, [*kinds, "own"]))
    assert found == ([], [], {})


def test_a_turbine_held_unread_holds_the_months_its_archives_were_counted_to(
    tmp_path: Path,
) -> None:
    def months(turbine: str, first: date, until: date) -> None:
        hours = np.arange(hour_of(first), hour_of(until), 24 * 5)
        np.savez(tmp_path / f"hourly-{turbine}.npz", hours=hours)

    for turbine in ("11", "12"):
        months(turbine, READ_UNTIL, HELD_UNTIL)
    for turbine in ("05", "09"):
        months(turbine, date(2023, 2, 1), date(2024, 1, 1))

    assert months_checked(tmp_path, PENMANSHIEL) == []
    months("09", READ_UNTIL, HELD_UNTIL)
    months("11", READ_UNTIL, date(2024, 12, 1))
    assert months_checked(tmp_path, PENMANSHIEL) == [
        "penmanshiel 09: 24 months held, 11 counted",
        "penmanshiel 11: 23 months held, 24 counted",
    ]


def checked(tree: Path, commit: str, files: list[Path], **changed: object) -> Path:
    """A check's file as the log holds it: written, and its digest recorded."""
    path = tree / "data" / "checks.json"
    opening = opened(commit, tree=tree, logged=False)
    stated_checks = {
        "declaration": commit,
        "head": opening.head,
        "passed": True,
        "files": digests(files),
    }
    text = json.dumps({**stated_checks, **changed})
    path.write_text(text)
    record(opening, {"purpose": "check", "checks": hashlib.sha256(text.encode()).hexdigest()})
    return path


def test_the_reading_needs_the_check_the_log_holds_over_the_files_as_they_are(
    tmp_path: Path,
) -> None:
    tree, declaration = declared_tree(tmp_path)
    cells = tree / "data" / "cells"
    cells_written(cells, "answers", {"last": both(1.0)})
    files = files_of(stated(cells, ["last"], ["last"], ["answers"]))
    opening = opened(declaration, tree=tree, logged=False)

    assert [path.name for path in files] == sorted(f"answers-farm-N{d}.csv" for d in VERDICT_DAYS)
    assert readable(opening, tree / "data" / "none.json") == ["no check was made"]
    checks = checked(tree, declaration, files)
    assert readable(opening, checks) == []
    # A file of checks edited after the log took its digest is not the check.
    checks.write_text(checks.read_text().replace("true", "true "))
    assert readable(opening, checks) == ["the check's file is not the one the log holds"]
    assert readable(opening, checked(tree, declaration, files, passed=False)) == [
        "no check passed under this declaration"
    ]
    other = checked(tree, declaration, files, declaration="another")
    assert "no check passed" in readable(opening, other)[0]
    checks = checked(tree, declaration, files)
    (cells / "answers-farm-N2.csv").write_text("window,axis,channel,target_mean\n")
    assert readable(opening, checks) == ["1 files changed since the check, of 3"]
    assert readable(opening, checked(tree, declaration, []))


def test_the_reading_is_made_once_and_code_changed_since_reads_on_only_as_amended(
    tmp_path: Path,
) -> None:
    tree, declaration = declared_tree(tmp_path)
    cells = tree / "data" / "cells"
    cells_written(cells, "answers", {"last": both(1.0)})
    files = files_of(stated(cells, ["last"], ["last"], ["answers"]))
    checks = checked(tree, declaration, files)
    assert readable(opened(declaration, tree=tree, logged=False), checks) == []
    head = committed(tree, "a fix", {"scripts/reader.py": "fixed\n"}, pushed=False)
    later = opened(declaration, tree=tree, logged=False)

    assert later.head == head
    with pytest.raises(HeldUnreadError, match=r"scripts/reader.py.* changed since .* --amended"):
        readable(later, checks)
    # The counts were made by the code as it was: after a fix they are made again.
    assert readable(later, checks, amended="a reader refused a file") == [
        "the check was made at another commit: check again"
    ]
    checks = checked(tree, declaration, files)
    assert readable(later, checks, amended="a reader refused a file") == []
    with pytest.raises(HeldUnreadError, match="no reading begun: nothing is resumed"):
        readable(later, checks, amended="a fix", resumed="the Mac slept")
    # A reading the log shows begun and not ended goes on only as resumed; one ended, never.
    record(later, {"purpose": "read"})
    with pytest.raises(HeldUnreadError, match="cut short: --resumed"):
        readable(later, checks, amended="a reader refused a file")
    assert readable(later, checks, amended="a fix", resumed="the Mac slept") == []
    record(later, {"purpose": "result", "result": "0"})
    with pytest.raises(HeldUnreadError, match="it is read once"):
        readable(later, checks, amended="a fix", resumed="again")


def test_a_reading_made_under_another_commit_of_the_declaration_closes_this_one_too(
    tmp_path: Path,
) -> None:
    tree, declaration = declared_tree(tmp_path)
    cells = tree / "data" / "cells"
    cells_written(cells, "answers", {"last": both(1.0)})
    checks = checked(tree, declaration, files_of(stated(cells, ["last"], ["last"], ["answers"])))
    opening = opened(declaration, tree=tree, logged=False)
    # A declaration taken back and brought again is another commit's, and the same reading.
    earlier = replace(opening, declaration="another")

    record(earlier, {"purpose": "read"})
    with pytest.raises(HeldUnreadError, match="cut short: --resumed"):
        readable(opening, checks)
    record(earlier, {"purpose": "result", "result": "0"})
    with pytest.raises(HeldUnreadError, match="it is read once"):
        readable(opening, checks, resumed="the Mac slept")


def test_other_packages_locked_since_the_declaration_read_on_only_as_amended(
    tmp_path: Path,
) -> None:
    tree = cloned(tmp_path)
    committed(tree, "the lock", {"uv.lock": "first\n"})
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})
    cells = tree / "data" / "cells"
    cells_written(cells, "answers", {"last": both(1.0)})
    checks = checked(tree, declaration, files_of(stated(cells, ["last"], ["last"], ["answers"])))
    committed(tree, "another lock", {"uv.lock": "second\n"}, pushed=False)
    later = opened(declaration, tree=tree, logged=False)

    assert later.changed == ("uv.lock",)
    with pytest.raises(HeldUnreadError, match=r"uv\.lock.* changed since .* --amended"):
        readable(later, checks)
    checks = checked(tree, declaration, files_of(stated(cells, ["last"], ["last"], ["answers"])))
    assert readable(later, checks, amended="a pin moved") == []


def test_a_check_and_the_reading_after_it_leave_the_log_a_reading_cannot_be_made_past(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = cloned(tmp_path)
    monkeypatch.chdir(tree)
    monkeypatch.setattr(
        cold_start_reading, "read_for_a_loss", lambda d: read_for_a_loss(d, tree=tree)
    )
    cells, kinds, parts = covered(tree / "data" / "report" / "l60c")
    rows = rows_text("data/report/l60c/cells", ["trees", "sparse"], parts, kinds)
    # A second row, read beside the family on a part no start falls in.
    none = cells.parent / "cells-none"
    none.mkdir()
    for path in cells.iterdir():
        (none / path.name).write_text(path.read_text().splitlines()[0] + "\n")
    beside = rows_text("data/report/l60c/cells-none", ["trees"], parts, kinds)
    rows += beside.removeprefix("resamples = 200\n").replace(
        'name = "a row"', 'name = "a row, a part"\nverdict = false'
    )
    committed(tree, "the rows", {str(ROWS): rows})
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})
    asked = argparse.Namespace(
        opened_by=declaration, run=tree, drop=None, because=None, amended=None, resumed=None
    )

    def no_run(run: Path, at: Path) -> list[str]:
        return []

    # Cells that say nothing of their opening are no part of the reading.
    out = tree / "data" / "report" / "l60c" / "read"
    with pytest.raises(SystemExit):
        check(asked, tree, run_checks=no_run)
    unmarked = json.loads((out / "checks.json").read_text())["broken"]
    assert "data/report/l60c/cells: not opened under this declaration" in unmarked
    for directory in (cells, none):
        mark(directory, opened(declaration, tree=tree, logged=False))
    # A member under its share stops the check; dropped by the rule, the check passes.
    with pytest.raises(SystemExit):
        check(asked, tree, run_checks=no_run)
    refused = json.loads((out / "checks.json").read_text())
    assert (refused["passed"], refused["files"]) == (False, {})
    assert not any("not opened" in reason for reason in refused["broken"])
    # A member is dropped by its cells, farm and name, and in words.
    asked.drop = ["cells:farm:sparse"]
    with pytest.raises(SystemExit, match="--because WORDS"):
        check(asked, tree, run_checks=no_run)
    asked.drop, asked.because = ["farm:sparse"], "the member reads one turbine"
    with pytest.raises(SystemExit, match="CELLS:FARM:MEMBER"):
        check(asked, tree, run_checks=no_run)
    asked.drop = ["cells:farm:sparse"]
    check(asked, tree, run_checks=no_run)
    # The part that cannot be read stops nothing: it is named, and left unread.
    empty = "farm in cells-none: answers-farm-N2.csv holds no cell"
    assert json.loads((out / "checks.json").read_text())["unread"] == {"a row, a part": empty}
    assert f"left unread beside the family: a row, a part ({empty})" in capsys.readouterr().out
    read(asked, tree)

    said = capsys.readouterr().out
    assert "| a row | against the bar | 2 |" in said
    assert f"left unread beside the family: a row, a part ({empty})" in said
    with (out / "rows.csv").open(newline="") as handle:
        (row,) = list(csv.DictReader(handle))
    assert row["members"] == "farm: trees"
    log = [json.loads(line) for line in (tree / LOG).read_text().splitlines()]
    assert [line["purpose"] for line in log] == [
        "opened",
        "check",
        "check",
        "check",
        "read",
        "result",
    ]
    assert log[4]["dropped"] == ["cells:farm:sparse"]
    assert log[4]["unread"] == ["a row, a part"]
    assert log[5]["result"] == hashlib.sha256((out / "rows.csv").read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="it is read once"):
        read(asked, tree)
    # The second count reads the rows as the reading did, the dropped member left out.
    opening = opened(declaration, tree=tree, logged=False)
    assert read_rows_of(out, opening) == [row]
    declared_rows = tomllib.loads((tree / ROWS).read_text())
    again = counted(declared_rows, {("cells", "farm", "sparse")}, ["a row, a part"])
    assert differing(again, [row]) == []
    # Rows that are not the reading's result are not counted again, nor a directory without any.
    with pytest.raises(SystemExit, match="holds no reading to count again"):
        read_rows_of(tree / "data", opening)
    (out / "rows.csv").write_text((out / "rows.csv").read_text().replace("farm: trees", "farm: x"))
    with pytest.raises(SystemExit, match="no reading whose result these rows are"):
        read_rows_of(out, opening)
    # Elsewhere than the tree's root the rows' paths would lead nowhere.
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="run from"):
        check(asked, tree, run_checks=no_run)


def kelmarsh_cells(cells: Path, kind: str, name: str, error: float) -> None:
    """A kind's files for Kelmarsh's two turbines held unread, on every temperature of theirs."""
    cells_written(
        cells,
        kind,
        {name: {"2": error, "6": error}},
        farm="kelmarsh",
        turbines=("2", "6"),
        channels=len(SENVION_CHANNELS.targets),
    )


def test_a_row_is_read_a_farm_at_a_time_with_each_seed_and_each_group_of_temperatures(
    tmp_path: Path,
) -> None:
    cells = tmp_path / "held"
    kelmarsh_cells(cells, "answers", "last", 1.0)
    kelmarsh_cells(cells, "trees", "trees", 0.5)
    kelmarsh_cells(cells, "a1", "s1_x_nbm_own", 0.4)
    kelmarsh_cells(cells, "a2", "s2_x_nbm_own", 0.2)
    kelmarsh_cells(cells, "a3", "s1_y_nbm_own", 0.3)
    kinds = ["answers", "trees", "a1", "a2", "a3"]
    parts = ["s1_x_nbm_own", "s2_x_nbm_own", "s1_y_nbm_own"]
    text = rows_text(cells, ["trees"], parts, kinds).replace('farm = "farm"', 'farm = "kelmarsh"')

    found = farms_read(Rows.parsed(text))

    def loss(error: float, channels: list[int]) -> float:
        return sum((error + channel) ** 2 for channel in channels) / len(channels)

    every = list(range(len(SENVION_CHANNELS.targets)))
    by_reading = {(line["set"], line["of"]): line for line in found}
    groups = [f"group: {name}" for name, _ in SENVION_CHANNELS.groups]
    assert {reading for reading, _ in by_reading} == {"first month", *groups}
    assert len(found) == 3 * (1 + len(groups))
    assert {(line["row"], line["comparison"], line["turbines"]) for line in found} == {
        ("a row", "against the bar", "held")
    }
    # The answer is the mean of its seeds' parts; a seed alone is read beside it.
    for of, error in (
        ("fit_nbm_own", 0.3),
        ("fit_nbm_own, seed 1", 0.35),
        ("fit_nbm_own, seed 2", 0.2),
    ):
        ratio = float(str(by_reading["first month", of]["ratio"]))
        assert ratio == pytest.approx(loss(error, every) / loss(0.5, every), rel=1e-6)
    name, members = SENVION_CHANNELS.groups[0]
    within = [SENVION_CHANNELS.targets.index(member) for member in members]
    ratio = float(str(by_reading[f"group: {name}", "fit_nbm_own"]["ratio"]))
    assert ratio == pytest.approx(loss(0.3, within) / loss(0.5, within), rel=1e-6)
    # A part cut from the whole is a row of its own already, and is not read again here.
    assert farms_read(Rows.parsed(text.replace(str(cells), str(tmp_path / "held-2023")))) == []
    assert seeds_of(["c471_352000_nbm", "c472_352000_nbm", "c471_368000_nbm"]) == {
        "1": ("c471_352000_nbm", "c471_368000_nbm"),
        "2": ("c472_352000_nbm",),
    }


def test_the_farms_are_read_beside_the_reading_only_once_the_log_holds_its_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tree = cloned(tmp_path)
    monkeypatch.chdir(tree)
    out = tree / "data" / "report" / "l60c" / "read"
    cells = tree / "data" / "report" / "l60c" / "cells" / "held"
    kelmarsh_cells(cells, "answers", "last", 1.0)
    kelmarsh_cells(cells, "trees", "trees", 0.5)
    kelmarsh_cells(cells, "a1", "s1_x", 0.4)
    stated_rows = rows_text(
        "data/report/l60c/cells/held", ["trees", "gone"], ["s1_x"], ["answers", "trees", "a1"]
    ).replace('farm = "farm"', 'farm = "kelmarsh"')
    committed(tree, "the rows", {str(ROWS): stated_rows})
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})
    asked = argparse.Namespace(opened_by=declaration)
    opening = opened(declaration, tree=tree)

    with pytest.raises(SystemExit, match="the log holds no reading"):
        read_farms(asked, tree)
    out.mkdir(parents=True)
    # A member the check dropped is left out here as in the reading.
    counted_files = digests(sorted(cells.glob("*.csv")))
    checks = {
        "declaration": declaration,
        "files": counted_files,
        "dropped": [["held", "kelmarsh", "gone"]],
        "dropped_in_parts": [],
    }
    record(opening, {"purpose": "read"})
    record(opening, {"purpose": "result", "result": "0"})
    # The farms are read on the files the reading's check counted, and on no others.
    moved = dict(counted_files, **{next(iter(counted_files)): "sha256:another"})
    (out / "checks.json").write_text(json.dumps(checks | {"files": moved}))
    with pytest.raises(SystemExit, match="1 files changed since the reading's check"):
        read_farms(asked, tree)
    (out / "checks.json").write_text(json.dumps(checks))
    read_farms(asked, tree)

    with (out / "farms.csv").open(newline="") as handle:
        lines = list(csv.DictReader(handle))
    assert {line["of"] for line in lines} == {"fit_nbm_own", "fit_nbm_own, seed 1"}
    assert "| a row | against the bar | held |" in capsys.readouterr().out
    last = json.loads((tree / LOG).read_text().splitlines()[-1])
    assert (last["purpose"], last["rows"]) == ("farms", len(lines))


def test_cells_of_opened_turbines_are_counted_before_the_reading_and_read_only_by_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree, declaration = declared_tree(tmp_path)
    opening = opened(declaration, tree=tree)
    monkeypatch.setattr(
        cold_start_reading, "read_for_a_loss", lambda d: read_for_a_loss(d, tree=tree)
    )
    cells = tree / "data" / "cells"
    cells_written(
        cells, "answers", {"last": both(1.0)}, farm="hill_of_towie", turbines=("T11", "T02")
    )
    mark(cells, opening)

    # A part cut from them is theirs too.
    cut(cells, tree / "data" / "cells-works", HILL_OF_TOWIE, PARTS["works"][2])
    assert (tree / "data" / "cells-works" / SIDECAR).read_bytes() == (cells / SIDECAR).read_bytes()
    assert len(verdict_days(cells, "hill_of_towie", ["answers"], counted=True)) == 3
    for directory in (cells, tree / "data" / "cells-works"):
        with pytest.raises(HeldUnreadError, match="the declared reading reads them first"):
            verdict_days(directory, "hill_of_towie", ["answers"])
    record(opening, {"purpose": "read"})
    assert len(verdict_days(cells, "hill_of_towie", ["answers"])) == 3


def test_a_rehearsal_runs_each_fit_shorter_and_keeps_the_answers_names(tmp_path: Path) -> None:
    (fit,) = (line for line in fit_lines() if line.startswith("h-w-1 "))
    (answer,) = (a for a in answers() if (a.name, a.farm, a.cells) == ("s1_480000", KELMARSH, HELD))

    short = rehearsed(fit, 8000)
    assert "--steps 8 --save-every 1 --seed 1" in short
    assert "--compile" not in short
    line = rehearsed(answer.line(), 8000)
    assert "--checkpoint checkpoint-60 --named s1_480000" in line
    assert line.endswith("answers/held/s1_480000-kelmarsh-all.csv")
    assert rehearsed(fit, 1) == fit
    with pytest.raises(ValueError, match="8000 steps are no multiple of 16000"):
        rehearsed(fit, 16000)
    main(["plan", "--out", str(tmp_path), "--rehearsal", "8000"])
    lines = (tmp_path / "answers.txt").read_text().splitlines()
    # The anchors answer with validation's adapters, whatever the rehearsal shortens.
    assert sum("checkpoint-64000" in line for line in lines) == 3
    assert "--steps 64 --save-every 2" in (tmp_path / "fits.txt").read_text()
