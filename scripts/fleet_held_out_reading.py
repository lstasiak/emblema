r"""The one reading of the turbines and years held unread: what is fitted, answered and read.

A fine-tuned forecaster is read once on six turbines of Kelmarsh and Penmanshiel and ten of
Hill of Towie that nothing read, on starts of 2023 and 2024. This module holds that reading as
data, so that one definition names the fits, the answers of each kept adapter, the members of
each bar and the rows, and writes them out:

    uv run scripts/fleet_held_out_reading.py plan --out DIR
    uv run scripts/fleet_held_out_reading.py rows

``plan`` writes ``fits.txt`` and ``answers.txt``, a piece a line as ``adaptation_cell.py``
takes them: fourteen fits, none of which reads a turbine or an hour held unread, and each kept
adapter's answers for the cells of the farms it may answer, as a new turbine's or a new
farm's. With ``--rehearsal N``, for a rehearsal on stand-ins, every fit runs N times shorter
and uncompiled, and the answers keep their names. ``rows`` prints the declared rows as
``fleet_crossed_reading.py`` reads them; the file kept in the repository,
``fleet_held_out_rows.toml``, is that print, and the reading reads the file.

    uv run scripts/fleet_held_out_reading.py records
    uv run scripts/fleet_held_out_reading.py cells [--run RUN]
    uv run scripts/fleet_held_out_reading.py check --run RUN --opened-by COMMIT
    uv run scripts/fleet_held_out_reading.py read --opened-by COMMIT
    uv run scripts/fleet_held_out_reading.py farms --opened-by COMMIT

``records`` writes ``fleet_held_out_fits.json``, each fit's record and the digest of the series
it reads, built with no model from the turbines read; the run's fits are held to it. ``cells``
writes each farm's cells of the three days as the one file a card answers; with the run, it
lays the run's answers beside the cells, split by day. ``check`` cuts the parts read beside
the family and reads counts alone, before any loss: the run's fits, sessions and anchors, the
months each turbine held unread holds, every answer's and every bar member's cells, and the
digest of every file the reading will open. Where a bar's member stops it and the cause is the
data, ``--drop CELLS:FARM:MEMBER --because WORDS`` takes the member from the bar, in the log.
``read`` is the one reading, behind the door and a check that passed; ``--amended WORDS`` and
``--resumed WORDS`` are how it reads on after a change of code or a reading cut short.
``farms`` follows it and is read beside it: each row a farm at a time, by the interval over
whole starts as validation read a farm, each seed alone, and each group of temperatures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.catalog.adapters.readers.greenbyte import GreenbyteCorpusReader  # noqa: E402
from scripts.cold_start_reading import Day, pooled  # noqa: E402
from scripts.fleet_adaptation import FitRecord  # noqa: E402
from scripts.fleet_adaptation_reading import (  # noqa: E402
    by_channels,
    compared,
    verdict_days,
    with_means,
)
from scripts.fleet_cold_start_cells import FIRST_MONTH, VERDICT_DAYS  # noqa: E402
from scripts.fleet_cold_start_reading import (  # noqa: E402
    COMPARISON_COLUMNS,
    NBM_ALONE,
    OWN_HISTORY,
    without_standing,
)
from scripts.fleet_crossed_reading import (  # noqa: E402
    HELD_LAYOUTS,
    ROW_COLUMNS,
    UNIT_COLUMNS,
    Group,
    Rows,
    first_month,
    month_of,
    rows_read,
)
from scripts.fleet_held_out import (  # noqa: E402
    SIDECAR,
    HeldUnreadError,
    Opening,
    ever,
    logged,
    opened,
    opening_of,
    record,
    recorded,
)
from scripts.fleet_history_answers import SUFFIXES  # noqa: E402
from scripts.fleet_hours import HELD_UNREAD, ORIGIN, READ_UNTIL, parsed_axis  # noqa: E402
from scripts.fleet_hours import SENVION as SENVION_CHANNELS  # noqa: E402
from scripts.fleet_hours import SIEMENS as SIEMENS_CHANNELS  # noqa: E402
from scripts.fleet_tree_answers import scored_apart, scores_of  # noqa: E402
from scripts.forecaster_pins import pinned  # noqa: E402
from scripts.hill_of_towie_hours import TURBINES  # noqa: E402
from scripts.history_forecast_reading import markdown, write  # noqa: E402

ROWS = Path("scripts/fleet_held_out_rows.toml")
FITS = Path("scripts/fleet_held_out_fits.json")
# The least share of the zero-shot model's cells an answer and a bar's member give, and the
# least share of them an adapter answers otherwise than that model.
ANSWERED, MEMBER, APPLIED = 0.99, 0.95, 0.99
# How far an anchor may lie from its answer on validation cells: on every cell, or on a card of
# another kind on all but two windows a farm and within the wider bound everywhere.
AGREE, ELSEWHERE_WINDOWS, ELSEWHERE_MOST = 1e-3, 2, 0.05
CARDS = ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100")
KEY = ("window", "axis", "channel")
# The run's files, under ``data/report`` here and under the inputs' root on a card.
RUN = "l60c"
SEEDS = (1, 2)
EVERY = 16_000
# The steps a farm of the same maker is answered at by the other's fit, and the steps read
# beside; the fit on two farms for the third, kept every 8,000 to 64,000, read at 16,000.
NEW_FARM_STEPS, NEW_FARM_BESIDE = 256_000, 128_000
ACROSS_STEPS, ACROSS_EVERY, ACROSS_READ = 64_000, 8_000, 16_000
# The arms fitted on a farm's own turbines: the hours a draw reads at most, and the rung read.
ARMS = {"s": (720, "nbm_own"), "c47": (47, "nbm")}
TREE = "fleet_nbm_trees"
TREES_CUT = f"{TREE}_until{READ_UNTIL.year}"
OTHER_FARM = f"other_farm_nbm_trees_until{READ_UNTIL.year}"
ZERO_SHOT = "chronos2"
HELD, KNOWN = "held", "known"
RECIPE = (
    "--mode lora --rank 8 --learning-rate 1e-4 --batch 128 --schedule constant "
    "--steps {steps} --save-every {every} --compile --seed {seed}"
)
# The last day of the works that replaced a turbine's blades, by the publisher's table of
# install dates. Every turbine's works began before the years held unread.
WORKS_ENDED = {
    "T01": date(2022, 8, 1),
    "T02": date(2022, 7, 28),
    "T03": date(2022, 8, 14),
    "T04": date(2022, 9, 10),
    "T05": date(2022, 7, 22),
    "T06": date(2023, 4, 15),
    "T07": date(2023, 5, 25),
    "T08": date(2022, 9, 21),
    "T09": date(2022, 10, 3),
    "T10": date(2023, 4, 26),
    "T11": date(2023, 5, 18),
    "T12": date(2023, 5, 9),
    "T13": date(2021, 9, 29),
    "T14": date(2022, 10, 3),
    "T15": date(2023, 5, 26),
    "T16": date(2023, 4, 15),
    "T17": date(2022, 8, 27),
    "T18": date(2022, 9, 21),
    "T19": date(2022, 8, 23),
    "T20": date(2023, 4, 20),
    "T21": date(2022, 9, 1),
}
# The publisher's tuning campaign, by the record's description: the day it began on each of
# the nine turbines it was tested on, and its last day on all of them.
CAMPAIGN_BEGAN = {
    **dict.fromkeys(("T02", "T03", "T06", "T08", "T09", "T13", "T16", "T20"), date(2024, 3, 14)),
    "T21": date(2024, 5, 2),
}
CAMPAIGN_ENDED = date(2024, 8, 31)


@dataclass(frozen=True)
class Farm:
    """A farm of the reading: where its read turbines lie, and what a fit of it runs to.

    Attributes:
        name: The farm, as its hourly means and its fits name it.
        short: The letter its fits' labels begin with.
        read: Its read turbines' hourly means, under the run's root.
        turbines: Every turbine it has.
        steps: The steps its own fits run to.
    """

    name: str
    short: str
    read: str
    turbines: tuple[str, ...]
    steps: int

    @property
    def held(self) -> tuple[str, ...]:
        """The turbines held unread, which the reading reads as new."""
        return tuple(t for t in self.turbines if t in HELD_UNREAD)

    @property
    def known(self) -> tuple[str, ...]:
        """The turbines read before the years held unread."""
        return tuple(t for t in self.turbines if t not in HELD_UNREAD)

    def hours_of(self, cells: str) -> str:
        """Its turbines' hours of the years held unread: those held, or those known."""
        return f"{RUN}/hourly-{cells}/{self.name}"

    def scores(self, cells: str | None = None) -> str:
        """What scored its read turbines' hours, or those of the years held unread.

        A publication's manifest, or the file of statistics of a farm read from its files.
        """
        if self in SENVION:
            if cells is None:
                return f"{Path(self.read).parent.parent}/manifest-{self.name}.json"
            return f"{RUN}/publish/manifest-{self.name}-{'held' if cells == HELD else 'read'}.json"
        return f"{self.read if cells is None else self.hours_of(cells)}/statistics.json"


KELMARSH = Farm(
    "kelmarsh",
    "k",
    "l60b/fix/hourly/kelmarsh",
    GreenbyteCorpusReader.KELMARSH.turbines,
    512_000,
)
PENMANSHIEL = Farm(
    "penmanshiel",
    "p",
    "l60b/fix/hourly/penmanshiel",
    GreenbyteCorpusReader.PENMANSHIEL.turbines,
    512_000,
)
HILL_OF_TOWIE = Farm(
    "hill_of_towie",
    "h",
    "l63/hourly/hill_of_towie",
    TURBINES,
    384_000,
)
FARMS = (KELMARSH, PENMANSHIEL, HILL_OF_TOWIE)
# The two farms of one maker, which name their channels alike.
SENVION = (KELMARSH, PENMANSHIEL)


def other_of(farm: Farm) -> Farm:
    """The other farm of a Senvion farm's maker."""
    (other,) = (f for f in SENVION if f is not farm)
    return other


def last_three(steps: int, every: int = EVERY) -> tuple[int, ...]:
    """The steps of the last three kept adapters of a fit read at ``steps``."""
    return (steps - 2 * every, steps - every, steps)


@dataclass(frozen=True)
class Answer:
    """One kept adapter's answers for a farm's cells.

    Attributes:
        name: What the answers are called: the arm, the seed and the steps.
        farm: The farm whose cells are answered.
        role: How those cells are read, as ``fleet_adaptation.ROLES`` names it.
        fit: The label of the fit whose adapter answers.
        steps: The adapter's steps.
        cells: The cells answered: the turbines held unread, or those known.
    """

    name: str
    farm: Farm
    role: str
    fit: str
    steps: int
    cells: str = HELD

    def line(self) -> str:
        """The piece that makes the answers."""
        label = f"{self.name}-{self.farm.name}-{self.cells}"
        return (
            f"{label} answer --hourly @IN@/{self.farm.hours_of(self.cells)} "
            f"--farm {self.farm.name} --as {self.role} "
            f"--cells @IN@/{RUN}/cells/{self.cells}/answers-{self.farm.name}-all.csv "
            f"--fits @OUT@/fits/{self.fit} --checkpoint checkpoint-{self.steps} "
            f"--named {self.name} "
            f"--out @OUT@/answers/{self.cells}/{self.name}-{self.farm.name}-all.csv"
        )


def fit_lines(prefix: str = "@IN@") -> list[str]:
    """The fourteen fits, a piece a line: none reads a turbine or an hour held unread.

    A farm's own fits read every one of its read turbines before the years held unread and
    answer those kept from them; the fit on draws of 47 to 720 hours answers the other farm of
    the maker too, as a farm new to it. The third farm is answered as new by a fit on the two.
    """
    cut = READ_UNTIL.isoformat()
    lines = []
    for farm in FARMS:
        for arm, (context, _) in ARMS.items():
            answered = list(farm.held)
            if arm == "s" and farm in SENVION:
                answered += other_of(farm).turbines
            for seed in SEEDS:
                label = f"{farm.short}-{arm}-{seed}"
                recipe = RECIPE.format(steps=farm.steps, every=EVERY, seed=seed)
                lines.append(
                    f"{label} fit --farm {farm.name} --hourly {prefix}/{farm.read} --whole "
                    f"--answers {' '.join(answered)} --context {context} --arm {arm}{seed} "
                    f"--until {cut} {recipe} --out @OUT@/fits/{label}"
                )
    third = HILL_OF_TOWIE
    for seed in SEEDS:
        label = f"{third.short}-w-{seed}"
        others = " ".join(f"--other {f.name} {prefix}/{f.read}" for f in SENVION)
        draws = " ".join(f"{f.name}=1/2" for f in SENVION)
        recipe = RECIPE.format(steps=ACROSS_STEPS, every=ACROSS_EVERY, seed=seed)
        lines.append(
            f"{label} fit --farm {third.name} --hourly {prefix}/{third.read} {others} "
            f"--draws {draws} --answers {' '.join(third.turbines)} --context 720 "
            f"--arm w{seed} --until {cut} {recipe} --out @OUT@/fits/{label}"
        )
    return lines


def answers() -> list[Answer]:
    """Every kept adapter's answers the reading reads, on the turbines held and those known."""
    out = []
    for farm in FARMS:
        for arm in ARMS:
            for seed in SEEDS:
                fit = f"{farm.short}-{arm}-{seed}"
                out += [
                    Answer(f"{arm}{seed}_{steps}", farm, "new-turbine", fit, steps)
                    for steps in last_three(farm.steps)
                ]
    for farm in SENVION:
        for seed in SEEDS:
            fit = f"{other_of(farm).short}-s-{seed}"
            # The steps read beside are read on the turbines held unread alone.
            for cells, read_at in (
                (HELD, NEW_FARM_BESIDE),
                (HELD, NEW_FARM_STEPS),
                (KNOWN, NEW_FARM_STEPS),
            ):
                out += [
                    Answer(f"o{seed}_{steps}", farm, "new-farm", fit, steps, cells)
                    for steps in last_three(read_at)
                ]
    for seed in SEEDS:
        fit = f"{HILL_OF_TOWIE.short}-w-{seed}"
        for cells in (HELD, KNOWN):
            out += [
                Answer(f"w{seed}_{steps}", HILL_OF_TOWIE, "new-farm", fit, steps, cells)
                for steps in range(ACROSS_EVERY, ACROSS_STEPS + 1, ACROSS_EVERY)
            ]
    return out


def tuned(farm: Farm) -> tuple[str, ...]:
    """The farm's trees as they are and tuned: slower, with gaps, with another farm beside."""
    beside = ("both",) if farm in SENVION else ("beside_p", "beside_k")
    return (TREES_CUT, *(f"{TREES_CUT}_{v}" for v in ("slow", "gaps", *beside)))


def with_history(farm: Farm) -> tuple[str, ...]:
    """The tuned trees and the corrections by the turbine's own hours, as validation read them.

    The plain trees are corrected on every farm; beside them the variant with the other farm
    on Kelmarsh, and the one with gaps on the two other farms.
    """
    extra = "both" if farm is KELMARSH else "gaps"
    return (
        *tuned(farm),
        *(f"{TREES_CUT}{s}" for s in SUFFIXES),
        *(f"{TREES_CUT}_{extra}{s}" for s in SUFFIXES),
    )


def without_the_farm(farm: Farm) -> tuple[str, ...]:
    """The best answer that reads no turbine of the farm: its own hours, and other farms' trees.

    A Senvion farm is answered by the other's trees; the third farm by the trees of each of
    the two and of both, through the makers' counterparts. Each with its corrections.
    """
    variants = ("",) if farm in SENVION else ("_p", "_k", "_kp")
    trees = tuple(f"{OTHER_FARM}{v}{s}" for v in variants for s in ("", *SUFFIXES))
    return (*NBM_ALONE, *trees)


def tree_kinds(farm: Farm, row: str) -> tuple[str, ...]:
    """The files of trees a row's bar is read from, by their prefix beside the cells."""
    if row == "new-farm":
        if farm in SENVION:
            return ("trees-other-history",)
        return ("trees-from-p", "trees-from-k", "trees-from-kp")
    if farm is KELMARSH:
        return ("trees-history", "trees-slow", "trees-gaps", "trees-both-history")
    if farm is PENMANSHIEL:
        return ("trees-history", "trees-slow", "trees-gaps-history", "trees-both")
    return ("trees-history", "trees-slow", "trees-gaps-history", "trees-beside-p", "trees-beside-k")


@dataclass(frozen=True)
class Side:
    """One farm's side of a comparison, before it is written as a table of the rows' file."""

    farm: Farm
    of: str
    parts: tuple[str, ...]
    against: tuple[str, ...]
    kinds: tuple[str, ...]

    def written(self, cells: str) -> str:
        rung = self.of.rsplit("_nbm", 1)[1]
        kinds = (*self.kinds, *(part.removesuffix(f"_nbm{rung}") for part in self.parts))
        return (
            "[[row.comparison.group]]\n"
            f'farm = "{self.farm.name}"\n'
            f'hourly = "data/report/{self.farm.hours_of(cells.split("-")[0])}"\n'
            f'cells = "data/report/{RUN}/cells/{cells}"\n'
            f"kinds = {quoted(kinds)}\n"
            f'of = "{self.of}"\n'
            f"against = {quoted(self.against)}\n"
            "[row.comparison.group.means]\n"
            f"{self.of} = {quoted(self.parts)}\n"
        )


def quoted(names: Sequence[str]) -> str:
    return "[" + ", ".join(f'"{name}"' for name in names) + "]"


def mean_of(arm: str, steps: Sequence[int], rung: str) -> tuple[str, tuple[str, ...]]:
    """An answer read as a mean and the answers it is the mean of, the seeds' at each step."""
    parts = tuple(f"{arm}{seed}_{at}_{rung}" for seed in SEEDS for at in steps)
    return f"{arm}_{steps[-1]}_{rung}", parts


def new_turbine(farm: Farm, arm: str) -> Side:
    """A farm's turbines read as new within it, on one arm: the answer and its bar."""
    _, rung = ARMS[arm]
    of, parts = mean_of(arm, last_three(farm.steps), rung)
    bar = with_history(farm) if arm == "s" else tuned(farm)
    return Side(farm, of, parts, bar, ("answers", ZERO_SHOT, *tree_kinds(farm, "new-turbine")))


def new_farm(farm: Farm, steps: Sequence[int], *, zero_shot: bool) -> Side:
    """A farm read as new, by a fit on its maker's other farm or on the other maker's two."""
    arm = "o" if farm in SENVION else "w"
    of, parts = mean_of(arm, steps, "nbm_own")
    bar = (f"{ZERO_SHOT}_nbm_own",) if zero_shot else without_the_farm(farm)
    kinds = ("answers", "local", ZERO_SHOT, *tree_kinds(farm, "new-farm"))
    return Side(farm, of, parts, bar, kinds)


@dataclass(frozen=True)
class Declared:
    """A declared row: its name, its comparisons by name, and whether it carries a verdict."""

    name: str
    comparisons: tuple[tuple[str, tuple[Side, ...]], ...]
    verdict: bool = True

    def written(self, cells: str = HELD, *, within: str = "") -> str:
        """The row as the rows' file states it; ``within`` names a part of the cells read beside."""
        name = f"{self.name}, {within}" if within else self.name
        lines = [f'[[row]]\nname = "{name}"\n']
        if within or not self.verdict:
            lines.append("verdict = false\n")
        for comparison, sides in self.comparisons:
            lines.append(f'[[row.comparison]]\nname = "{comparison}"\n')
            lines += [side.written(cells) for side in sides]
        return "".join(lines)


HISTORY_BAR = "against the farm's trees, tuned or with the turbine's history"
TUNED_BAR = "against the farm's trees, tuned"
FARM_BAR = "against the best answer that reads no turbine of the farm"
ZERO_BAR = "against the zero-shot model"


def new_farm_row(name: str, farms: Sequence[Farm], steps: Sequence[int]) -> Declared:
    return Declared(
        name,
        tuple(
            (bar, tuple(new_farm(farm, steps, zero_shot=zero) for farm in farms))
            for bar, zero in ((FARM_BAR, False), (ZERO_BAR, True))
        ),
    )


def family() -> tuple[Declared, ...]:
    """The rows that carry the verdict, and the row from 47 hours read beside them."""
    third = (HILL_OF_TOWIE,)
    return (
        Declared(
            "a new turbine from the start",
            ((HISTORY_BAR, tuple(new_turbine(farm, "s") for farm in SENVION)),),
        ),
        Declared(
            "a new turbine from 47 hours",
            ((TUNED_BAR, tuple(new_turbine(farm, "c47") for farm in SENVION)),),
            verdict=False,
        ),
        new_farm_row("a new farm of the same maker", SENVION, last_three(NEW_FARM_STEPS)),
        new_farm_row("a farm of another maker read as new", third, (ACROSS_READ,)),
        Declared(
            "a new turbine of the other maker's farm from the start",
            ((HISTORY_BAR, (new_turbine(HILL_OF_TOWIE, "s"),)),),
        ),
        Declared(
            "a new turbine of the other maker's farm from 47 hours",
            ((TUNED_BAR, (new_turbine(HILL_OF_TOWIE, "c47"),)),),
        ),
    )


Days = tuple[date, date]
Keep = Callable[[str, date], bool]


def works_of(turbine: str) -> Days:
    """The days of the years held unread on which the turbine's blades were being replaced."""
    return date.min, WORKS_ENDED[turbine]


def campaign_of(turbine: str) -> Days | None:
    """The days the tuning campaign ran on the turbine, or nothing where it did not."""
    began = CAMPAIGN_BEGAN.get(turbine)
    return None if began is None else (began, CAMPAIGN_ENDED)


def intervened(days_of: Callable[[str], Days | None], farm: Farm) -> tuple[Keep, Keep]:
    """The starts read wholly within an intervention on their turbine, and those beside them.

    A start's first month reads its turbine from the start to day 30. Beside are the same
    starts on the farm's turbines held unread whose first month no day of the intervention
    touches: the same weeks without it. A start that reads both lies in neither.
    """

    def read(start: date) -> Days:
        return start, start + timedelta(days=FIRST_MONTH - 1)

    def within(turbine: str, start: date) -> bool:
        days, (first, last) = days_of(turbine), read(start)
        return days is not None and days[0] <= first and last <= days[1]

    def beside(turbine: str, start: date) -> bool:
        days, (first, last) = days_of(turbine), read(start)
        clear = days is None or last < days[0] or days[1] < first
        return clear and any(within(other, start) for other in farm.held)

    return within, beside


# The parts of the cells every row is read within beside the family, by the directory's
# suffix: what the part is called, the farms it is cut for, and the starts it keeps.
Part = tuple[str, tuple[Farm, ...], Keep]
WORKS, WORKS_BESIDE = intervened(works_of, HILL_OF_TOWIE)
CAMPAIGN, CAMPAIGN_BESIDE = intervened(campaign_of, HILL_OF_TOWIE)
PARTS: dict[str, Part] = {
    "2023": ("the starts of 2023", FARMS, lambda _, start: start.year == 2023),
    "2024": ("the starts of 2024", FARMS, lambda _, start: start.year == 2024),
    "works": ("the starts within the works on a turbine's blades", (HILL_OF_TOWIE,), WORKS),
    "works-beside": (
        "the same starts on the turbines whose works had ended",
        (HILL_OF_TOWIE,),
        WORKS_BESIDE,
    ),
    "campaign": ("the starts within the tuning campaign", (HILL_OF_TOWIE,), CAMPAIGN),
    "campaign-beside": (
        "the same starts on the turbines out of the tuning campaign",
        (HILL_OF_TOWIE,),
        CAMPAIGN_BESIDE,
    ),
}


def beside() -> list[str]:
    """The rows read beside the family, each written as the rows' file states it."""
    rows = family()
    third = (HILL_OF_TOWIE,)
    out = [
        new_farm_row(
            "a new farm of the same maker, at 128,000 steps", SENVION, last_three(NEW_FARM_BESIDE)
        ).written(within="beside"),
        new_farm_row(
            "a farm of another maker read as new, the mean of six",
            third,
            last_three(ACROSS_READ + ACROSS_EVERY, ACROSS_EVERY),
        ).written(within="beside"),
        rows[2].written(KNOWN, within="the turbines read before"),
        rows[3].written(KNOWN, within="the turbines read before"),
    ]
    for suffix, (called, farms, _) in PARTS.items():
        for row in rows:
            read = {side.farm for _, sides in row.comparisons for side in sides}
            if read <= set(farms):
                out.append(row.written(f"{HELD}-{suffix}", within=called))
    return out


def rows_file() -> str:
    """The declared rows and the settings they are read by, as the repository keeps them."""
    head = (
        "# The one reading of the turbines and years held unread, as\n"
        "# scripts/fleet_held_out_reading.py declares it: written by its `rows`, read by\n"
        "# scripts/fleet_crossed_reading.py. Changed by hand it no longer matches, and a test\n"
        "# says so.\n"
        "resamples = 10000\n"
        "seed = 1\n"
        "alpha = 0.025\n"
        "least_gain = 0.8\n"
        "repeat_spread = 0.026\n"
        "repeats = 2\n"
    )
    return "\n".join([head, *(row.written() for row in family()), *beside()])


# The anchors: an adapter of validation answering validation cells again, on the run's
# machine, against the answers it gave then. By farm: the fit, its cells, and those answers.
ANCHORS = {
    KELMARSH: (
        "l60b/a/fits/k-s-1",
        "l60b/fold0b/answers-kelmarsh-all.csv",
        "l60b/rehearsal/steps/results/answers/anchor_s1_64000-kelmarsh-all.csv",
    ),
    PENMANSHIEL: (
        "l60b/a/fits/p-s-1",
        "l60b/fold0b/answers-penmanshiel-all.csv",
        "l60b/rehearsal/steps/results/answers/anchor_s1_64000-penmanshiel-all.csv",
    ),
    HILL_OF_TOWIE: (
        "l64a/hot/session/fits/h-s-f2-1",
        "l64b/cells/anchor/answers-hill_of_towie-all.csv",
        "l64a/hot/session/answers/s1_64000-hill_of_towie-all.csv",
    ),
}
ANCHOR = "s1_64000"


def anchor_lines() -> list[str]:
    """Each farm's anchor, a piece a line: read turbines and validation cells alone."""
    return [
        f"anchor-{farm.name} answer --hourly @IN@/{farm.read} --farm {farm.name} "
        f"--as new-turbine --cells @IN@/{cells} --fits @IN@/{fit} "
        f"--checkpoint checkpoint-64000 --named {ANCHOR} "
        f"--out @OUT@/answers/anchor_{ANCHOR}-{farm.name}-all.csv"
        for farm, (fit, cells, _) in ANCHORS.items()
    ]


STEPS = re.compile(r"(--steps |--save-every |checkpoint-)(\d+)")


def rehearsed(line: str, divisor: int) -> str:
    """The piece as a rehearsal on stand-ins runs it: its steps a divisor fewer, uncompiled.

    An answer keeps its name, so the declared rows read a rehearsal's answers unchanged.

    Raises:
        ValueError: If a count of steps is no multiple of the divisor.
    """
    if divisor == 1:
        return line

    def fewer(found: re.Match[str]) -> str:
        steps = int(found[2])
        if steps % divisor:
            raise ValueError(f"{steps} steps are no multiple of {divisor}")
        return f"{found[1]}{steps // divisor}"

    return STEPS.sub(fewer, line).replace(" --compile", "")


def records(
    tree: Path, divisor: int = 1
) -> dict[str, dict[str, object]]:  # pragma: no cover - reads the data
    """Each fit's record and the digest of its series, built with no model from the data read.

    A run's fits are held to the records; the digests are held to the read turbines as the
    check finds them, since a fit writes none of its own.
    """
    out: dict[str, dict[str, object]] = {}
    for line in (rehearsed(line, divisor) for line in fit_lines("data/report")):
        label, _, words = line.partition(" fit ")
        asked = words.replace("@OUT@", f"data/report/{RUN}/run").split()
        done = subprocess.run(
            [sys.executable, "scripts/fleet_chronos2_adapted.py", "series", *asked],
            cwd=tree,
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise SystemExit(f"{label}: {done.stderr.strip().splitlines()[-1]}")
        written, _, counted = done.stdout.rpartition("series ")
        count, _, digest = counted.split()
        out[label] = {"record": json.loads(written), "series": int(count), "digest": digest}
    return out


def read_rows(path: Path) -> tuple[list[str], dict[tuple[str, ...], dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), {tuple(r[k] for k in KEY): r for r in reader}


def all_days(cells: Path, farm: str) -> Path:
    """The farm's cells of the three days as one file, which a card answers in one piece."""
    out = cells / f"answers-{farm}-all.csv"
    columns: list[str] = []
    rows: list[dict[str, str]] = []
    for day in VERDICT_DAYS:
        columns, found = read_rows(cells / f"answers-{farm}-N{day}.csv")
        rows += found.values()
    write(out, columns, rows)
    return out


def split_by_day(answered: Path, cells: Path) -> int:
    """Each ``<name>-<farm>-all.csv`` of ``answered`` beside the cells, a file a day.

    Raises:
        ValueError: If a cell of a day has no answer row, or an answer row is no day's cell.
    """
    files = sorted(answered.glob("*-all.csv"))
    for path in files:
        name, farm = path.stem.removesuffix("-all").rsplit("-", 1)
        columns, rows = read_rows(path)
        taken = 0
        for day in VERDICT_DAYS:
            _, keyed = read_rows(cells / f"answers-{farm}-N{day}.csv")
            missing = [key for key in keyed if key not in rows]
            if missing:
                raise ValueError(f"{path.name}: {len(missing)} cells of day {day} unanswered")
            write(cells / f"{name}-{farm}-N{day}.csv", columns, [rows[key] for key in keyed])
            taken += len(keyed)
        if taken != len(rows):
            raise ValueError(f"{path.name}: {len(rows)} rows, {taken} cells of the three days")
    return len(files)


def cut(cells: Path, out: Path, farm: Farm, keep: Keep) -> int:
    """Every file of the farm's cells with the starts ``keep`` takes alone; the rows kept."""
    out.mkdir(parents=True, exist_ok=True)
    if (cells / SIDECAR).exists():
        # A part of opened turbines' cells is theirs too, and is read as they are.
        (out / SIDECAR).write_bytes((cells / SIDECAR).read_bytes())
    kept = 0
    for path in sorted(cells.glob(f"*-{farm.name}-N*.csv")):
        columns, rows = read_rows(path)
        part = [row for key, row in rows.items() if keep(*parsed_axis(key[1]))]
        write(out / path.name, columns, part)
        kept += len(part)
    return kept


def fits_checked(run: Path, declared: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Why the run's fits are not the declared ones, fitted to their end with every adapter kept.

    A fit's record is the declared one, field for field; an adapter lies at every interval;
    its last state stands at its steps, with finite losses whose last five lie under the first.
    """
    broken = []
    seen = sorted(p.name for p in (run / "fits").iterdir() if (p / "fit.json").exists())
    if seen != sorted(declared):
        broken.append(f"fits {seen}, not {sorted(declared)}")
    for name in seen:
        if name not in declared:
            continue
        fit = run / "fits" / name
        written = json.loads(json.dumps(asdict(FitRecord.read(fit))))
        if written != declared[name]["record"]:
            broken.append(f"{name}: its record is not the declared one")
            continue
        steps, every = int(written["steps"]), int(written["save_every"])
        kept = sorted(int(c.name.split("-")[1]) for c in fit.glob("checkpoint-*"))
        held = all((fit / f"checkpoint-{k}" / "adapter_model.safetensors").exists() for k in kept)
        if kept != list(range(every, steps + 1, every)) or not held:
            broken.append(f"{name}: adapters kept at {len(kept)} steps to {kept[-1:]}")
            continue
        state = json.loads((fit / f"checkpoint-{steps}" / "trainer_state.json").read_text())
        losses = [float(e["loss"]) for e in state["log_history"] if "loss" in e]
        if state["global_step"] != steps or len(losses) < 10 or not all(map(math.isfinite, losses)):
            broken.append(f"{name}: step {state['global_step']} of {steps}, {len(losses)} losses")
        elif not sum(losses[-5:]) < sum(losses[:5]):
            broken.append(f"{name}: its losses did not fall")
    return broken


def sessions(machine: str) -> list[list[str]]:
    """The machine's lines, a list a session, each beginning with its card's ``NAME, N MiB``."""
    out: list[list[str]] = []
    for line in machine.splitlines():
        if line.endswith(" MiB"):
            out.append([])
        if out:
            out[-1].append(line)
    return out


def machine_checked(machine: str) -> tuple[list[str], bool]:
    """Why the run's sessions are not the declared ones, and whether any card was another's kind.

    A session ran on a declared card under the pinned packages; one whose lines name none of
    them, or another torch, was stopped by the cell before it fitted or answered anything, and
    is left out.
    """
    wanted, broken, cards = pinned(), [], []
    for lines in sessions(machine):
        said = {}
        for line in lines:
            words = line.removeprefix("installed: ").split()
            if len(words) == 2 and words[0] in wanted:
                said[words[0]] = words[1].split("+")[0]
        if not said or said.get("torch") != wanted["torch"]:
            continue
        cards.append(lines[0])
        if said != wanted:
            broken.append(f"the session on {lines[0]!r} ran {said}, not {wanted}")
        if not lines[0].startswith(CARDS):
            broken.append(f"the card {lines[0]!r} is none of {CARDS}")
    if not cards:
        broken.append("no session ran under the pinned packages")
    return broken, any(not card.startswith(CARDS[0]) for card in cards)


def anchor_checked(now: Path, then: Path, asked: Path, *, elsewhere: bool) -> list[str]:
    """Why an anchor does not answer the validation cells ``asked`` as it did then.

    Within ``AGREE`` on every cell; where a session ran on a card of another kind, on all but
    ``ELSEWHERE_WINDOWS`` windows and within ``ELSEWHERE_MOST`` everywhere. Every cell asked
    that was answered then is answered again, and no other: an anchor that answers a few of its
    cells says nothing of the rest.
    """
    _, mine = read_rows(now)
    _, theirs = read_rows(then)
    _, cells = read_rows(asked)
    apart: set[tuple[str, str]] = set()
    gap, compared = 0.0, 0
    left = len(mine.keys() - cells.keys())
    for key in cells:
        row = theirs.get(key, {})
        for column in (f"mean_{ANCHOR}_nbm", f"mean_{ANCHOR}_nbm_own"):
            if not row.get(column):
                # A cell validation never answered is no cell of the anchor's.
                continue
            if not mine.get(key, {}).get(column):
                left += 1
                continue
            compared += 1
            off = abs(float(mine[key][column]) - float(row[column]))
            gap = max(gap, off)
            if off > AGREE:
                apart.add((key[0], key[1]))
    held = len(apart) <= ELSEWHERE_WINDOWS and gap <= ELSEWHERE_MOST if elsewhere else not apart
    if not compared or left or not held:
        return [
            f"{now.name}: {compared} cells compared, {gap:.1e} apart, "
            f"{len(apart)} windows past {AGREE}, {left} left"
        ]
    return []


Drop = tuple[str, str, str]


def bar_of(group: Group, day: Day, scope: np.ndarray, dropped: Collection[Drop]) -> list[str]:
    """The bar's members a comparison reads on the scope's cells, as the reading takes them.

    A member dropped by the rule is left out; an answer of the turbine's own hours is a member
    only where it answers every cell of the scope.
    """
    return [
        member
        for member in group.against
        if (group.cells.name, group.farm, member) not in dropped
        and (member not in OWN_HISTORY or np.isfinite(day.answers[member][scope]).all())
    ]


def group_checked(
    row: str, comparison: str, group: Group, dropped: Collection[Drop], *, beside: bool
) -> tuple[list[str], set[Drop]]:
    """Why one farm's side of a comparison cannot be read, and its members under their share.

    A member under its share is a reason, unless ``dropped`` names it; ``beside``, in a part
    read beside the family, it leaves the bar instead.
    """
    at = f"{group.farm} in {group.cells.name}"
    try:
        days = verdict_days(group.cells, group.farm, group.kinds, counted=True)
    except ValueError as refusal:
        # Cells that cannot be laid side by side, or a part no start falls in.
        return [f"{at}: {refusal}"], set()
    day = pooled(days)
    if group.hourly is not None:
        day, _ = without_standing(day, group.hourly)
    rung = group.of.rsplit("_nbm", 1)[1]
    parts = group.means.get(group.of, (group.of,))
    absent = sorted({f"{ZERO_SHOT}_nbm{rung}", *parts, *group.against} - day.answers.keys())
    if absent:
        # A file that lacks an answer's column is named, as a missing file is.
        return [f"{at}: no answer of {absent}"], set()
    zero = day.answers[f"{ZERO_SHOT}_nbm{rung}"]
    given = np.isfinite(zero)
    if not given.any():
        return [f"{at}: the zero-shot model answers no cell"], set()
    reasons: list[str] = []
    digests_seen: dict[str, str] = {}
    for name in parts:
        answer = day.answers[name]
        digest = hashlib.sha256(answer.tobytes()).hexdigest()
        if digest in digests_seen:
            reasons.append(f"{at}: {name} is {digests_seen[digest]} again")
        digests_seen[digest] = name
        both = given & np.isfinite(answer)
        if both.sum() < ANSWERED * given.sum():
            reasons.append(f"{at}: {name} answers {both.sum()} of {given.sum()} cells")
        elif (answer[both] != zero[both]).mean() < APPLIED:
            reasons.append(f"{at}: {name} answers as the zero-shot model does")
    low: set[Drop] = set()
    for member in group.against:
        if member in OWN_HISTORY or member.startswith(ZERO_SHOT):
            continue
        share = (given & np.isfinite(day.answers[member])).sum() / given.sum()
        if share >= MEMBER:
            continue
        key = (group.cells.name, group.farm, member)
        low.add(key)
        if not beside and key not in dropped:
            reasons.append(f"{at}: the bar's {member} answers {share:.3f} of the cells")
    scope = np.all([np.isfinite(day.answers[name]) for name in parts], axis=0)
    bar = bar_of(group, day, scope, [*dropped, *(low if beside else ())])
    read = scope & np.all([np.isfinite(day.answers[m]) for m in bar], axis=0)
    axes = {key[1] for key, kept in zip(day.keys, read, strict=True) if kept}
    turbines = {parsed_axis(axis)[0] for axis in axes}
    months = {month_of(parsed_axis(axis)[1]) for axis in axes}
    if not bar or len(turbines) < 2 or len(months) < 2:
        reasons.append(
            f"{row}, {comparison}, {at}: {len(bar)} members, "
            f"{len(turbines)} turbines, {len(months)} months of starts"
        )
    return reasons, low


def cells_checked(
    rows: Rows, dropped: Collection[Drop] = ()
) -> tuple[list[str], list[Drop], dict[str, str]]:
    """Why the rows cannot be read as declared, by counts alone; what the parts lose beside.

    Each answer a row's mean takes gives at least ``ANSWERED`` of the cells the zero-shot
    model gives on its rung, differs from that model on at least ``APPLIED`` of them, and is
    no other answer's copy. Each member of a bar gives at least ``MEMBER`` of them: one that
    does not stops the check on the whole cells, unless ``dropped`` names it, and leaves the
    bar by the same rule, named, in a part read beside. What is then left of a comparison
    holds a member, and cells of two turbines and of two months of starts at the least, since
    the interval is drawn over both. The windows of hours a record stood still are left out
    first, as the reading leaves them.

    A row read beside the family on a part cut from the whole stops nothing: where its part
    cannot be read it is left unread, by name and with the reason, so that no table beside can
    make the one reading wait on a change to its rows.

    Returns:
        The reasons that stop the check, the members the parts lose, and the rows left unread
        with the first reason of each.

    Raises:
        ValueError: If ``dropped`` names a member no bar holds there, or one the rule keeps.
    """
    broken: list[str] = []
    lost: set[Drop] = set()
    low: set[Drop] = set()
    unread: dict[str, str] = {}
    for row in rows.rows:
        for comparison, groups in row.comparisons:
            for group in groups:
                # A part cut from the whole is named by a suffix; only a row without the verdict
                # is read beside the family.
                beside = "-" in group.cells.name and not row.verdict
                reasons, under = group_checked(row.name, comparison, group, dropped, beside=beside)
                low |= under
                if not beside:
                    # A reason met under several rows is said once.
                    broken += [reason for reason in reasons if reason not in broken]
                    continue
                lost |= under
                if reasons:
                    unread.setdefault(row.name, reasons[0])
    astray = sorted(set(dropped) - low)
    if astray:
        raise ValueError(f"{astray} name no member of a bar under {MEMBER} of the cells")
    return broken, sorted(lost), unread


def months_checked(hourly: Path, farm: Farm) -> list[str]:
    """Why the farm's turbines held unread do not hold the months their archives were counted to.

    Every month from a turbine's first to before its last, as the reading's layouts state
    them: the years held unread, and for two of Penmanshiel's turbines less.
    """
    (layout,) = (farms[farm.name] for farms in HELD_LAYOUTS.values() if farm.name in farms)
    start = np.datetime64(ORIGIN.isoformat(), "h")
    broken = []
    for turbine in farm.held:
        years = layout[turbine]
        wanted = np.arange(
            np.datetime64(years.first, "M"), np.datetime64(years.until, "M")
        ).tolist()
        with np.load(hourly / f"hourly-{turbine}.npz") as arrays:
            stamps = start + arrays["hours"].astype("timedelta64[h]")
        months = np.unique(stamps.astype("datetime64[M]")).tolist()
        if months != wanted:
            broken.append(
                f"{farm.name} {turbine}: {len(months)} months held, {len(wanted)} counted"
            )
    return broken


def scores_checked(root: Path, farm: Farm) -> list[str]:
    """Why the farm's opened hours are not scored as its read turbines' hours are.

    Every turbine read before the years held unread holds its hours of those years too, and
    both sets of opened hours stand in the scores the fits and the trees read: adopted, with
    none fitted on what was opened.
    """
    layout = SENVION_CHANNELS if farm in SENVION else SIEMENS_CHANNELS
    then = scores_of(root / farm.scores(), root / farm.read, layout)
    broken = []
    for cells, turbines in ((HELD, farm.held), (KNOWN, farm.known)):
        hourly = root / farm.hours_of(cells)
        absent = [t for t in turbines if not (hourly / f"hourly-{t}.npz").exists()]
        if absent:
            broken.append(f"{farm.name}, {cells}: no hours of {absent}")
            continue
        apart = scored_apart(scores_of(root / farm.scores(cells), hourly, layout), then)
        if apart:
            broken.append(f"{farm.name}, {cells}: {apart[:3]} scored otherwise than before")
    return broken


def series_checked(tree: Path, declared: Mapping[str, Mapping[str, object]]) -> list[str]:
    """Why the read turbines no longer give the series the fits were declared to read."""
    found = records(tree)
    return [
        f"{name}: the series read are not the declared ones"
        for name, stated in declared.items()
        if (found[name]["series"], found[name]["digest"]) != (stated["series"], stated["digest"])
    ]


def files_of(rows: Rows) -> list[Path]:
    """Every file the reading opens: each group's cells by kind and day, and its hourly means."""
    found: set[Path] = set()
    for row in rows.rows:
        for _, groups in row.comparisons:
            for group in groups:
                found.update(
                    group.cells / f"{kind}-{group.farm}-N{day}.csv"
                    for kind in group.kinds
                    for day in VERDICT_DAYS
                )
                if group.hourly is not None:
                    found.update(group.hourly.glob("hourly-*.npz"))
    return sorted(found)


def digests(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def without(rows: Rows, dropped: Collection[Drop], unread: Collection[str] = ()) -> Rows:
    """The rows with each bar's member ``dropped`` names left out, in its cells and farm.

    The rows the check left ``unread`` beside the family, by name, are no part of them.
    """
    lost = set(dropped)
    return replace(
        rows,
        rows=tuple(
            replace(
                row,
                comparisons=tuple(
                    (
                        name,
                        tuple(
                            replace(
                                g,
                                against=tuple(
                                    m for m in g.against if (g.cells.name, g.farm, m) not in lost
                                ),
                            )
                            for g in groups
                        ),
                    )
                    for name, groups in row.comparisons
                ),
            )
            for row in rows.rows
            if row.name not in unread
        ),
    )


def run_checked(run: Path, tree: Path) -> list[str]:  # pragma: no cover - reads the run
    """Why the card's run is not the declared one: its fits, sessions, anchors and series."""
    root = tree / "data" / "report"
    declared = json.loads((tree / FITS).read_text())
    broken = fits_checked(run, declared) + series_checked(tree, declared)
    sessions_broken, elsewhere = machine_checked((run / "machine.txt").read_text())
    broken += sessions_broken
    for farm, (_, cells, then) in ANCHORS.items():
        now = run / "answers" / f"anchor_{ANCHOR}-{farm.name}-all.csv"
        broken += anchor_checked(now, root / then, root / cells, elsewhere=elsewhere)
        broken += months_checked(root / farm.hours_of(HELD), farm)
        broken += scores_checked(root, farm)
    return broken


def in_tree(tree: Path) -> None:
    """Refuse to run from elsewhere: the rows name their cells from the tree's root."""
    if Path.cwd().resolve() != tree.resolve():
        raise SystemExit(f"run from {tree}, where the rows' paths begin")


def cut_parts(tree: Path) -> None:
    """The parts of the cells read beside the family, cut afresh from the whole."""
    root = tree / "data" / "report" / RUN / "cells"
    for suffix, (_, farms, keep) in PARTS.items():
        kept = sum(cut(root / HELD, root / f"{HELD}-{suffix}", farm, keep) for farm in farms)
        print(f"{HELD}-{suffix}: {kept} rows")


def cells_opened(rows: Rows, opening: Opening, tree: Path) -> list[str]:
    """Why a directory of cells the rows read was not opened under the reading's declaration.

    The cells hold the opened turbines' targets: a directory that says nothing of its opening,
    or names another declaration, is no part of this reading.
    """
    broken = []
    named = {group.cells for row in rows.rows for _, groups in row.comparisons for group in groups}
    for cells in sorted(named):
        try:
            same = opening_of(tree / cells, tree=tree) == opening
        except HeldUnreadError as refusal:
            broken.append(f"{cells}: {refusal}")
            continue
        if not same:
            broken.append(f"{cells}: not opened under this declaration")
    return broken


def check(
    arguments: argparse.Namespace,
    tree: Path,
    run_checks: Callable[[Path, Path], list[str]] = run_checked,
) -> None:
    """Counts alone, before any loss; what passed and each file's digest, for the reading."""
    in_tree(tree)
    opening = opened(arguments.opened_by, tree=tree)
    dropped = [tuple(name.split(":")) for name in arguments.drop or ()]
    if any(len(drop) != 3 for drop in dropped) or bool(dropped) != bool(arguments.because):
        raise SystemExit("a member is dropped as --drop CELLS:FARM:MEMBER with --because WORDS")
    # The parts are cut here, so that none is older than the whole it is checked with.
    cut_parts(tree)
    rows = Rows.parsed((tree / ROWS).read_text())
    broken = run_checks(arguments.run, tree) + cells_opened(rows, opening, tree)
    try:
        cells_broken, lost, unread = cells_checked(rows, dropped)
    except ValueError as refusal:
        raise SystemExit(str(refusal)) from refusal
    broken += cells_broken
    files = [] if broken else files_of(rows)
    out = tree / "data" / "report" / RUN / "read"
    out.mkdir(parents=True, exist_ok=True)
    written = (
        json.dumps(
            {
                "declaration": opening.declaration,
                "head": opening.head,
                "passed": not broken,
                "broken": broken,
                "dropped": [list(drop) for drop in dropped],
                "dropped_in_parts": [list(drop) for drop in lost],
                "unread": unread,
                "because": arguments.because or "",
                "files": digests(files),
            },
            indent=2,
        )
        + "\n"
    )
    (out / "checks.json").write_text(written)
    record(
        opening,
        {
            "purpose": "check",
            "broken": len(broken),
            "dropped": [":".join(drop) for drop in dropped],
            "unread": sorted(unread),
            "checks": hashlib.sha256(written.encode()).hexdigest(),
        },
    )
    for name, reason in unread.items():
        print(f"left unread beside the family: {name} ({reason})")
    print("\n".join(broken) if broken else f"every check passed over {len(files)} files")
    if broken:
        raise SystemExit(1)


def readable(
    opening: Opening,
    checks: Path,
    *,
    amended: str | None = None,
    resumed: str | None = None,
) -> list[str]:
    """Why the one reading may not be made now, or nothing.

    The reading reads once: where the log holds its result it is closed; where it holds a
    reading with no result, one cut short, it goes on only as resumed, in words. A script or
    a module of the package changed since the declaration, or other packages locked, reads on
    only as amended, in words: the log keeps both, and what changed.

    Raises:
        HeldUnreadError: If the reading was made, was cut short and is not resumed, or what it
            is made by changed and no amendment is stated.
    """
    if ever("result", opening.tree):
        raise HeldUnreadError("the log holds a reading's result: it is read once")
    begun = ever("read", opening.tree)
    if begun and not resumed:
        raise HeldUnreadError("the log holds a reading cut short: --resumed WORDS goes on")
    if resumed and not begun:
        raise HeldUnreadError("the log holds no reading begun: nothing is resumed")
    if opening.changed and not amended:
        raise HeldUnreadError(
            f"{list(opening.changed)} changed since the declaration: --amended WORDS"
        )
    if not checks.exists():
        return ["no check was made"]
    text = checks.read_text()
    stated = json.loads(text)
    reasons = []
    if stated.get("declaration") != opening.declaration or not stated.get("passed"):
        reasons.append("no check passed under this declaration")
    if stated.get("head") != opening.head:
        # The counts stand for the rows and the code they were made by, and for no other.
        reasons.append("the check was made at another commit: check again")
    if not logged("check", opening, "checks", hashlib.sha256(text.encode()).hexdigest()):
        reasons.append("the check's file is not the one the log holds")
    files = stated.get("files") or {}
    moved = moved_since(files)
    if moved or not files:
        reasons.append(f"{len(moved)} files changed since the check, of {len(files)}")
    return reasons


def moved_since(files: Mapping[str, str]) -> list[str]:
    """The files of a check whose bytes are no longer those it counted."""
    return [path for path, digest in files.items() if digests([Path(path)])[path] != digest]


def read(arguments: argparse.Namespace, tree: Path) -> None:
    """The one reading: the declared rows over the checked files, written and logged."""
    in_tree(tree)
    opening = opened(arguments.opened_by, tree=tree)
    out = tree / "data" / "report" / RUN / "read"
    try:
        reasons = readable(
            opening, out / "checks.json", amended=arguments.amended, resumed=arguments.resumed
        )
    except HeldUnreadError as refusal:
        raise SystemExit(f"closed: {refusal}") from refusal
    if reasons:
        raise SystemExit("; ".join(reasons))
    checks = json.loads((out / "checks.json").read_text())
    dropped = [tuple(drop) for drop in (*checks["dropped"], *checks["dropped_in_parts"])]
    # Written before the first loss, so that a reading cut short is a reading begun.
    record(
        opening,
        {
            "purpose": "read",
            "amended": arguments.amended or "",
            "resumed": arguments.resumed or "",
            "dropped": [":".join(drop) for drop in dropped],
            "unread": sorted(checks["unread"]),
        },
    )
    rows = without(Rows.parsed((tree / ROWS).read_text()), dropped, checks["unread"])
    read_rows_, units = rows_read(rows)
    write(out / "rows.csv", ROW_COLUMNS, read_rows_)
    write(out / "units.csv", UNIT_COLUMNS, units)
    result = hashlib.sha256((out / "rows.csv").read_bytes()).hexdigest()
    record(opening, {"purpose": "result", "rows": len(read_rows_), "result": result})
    print(markdown(ROW_COLUMNS, read_rows_))
    print()
    print(markdown(UNIT_COLUMNS, units))
    for name, reason in checks["unread"].items():
        print(f"\nleft unread beside the family: {name} ({reason})")


FARM_COLUMNS = ("row", "comparison", "turbines", *COMPARISON_COLUMNS)


def seeds_of(parts: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """An answer's parts by the seed that fitted them: ``c471_352000_nbm`` is seed 1's."""
    by_seed: dict[str, list[str]] = {}
    for part in parts:
        by_seed.setdefault(part.partition("_")[0][-1], []).append(part)
    return {seed: tuple(named) for seed, named in sorted(by_seed.items())}


def farms_read(rows: Rows) -> list[dict[str, object]]:
    """Each row on the whole cells a farm at a time, as validation read a farm, beside the rows.

    By the interval over whole starts drawn again: the answer and each seed's part of it
    against the bar, on the first month and within each group of the farm's temperatures. A
    window an answer hits exactly is left out and counted, as the rows leave it.
    """
    makers = {farm.name: farm in SENVION for farm in FARMS}
    out: list[dict[str, object]] = []
    for row in rows.rows:
        for comparison, groups in row.comparisons:
            for group in groups:
                if "-" in group.cells.name:
                    continue
                parts = seeds_of(group.means.get(group.of, ()))
                seeds = {f"{group.of}, seed {seed}": named for seed, named in parts.items()}
                day = with_means(first_month(group)[0], seeds)
                layout = SENVION_CHANNELS if makers[group.farm] else SIEMENS_CHANNELS
                for reading, one in (("first month", day), *by_channels(day, layout, groups=True)):
                    found = compared(
                        one,
                        [(of, comparison) for of in (group.of, *seeds)],
                        resamples=rows.bootstrap.resamples,
                        seed=rows.bootstrap.seed,
                        bars={comparison: group.against},
                        reading=reading,
                        drop_exact=True,
                    )
                    out += [
                        {"row": row.name, "comparison": comparison, "turbines": group.cells.name}
                        | line
                        for line in found
                    ]
    return out


def read_farms(arguments: argparse.Namespace, tree: Path) -> None:
    """The rows a farm at a time, read beside the reading once the log holds its result."""
    in_tree(tree)
    opening = opened(arguments.opened_by, tree=tree)
    if not recorded("result", opening):
        raise SystemExit("the log holds no reading: the farms are read beside it, after it")
    out = tree / "data" / "report" / RUN / "read"
    checks = json.loads((out / "checks.json").read_text())
    moved = moved_since(checks["files"])
    if checks["declaration"] != opening.declaration or moved:
        raise SystemExit(f"{len(moved)} files changed since the reading's check: {moved[:3]}")
    dropped = [tuple(drop) for drop in (*checks["dropped"], *checks["dropped_in_parts"])]
    found = farms_read(without(Rows.parsed((tree / ROWS).read_text()), dropped))
    write(out / "farms.csv", FARM_COLUMNS, found)
    record(opening, {"purpose": "farms", "rows": len(found)})
    print(markdown(FARM_COLUMNS, found))


def lay(arguments: argparse.Namespace, tree: Path) -> None:  # pragma: no cover - the run
    """The run's answers beside the cells by day; with no run, the cells a card answers.

    Each farm's cells of the three days go out as one file; the run's answers come back as
    one file an adapter and are split by day beside the cells.
    """
    root = tree / "data" / "report" / RUN / "cells"
    for cells in (HELD, KNOWN):
        if arguments.run is None:
            for farm in FARMS:
                print(all_days(root / cells, farm.name))
        else:
            print(
                f"{cells}: {split_by_day(arguments.run / 'answers' / cells, root / cells)} answers"
            )


def main(argv: Sequence[str] | None = None, *, tree: Path = REPO_ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="the card's fits and answers, a piece a line")
    planning.add_argument("--out", type=Path, required=True)
    commands.add_parser("rows", help="the declared rows, as the repository keeps them")
    recording = commands.add_parser("records", help="each fit's declared record, with no model")
    for command in (planning, recording):
        command.add_argument("--rehearsal", type=int, default=1, metavar="N")
    laying = commands.add_parser(
        "cells", help="the cells a card answers, or its answers beside them"
    )
    checking = commands.add_parser("check", help="counts alone, before any loss")
    checking.add_argument("--drop", nargs="+", metavar="CELLS:FARM:MEMBER")
    checking.add_argument("--because", help="why a member is dropped from a bar")
    reading = commands.add_parser("read", help="the one reading")
    reading.add_argument(
        "--amended", metavar="WORDS", help="why code changed since the declaration"
    )
    reading.add_argument("--resumed", metavar="WORDS", help="why a reading cut short goes on")
    by_farm = commands.add_parser("farms", help="the rows a farm at a time, after the reading")
    laying.add_argument("--run", type=Path, help="the card's run, fetched; none: the cells whole")
    checking.add_argument("--run", type=Path, required=True, help="the card's run, fetched")
    for command in (checking, reading, by_farm):
        command.add_argument("--opened-by", required=True, metavar="COMMIT")
    arguments = parser.parse_args(argv)
    if arguments.command == "rows":
        print(rows_file(), end="")
        return
    if arguments.command == "records":
        stated = records(tree, arguments.rehearsal)
        text = json.dumps(stated, indent=2)
        # A list on one line: a fit's turbines are read across, not down three hundred lines.
        text = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", text)
        (tree / FITS).write_text(text + "\n")
        return
    if arguments.command in ("cells", "check", "read", "farms"):
        steps = {"cells": lay, "check": check, "read": read, "farms": read_farms}
        steps[arguments.command](arguments, tree)
        return
    arguments.out.mkdir(parents=True, exist_ok=True)
    head = "# The one reading of the turbines and years held unread\n"
    fits = [rehearsed(line, arguments.rehearsal) for line in fit_lines()]
    answered = [
        *(rehearsed(answer.line(), arguments.rehearsal) for answer in answers()),
        *anchor_lines(),
    ]
    (arguments.out / "fits.txt").write_text(head + "\n".join(fits) + "\n")
    (arguments.out / "answers.txt").write_text(head + "\n".join(answered) + "\n")
    print(f"{len(fits)} fits, {len(answered)} answers")


if __name__ == "__main__":  # pragma: no cover
    main()
