"""What the published forecaster is fine-tuned on when a turbine or a farm is read as new.

A fit is trained on series in the form the forecaster answers the cells in: per turbine, its
layout's temperatures as the target and its operating conditions as covariates known in the
forecast hour, as ``fleet_chronos2_answers.nbm_input`` hands them; per mission of the satellite
telemetry, its channels in groups of at most seventeen as the target alone. Every series ends
before one cut, the hour the fit's cells start after. Two kinds of fit read a system as new:

- a turbine of a known farm: the farm's other turbines, the turbines of a fold left out, so
  that each fit answers the cells of the turbines it never read; in one arm another farm's
  turbines beside them;
- a farm: another farm's turbines, in one arm two other farms', and in one arm the missions
  beside them.

Beside a fold's turbines a fit may also read synthetic systems (``fleet_synthetic_systems.py``):
the conditions of the spans it reads with drawn temperatures, at a declared share of the draws.
The real series are then handed as many times over as asked, the same objects, so that the
systems at that share are many and each is drawn seldom; the real draws keep their mix.

A cell is answered from at most the thirty days since its turbine's start, so a history is cut
into spans of thirty days and the hour after, each a series: a training draw then reads the
hours from a span's start, as a cell reads those from its turbine's start, and the forecaster's
scaling sees contexts of the lengths it answers from. The forecaster draws a series uniformly at
each step, so the missions' share of the draws is their share of the series; their groups of at
most seventeen channels keep it near their share of the loss too. Farms read together are drawn
by their series alike unless a share of the draws is declared for each: a farm's series are
then handed as many times over as brings its share nearest. A share is of the draws, not of the
loss: a series weighs in a step by its rows, and a layout of more temperatures has more. Each
fit's record names what
it read, and ``refused`` checks a fit against the cells it is asked to answer. Only numpy and
the standard library are imported, so the forecaster's own environment builds the same series
the tests check.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from scripts.fleet_hours import (
    HELD_UNREAD,
    HOURS_PER_DAY,
    READ_UNTIL,
    TARGETS,
    Turbine,
    hour_of,
    parsed_axis,
)
from scripts.fleet_synthetic_systems import (
    RESPONSES,
    TurbineModels,
    conditions_read,
    of_turbines,
    synthetic_series,
)

Floats = NDArray[np.float64]
Key = tuple[int, str, int]
# A series of the forecaster's training inputs: the target, and covariates by name.
Series = dict[str, Any]
# The most hours a cell's context holds since its start: the last verdict day runs to day 30.
SPAN = 30 * HOURS_PER_DAY
# A span reading fewer target hours than one cell's 47 and its hour teaches next to nothing.
LEAST_READ = 48
# Fields of arms no longer fitted here, at the values a plain fit wrote: older records keep them.
RETIRED = {"complete": False, "hybrid": "", "tree_hours": ""}
# The most times a farm's series are handed over to bring it to its declared share of the draws,
# and how far from that share the nearest whole numbers of times may leave it.
MOST_REPEATS = 16
SHARE_TOLERANCE = 0.02


def folds(names: Sequence[str], count: int) -> list[tuple[str, ...]]:
    """The names, sorted, dealt in turn into ``count`` folds.

    Raises:
        ValueError: If there are fewer names than folds, or no fold.
    """
    if count < 1 or count > len(names):
        raise ValueError(f"{len(names)} turbines cannot be dealt into {count} folds")
    ordered = sorted(names)
    return [tuple(ordered[n::count]) for n in range(count)]


def scope_of(
    farm: str,
    names: Sequence[str],
    *,
    fold: int | None = None,
    of: int | None = None,
    others: Sequence[str] = (),
    beside: str | None = None,
    missions: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The farm's turbines a fit answers, and those it must not read, as ``<farm>/<name>``.

    A fit reads the farm without fold ``fold`` of ``of``, with the farm ``beside`` as well when
    named, and answers the fold; or it reads the farms ``others`` and nothing of the farm, with
    the missions when asked, and answers every turbine of the farm.

    Raises:
        ValueError: If neither a fold nor another farm is named, or both; if a farm is read
            beside no fold; if the missions are read beside a fold; if the farm itself is
            named as another one; or if another farm is named twice.
    """
    if farm in (*others, beside):
        raise ValueError(f"{farm} is the farm answered, not another one")
    if len(set(others)) != len(others):
        raise ValueError(f"a farm is named twice among {list(others)}")
    if others:
        if fold is not None or of is not None or beside:
            raise ValueError("a fit reads either a fold's farm or other farms alone, not both")
        return tuple(names), ()
    if missions:
        raise ValueError("missions are read beside other farms alone")
    if fold is None or of is None:
        raise ValueError("name a fold of the farm, or another farm")
    dealt = folds(names, of)
    if not 0 <= fold < of:
        raise ValueError(f"the farm is dealt into folds 0 to {of - 1}, not {fold}")
    return dealt[fold], tuple(f"{farm}/{name}" for name in dealt[fold])


def spans(read: NDArray[np.bool_]) -> list[slice]:
    """The spans of ``SPAN`` hours and the hour after, from the first hour ``read`` on.

    A span is kept where it reads at least ``LEAST_READ`` hours.
    """
    hours = np.flatnonzero(read)
    if not len(hours):
        return []
    out = []
    for first in range(int(hours[0]), len(read), SPAN + 1):
        kept = slice(first, min(first + SPAN + 1, len(read)))
        if read[kept].sum() >= LEAST_READ:
            out.append(kept)
    return out


def turbine_series(turbine: Turbine, until: int) -> list[Series]:
    """A turbine's spans before ``until`` in the normal-behaviour form, by its own layout.

    The conditions are marked known in the forecast hour; in training the forecaster takes
    their value there from the series itself.
    """
    layout = turbine.layout
    values = turbine.values[:until]
    targets = len(layout.targets)
    return [
        {
            "target": values[span, :targets].T.copy(),
            "past_covariates": {f"s{i}": values[span, i].copy() for i in layout.conditions},
            "future_covariates": {f"s{i}": None for i in layout.conditions},
        }
        for span in spans(np.isfinite(values[:, :targets]).any(axis=1))
    ]


def mission_series(values: Floats) -> list[Series]:
    """A mission's spans, its channels in turn in groups of at most seventeen.

    ``values`` is ``[hours, channels]``; each group's span is a target with no covariate.
    """
    out = []
    for first in range(0, values.shape[1], len(TARGETS)):
        group = values[:, first : first + len(TARGETS)]
        out += [{"target": group[span].T.copy()} for span in spans(np.isfinite(group).any(axis=1))]
    return out


@dataclass(frozen=True)
class FitRecord:
    """What one fit read, written beside it, and the cells it may answer.

    Attributes:
        name: The fit's directory name.
        arm: The answer's name, before the rung's suffix.
        farm: The farm whose cells it answers.
        answers: The turbines whose cells it answers; none of them read.
        turbines: The turbines it read, as ``<farm>/<name>``.
        missions: The missions it read beside them.
        share: The missions' share of the series.
        turbine_series: The turbines' series handed, a repeat counted each time.
        mission_series: The missions' series, drawn by ``seed``.
        until: The first day it read nothing of.
        model: The forecaster adapted.
        mode: ``lora``, low-rank adapters, or ``full``, every weight.
        rank: The low-rank adapters' rank, or 0 under ``full``.
        steps: Optimiser steps.
        learning_rate: The peak learning rate.
        schedule: ``linear`` to zero, or ``constant``.
        context: The most hours of context a training draw reads.
        batch: Rows per step, each target and covariate of a series a row: a span of
            seventeen temperatures and six conditions is 23, so 128 draws about six spans.
        save_every: The steps between adapters kept on the way, or 0.
        seed: Seeds the draws and the adapters' start.
        compiled: Whether the model was compiled for the card; the same model, run faster.
        loader_workers: Processes drawing the batches beside the trainer's, 0 for none; with any,
            each draws from its own seeded stream, so the draws differ from those of none.
        draws: Each farm's declared share of the draws, as ``(farm, "2/3")``; empty where the
            farms are drawn by their series alike.
        repeats: The times each farm's series were handed to bring it there.
        farm_series: Each farm's series, each counted once.
        synthetic: The synthetic systems' response, ``physics`` or ``generic``; empty for none.
        synthetic_share: Their share of the draws, as ``"1/8"``.
        synthetic_series: The systems drawn.
        real_repeats: The times the real series were handed beside them.
        models_digest: The digest of the file of fitted models the physics randomised.
        real_digest: The digest of the real series, each once, in order: equal to ``digest`` of
            a fit that read them alone, so two fits read the same farm when it agrees.
    """

    name: str
    arm: str
    farm: str
    answers: tuple[str, ...]
    turbines: tuple[str, ...]
    missions: tuple[str, ...]
    share: float
    turbine_series: int
    mission_series: int
    until: str
    model: str
    mode: str
    rank: int
    steps: int
    learning_rate: float
    schedule: str
    context: int
    batch: int
    save_every: int
    seed: int
    compiled: bool = False
    loader_workers: int = 0
    draws: tuple[tuple[str, str], ...] = ()
    repeats: tuple[tuple[str, int], ...] = ()
    farm_series: tuple[tuple[str, int], ...] = ()
    synthetic: str = ""
    synthetic_share: str = ""
    synthetic_series: int = 0
    real_repeats: int = 0
    models_digest: str = ""
    real_digest: str = ""

    def write(self, directory: Path) -> None:
        (directory / "fit.json").write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def read(cls, directory: Path) -> FitRecord:
        """The record a fit wrote.

        Raises:
            ValueError: If it names an arm no longer fitted here, whose adapters would
                otherwise be answered as a plain fit's.
        """
        data = json.loads((directory / "fit.json").read_text())
        for field, plain in RETIRED.items():
            if data.pop(field, plain) != plain:
                raise ValueError(f"{directory.name} was fitted with {field}, no longer read here")
        for field in ("answers", "turbines", "missions"):
            data[field] = tuple(data[field])
        for field in ("draws", "repeats", "farm_series"):
            data[field] = tuple((farm, value) for farm, value in data.get(field, ()))
        return cls(**data)


def repeats_of(counts: Mapping[str, int], shares: Mapping[str, Fraction]) -> dict[str, int]:
    """The times each farm's series are handed so that its share of the draws is the declared.

    A draw takes any series handed with the same chance, so a farm's share of the draws is its
    series times its repeats over everyone's. The whole numbers of repeats, each at most
    ``MOST_REPEATS``, are taken that leave the farthest farm nearest its share; among equals,
    the fewest series handed.

    Raises:
        ValueError: If the shares name other farms than those read, are not positive or do not
            sum to one, a farm holds no series, or no repeats bring every farm within
            ``SHARE_TOLERANCE`` of its share.
    """
    if set(shares) != set(counts):
        raise ValueError(f"shares of {sorted(shares)} for the farms {sorted(counts)}")
    if any(share <= 0 for share in shares.values()) or sum(shares.values()) != 1:
        raise ValueError(f"the shares {dict(shares)} are not positive parts of one whole")
    empty = sorted(farm for farm, count in counts.items() if count < 1)
    if empty:
        raise ValueError(f"{empty} hold no series to draw")
    farms = sorted(counts)

    def gap(repeats: Sequence[int]) -> tuple[Fraction, int]:
        handed = [counts[farm] * times for farm, times in zip(farms, repeats, strict=True)]
        total = sum(handed)
        return max(
            abs(Fraction(one, total) - shares[farm])
            for farm, one in zip(farms, handed, strict=True)
        ), total

    best = min(itertools.product(range(1, MOST_REPEATS + 1), repeat=len(farms)), key=gap)
    if gap(best)[0] > SHARE_TOLERANCE:
        raise ValueError(
            f"no repeats up to {MOST_REPEATS} bring {dict(counts)} series to the shares "
            f"{ {farm: str(share) for farm, share in shares.items()} }"
        )
    return dict(zip(farms, best, strict=True))


def shares_of(stated: Sequence[str]) -> dict[str, Fraction]:
    """Each farm's share of the draws, from ``<farm>=<share>`` as a command line states it.

    Raises:
        ValueError: If a text is not of that form, or a farm is given two shares.
    """
    out: dict[str, Fraction] = {}
    for text in stated:
        farm, stated_as, share = text.partition("=")
        if not farm or not stated_as or farm in out:
            raise ValueError(f"{text!r} is not one <farm>=<share>")
        try:
            out[farm] = Fraction(share)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(f"{text!r} is not one <farm>=<share>") from error
    return out


def digest(series: Sequence[Series]) -> str:
    """One digest over the series in order: every target, covariate and its name, to the bit.

    Two fits read the same when their digests agree, whatever built their series.
    """
    out = hashlib.sha256()
    for one in series:
        named = [("target", one["target"]), *sorted(one.get("past_covariates", {}).items())]
        for name, values in named:
            held = np.where(np.isnan(values), np.nan, values).astype("<f8")
            out.update(f"{name}{held.shape}".encode())
            out.update(np.ascontiguousarray(held).tobytes())
        out.update(",".join(sorted(one.get("future_covariates", {}))).encode())
    return out.hexdigest()


@dataclass(frozen=True)
class TrainingSet:
    """The series a fit reads, the turbines among them as ``<farm>/<name>``, and the missions'.

    Attributes:
        series: Every series handed, a farm's as many times over as its repeats.
        turbines: The turbines read.
        turbine_series: The turbines' series handed, repeats counted.
        mission_series: The missions' series.
        farm_series: Each farm's series, each counted once.
        repeats: The times each farm's series are handed; empty with no share declared.
        synthetic_series: The synthetic systems drawn.
        real: The real series, each once, in order.
    """

    series: list[Series]
    turbines: tuple[str, ...]
    turbine_series: int
    mission_series: int
    farm_series: tuple[tuple[str, int], ...] = ()
    repeats: tuple[tuple[str, int], ...] = ()
    synthetic_series: int = 0
    real: tuple[Series, ...] = ()


@dataclass(frozen=True)
class Synthetic:
    """The synthetic systems a fit reads beside its real series.

    Attributes:
        response: ``physics`` or ``generic`` (``fleet_synthetic_systems.RESPONSES``).
        share: Their share of the draws.
        repeats: The times the real series are handed beside them.
        models: The turbines' own fitted models and noise the physics randomises; only those of
            the turbines read are taken.
    """

    response: str
    share: Fraction
    repeats: int
    models: tuple[TurbineModels, ...] = ()

    def __post_init__(self) -> None:
        if self.response not in RESPONSES:
            raise ValueError(f"no response {self.response!r}; one of {RESPONSES}")
        if not 0 < self.share < 1:
            raise ValueError(f"synthetic systems cannot take a share of {self.share}")
        if not 1 <= self.repeats <= MOST_REPEATS:
            raise ValueError(f"the real series are handed 1 to {MOST_REPEATS} times")


def training_series(
    farms: Mapping[str, Sequence[Turbine]],
    *,
    left_out: Collection[str],
    until: date,
    missions: Mapping[str, Floats] | None = None,
    share: float = 0.0,
    seed: int = 1,
    draws: Mapping[str, Fraction] | None = None,
    synthetic: Synthetic | None = None,
) -> TrainingSet:
    """Every series a fit reads.

    ``farms`` holds each farm's turbines by the farm's name; ``left_out`` names the turbines
    that must not be read, as ``<farm>/<name>``. The missions' series, drawn by ``seed``, are
    ``share`` of all. With ``draws``, each farm's declared share of the draws, a farm's series
    are handed as many times over as ``repeats_of`` finds. With ``synthetic``, the real series
    are handed ``repeats`` times and synthetic systems on their conditions, drawn by ``seed``,
    are the declared share of all.

    Raises:
        ValueError: If the cut lies past the years read, a turbine left out is not loaded, a
            turbine held unread is handed, the share is outside (0, 1) with missions, the
            missions hold too few series for it, shares of the draws are declared beside
            missions, the farms cannot be brought to their shares, or synthetic systems are
            asked beside missions, shares of the draws or more than one farm.
    """
    if until > READ_UNTIL:
        raise ValueError(f"a fit may read nothing from {READ_UNTIL}, not until {until}")
    if draws and missions:
        raise ValueError("shares of the draws are declared for farms alone, not beside missions")
    if synthetic and (draws or missions or len(farms) != 1):
        raise ValueError("synthetic systems are read beside one farm's turbines alone")
    loaded = {f"{farm}/{t.name}" for farm, turbines in farms.items() for t in turbines}
    absent = sorted(set(left_out) - loaded)
    if absent:
        raise ValueError(f"turbines {absent} are left out but not loaded")
    cut = hour_of(until)
    by_farm: dict[str, list[Series]] = {}
    read: list[str] = []
    for farm, turbines in sorted(farms.items()):
        by_farm[farm] = []
        for turbine in turbines:
            if turbine.name in HELD_UNREAD:
                raise ValueError(f"turbine {turbine.name} is held unread")
            if f"{farm}/{turbine.name}" in left_out:
                continue
            made = turbine_series(turbine, cut)
            if made:
                by_farm[farm] += made
                read.append(f"{farm}/{turbine.name}")
    counted = tuple((farm, len(made)) for farm, made in by_farm.items())
    if draws:
        repeats = repeats_of(dict(counted), draws)
        # The same series handed again, not a copy: the forecaster's side prepares it once.
        handed = [one for farm, made in by_farm.items() for one in made * repeats[farm]]
        return TrainingSet(
            handed,
            tuple(read),
            len(handed),
            0,
            counted,
            tuple(sorted(repeats.items())),
            real=tuple(one for made in by_farm.values() for one in made),
        )
    series = [one for made in by_farm.values() for one in made]
    own = len(series)
    if synthetic:
        return beside_synthetic(series, tuple(read), counted, synthetic, seed)
    if not missions:
        return TrainingSet(series, tuple(read), own, 0, counted, real=tuple(series))
    if not 0 < share < 1:
        raise ValueError(f"the missions cannot take a share of {share}")
    pool = [one for name in sorted(missions) for one in mission_series(missions[name])]
    wanted = round(share * own / (1 - share))
    if wanted > len(pool):
        raise ValueError(f"the missions hold {len(pool)} series, not the {wanted} wanted")
    drawn = np.sort(np.random.default_rng(seed).choice(len(pool), wanted, replace=False))
    return TrainingSet(
        series + [pool[n] for n in drawn], tuple(read), own, wanted, counted, real=tuple(series)
    )


def beside_synthetic(
    real: list[Series],
    read: tuple[str, ...],
    counted: tuple[tuple[str, int], ...],
    synthetic: Synthetic,
    seed: int,
) -> TrainingSet:
    """The real series handed ``repeats`` times and synthetic systems at their share of all.

    The physics randomises the models of the turbines read alone, so a system holds nothing of
    a turbine the fit must not read.

    Raises:
        ValueError: If no real series is read, or none reads every condition.
    """
    if not real:
        raise ValueError("no real series to take the synthetic systems' conditions from")
    handed = len(real) * synthetic.repeats
    wanted = round(synthetic.share * handed / (1 - synthetic.share))
    names = [turbine.partition("/")[2] for turbine in read]
    models = of_turbines(synthetic.models, names) if synthetic.response == "physics" else None
    # Only spans that read every condition for a span's worth of hours lend their conditions.
    lending = [one for one in real if conditions_read(one, LEAST_READ)]
    if not lending:
        raise ValueError("no real series reads every condition to lend the synthetic systems")
    drawn = synthetic_series(
        lending, response=synthetic.response, count=wanted, seed=seed, models=models
    )
    # The same series handed again, not a copy: the forecaster's side prepares it once.
    return TrainingSet(
        real * synthetic.repeats + drawn,
        read,
        handed,
        0,
        counted,
        synthetic_series=wanted,
        real=tuple(real),
    )


def refused(record: FitRecord, cells: Iterable[Key]) -> list[str]:
    """Why the fit may not answer the cells: any it read, or any starting before its cut."""
    read = {
        name for farm, _, name in (t.partition("/") for t in record.turbines) if farm == record.farm
    }
    cut = date.fromisoformat(record.until)
    out = []
    for axis in sorted({k[1] for k in cells}):
        turbine, start = parsed_axis(axis)
        if turbine not in record.answers:
            out.append(f"{axis}: {record.name} does not answer turbine {turbine}")
        if turbine in read:
            out.append(f"{axis}: {record.name} read turbine {turbine}")
        if start < cut:
            out.append(f"{axis}: starts before {record.name}'s cut {cut}")
    return out
