r"""Score files over the fault benchmark's excerpts from the residuals of normal-behaviour models.

A temperature's residual is its whole hour's mean less a model's answer. The trees answer it
from the hour's conditions (``care_normal_behaviour_scores.py --answers``), a forecaster from
the hours before (``care_chronos2_answers.py``), and its residual of an hour whose input holds a
stop is not read: it enters no score, scale, history or error. A model's residuals make three
families: how far the temperatures lie, as the trees' own family is scored; each residual's
departure from its own hours before, as the telemetry's detector reads a channel; and each
day's mean residual against the days before. Departures find a change against the recent
past, not a residual that stays away from nought: a steady drift carries its history along.

``same`` proves a rerun of the trees is the run already read: every score file equal to the
stored one to the bit, and the scores of the trees' family recomputed from the answers kept
beside it equal to what the file holds, so the answers are the ones the reading scored; exits
with status 1, naming each excerpt and what differs, if anything does. ``assemble`` writes the
pair of score files the reading loads for every excerpt read — the trees' file with the
forecaster's families, the farm's trees scored on the very cells the forecaster is, hour by
temperature, and the departures of their residuals added, the departures' file without the
families of a turbine's first days — refuses what a reading would drop or overwrite unsaid,
reads the directory back as the reading loads it, and writes ``errors.csv``, each
temperature's error over the fitted hours every model answers, with the forecaster's error
over the farm's trees' and its interval over the turbines. ``--stand-in`` lays the trees'
answers moved some hours on in the forecaster's place, for a rehearsal of the reading; with
``--chronos`` it refuses a forecaster's file answered at another commit, with tracked changes,
over other hours, over some hours only or held back otherwise than its variant. ``placebo`` is
the gate before a reading of new families: on placebo events of each ranked excerpt's event
length laid in its fitted year, none over a sibling's fault, a detector named must not follow
the share of their rows not read, and a pair named, two detectors of the same hours, must not
differ; it writes every placebo and exits with status 1 where one fails. A placebo's area
itself is reported and gates nothing: a fault's event is longer, the reading's statistic
rises with an event's length, and the more so the fewer hours a detector reads, so a detector
that leaves hours unread is set beside one of the same hours only. ``--length`` lays placebos
of one length, to show it.

    uv run scripts/care_residual_scores.py same --stored DIR --rerun DIR
    uv run scripts/care_residual_scores.py assemble --root DIR --trees DIR --departures DIR \\
        --siblings FILE --out DIR --variant hour|day|week (--chronos DIR --commit SHA | \\
        --stand-in HOURS)
    uv run scripts/care_residual_scores.py placebo --root DIR --scores DIR --siblings FILE \\
        [--arms ARM...] [--pair FIRST SECOND]... [--length HOURS] --out CSV
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from scipy.stats import spearmanr

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.evaluation.adapters.detection.channel_departures import (  # noqa: E402
    ChannelDepartures,
)
from emblema.evaluation.adapters.detection.channel_local_detector import (  # noqa: E402
    ChannelLocalDetector,
)
from emblema.evaluation.domain.detection.channel_history import ChannelHistory  # noqa: E402
from emblema.evaluation.domain.detection.channel_reduction import ChannelReduction  # noqa: E402
from emblema.evaluation.domain.detection.departure_cells import DepartureCells  # noqa: E402
from emblema.shared.kernel.ordering import seeded_rank  # noqa: E402
from scripts.care_chronos2_answers import (  # noqa: E402
    VARIANTS,
    Provenance,
    answers_name,
    file_digest,
    holds_stop,
    kept,
    reach_of,
)
from scripts.care_departure_scores import (  # noqa: E402
    FIRST_DAYS,
    HOURS_PER_DAY,
    departure_scores,
    first_days,
)
from scripts.care_detection_reading import (  # noqa: E402
    SETTLING,
    Ranking,
    families_of,
    loaded,
    settled,
    unusualness,
    written,
)
from scripts.care_excerpts import cells_of, read_events, robust_scores  # noqa: E402
from scripts.care_known_truth import (  # noqa: E402
    TREES,
    common_cells,
    detector_of,
    missed,
    stops_in,
)
from scripts.care_normal_behaviour_scores import (  # noqa: E402
    FAMILY,
    FLEET,
    Hourly,
    deviations_of,
    reduced,
)

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Held = Mapping[str, NDArray[Any]]

# What a score file holds beside its scores, each to be equal in a rerun.
STORED = ("arms", "fitted", "first", "last", "explained")
# The days of history a day's residuals depart from: a fault grows over days to weeks.
DAYS = (7, 14, 28)
TREES_AS_READ = "trees_fleet_as_read"
# The departures' families scored on a new turbine's first days, which no reading here takes.
DROPPED = tuple(first_days(days) for days in FIRST_DAYS)
# A forecaster that misses a tenth more than the farm's trees, or less, beyond its interval.
WORSE, BETTER = 1.10, 0.90
# The fewest of a day's 24 hours whose mean is read, the share the reading asks of a span.
LEAST_OF_DAY = 18


def residual_departures(residuals: Floats, fitted: int) -> dict[str, Floats]:
    """Each temperature's residual against its own hours before, as the telemetry's detector.

    The six detectors of the hour's summary over 6, 24 and 72 hours: a residual is one reading
    an hour, so the hour's readings depart as its summary does.
    """
    return departure_scores(residuals[:, :, None], fitted, (DepartureCells.WINDOW,))


def daily_departures(residuals: Floats, fitted: int) -> dict[str, Floats]:
    """Each temperature's mean residual of the last 24 hours against the same over the days before.

    A day ends every hour and is one reading, its mean, so a day of fewer hours departs by its
    mean alone and not by how many it holds; a temperature's day with fewer than 18 of its 24
    hours holds nothing. Scaled and floored on the days that end in the fitted hours.

    Args:
        residuals: ``[hours, temperatures]``, missing where a temperature is not answered.
        fitted: How many hours, from the first, the scale and the floor are taken from.
    """
    scored = robust_scores(residuals[:, :, None], fitted)[:, :, 0]
    hours = len(scored)
    padded = np.concatenate([np.full((HOURS_PER_DAY - 1, scored.shape[1]), np.nan), scored])
    window = sliding_window_view(padded, HOURS_PER_DAY, axis=0)
    held = np.isfinite(window)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(held, window, 0.0).sum(axis=2) / held.sum(axis=2)
    readings = np.where(held.sum(axis=2) >= LEAST_OF_DAY, means, np.nan)[:, :, None]
    ends = np.arange(1.0, hours + 1.0)
    every = np.arange(hours, dtype=np.int64)
    laid = ChannelDepartures.laid(
        ChannelHistory(span=max(DAYS) + 1, departure=DepartureCells.WINDOW),
        cells_of(readings),
        ends_at=ends.tolist(),
        units=["excerpt"] * hours,
        window_length=float(HOURS_PER_DAY),
    )
    present = laid.present(every)
    held = present.any(axis=1)
    floor = laid.floor_over(every[:fitted])
    scores: dict[str, Floats] = {}
    for count in DAYS:
        history = ChannelHistory(span=count + 1, departure=DepartureCells.WINDOW)
        read = replace(
            laid,
            history=history,
            before=ChannelDepartures.windows_before(
                ends, length=float(HOURS_PER_DAY), count=history.windows_before
            ),
        )
        far = read.of(every, floor)
        loaded = ((read.before >= 0) & held[np.maximum(read.before, 0)]).sum(axis=1)
        answered = held & (loaded >= history.least_history)
        for reduction in ChannelReduction:
            reduced_far = ChannelLocalDetector.reduced(far, present, reduction)
            scores[f"{reduction.value}-day-{count}d"] = np.where(answered, reduced_far, np.nan)
    return scores


def scored_hours(hourly: Held) -> Hourly:
    """An hours file's temperatures and fitted hours, as a model's answers are scored on them."""
    return Hourly(
        features=np.empty((len(hourly["targets"]), 0)),
        targets=hourly["targets"],
        fitted=int(hourly["fitted"]),
    )


def differences(stored: Held, rerun: Held, answers: Held, hourly: Held) -> list[str]:
    """What a rerun's score file and its answers do not reproduce of the stored file.

    A score is centred on its fitted hours' median, so the answers are proved up to a constant
    per temperature; the run writes the very arrays it scores.

    Args:
        stored: The score file already read.
        rerun: The rerun's score file.
        answers: The rerun's answers, ``own`` and ``fleet`` as ``[hours, temperatures]``.
        hourly: The rerun's hours, the temperatures as ``targets`` and the ``fitted`` hours.
    """
    found = [name for name in STORED if not np.array_equal(stored[name], rerun[name])]
    if not np.array_equal(stored["scores"], rerun["scores"], equal_nan=True):
        found.append("scores")
    arms = [str(arm) for arm in stored["arms"]]
    laid = scored_hours(hourly)
    for family, key in ((FAMILY, "own"), (FLEET, "fleet")):
        if key not in answers:
            found.append(f"answers: no {key}")
            continue
        for name, series in reduced(deviations_of(answers[key], laid)).items():
            arm = f"{family}/{name}"
            kept = stored["scores"][arms.index(arm)]
            if not np.array_equal(series.astype(np.float32), kept, equal_nan=True):
                found.append(f"{arm} from the answers")
    return found


def same(stored: Path, rerun: Path) -> int:  # pragma: no cover - reads files
    """Compares every score file of the stored run with the rerun's; the count of excerpts apart."""
    paths = sorted(stored.glob("behaviour-*.npz"))
    apart = 0
    for path in paths:
        excerpt = path.name.removeprefix("behaviour-")
        found = differences(
            np.load(path),
            np.load(rerun / path.name),
            np.load(rerun / f"answers-{excerpt}"),
            np.load(rerun / f"hourly-{excerpt}"),
        )
        if found:
            apart += 1
            print(f"{excerpt.removesuffix('.npz')}: {', '.join(found)}", flush=True)
    print(f"{len(paths) - apart} of {len(paths)} excerpts the same", flush=True)
    return apart


def departure_families(name: str, residuals: Floats, fitted: int) -> dict[str, Floats]:
    """The departures of a model's residuals, by the hour and by the day, as its families."""
    families: dict[str, Floats] = {}
    for kind, scores in (
        ("departures", residual_departures(residuals, fitted)),
        ("daily", daily_departures(residuals, fitted)),
    ):
        families |= {f"{name}_{kind}/{arm}": series for arm, series in scores.items()}
    return families


def behaviour_family(name: str, answers: Floats, hourly: Hourly) -> dict[str, Floats]:
    """How far the temperatures lie from a model's answers, largest and mean, as a family."""
    far = reduced(deviations_of(answers, hourly))
    return {f"{name}/{reduction}": series for reduction, series in far.items()}


def appended(stored: Held, added: Mapping[str, Floats]) -> dict[str, NDArray[Any]]:
    """A score file with the arms added, every arm in name order.

    Raises:
        ValueError: If an arm added is one the file holds, or not over the file's hours.
    """
    arms = [str(arm) for arm in stored["arms"]]
    if clash := sorted(set(arms) & set(added)):
        raise ValueError(f"the file already holds {clash[0]}")
    hours = stored["scores"].shape[1]
    if wrong := sorted(name for name, series in added.items() if len(series) != hours):
        raise ValueError(f"{wrong[0]} is not over the file's {hours} hours")
    scores = dict(zip(arms, stored["scores"], strict=True)) | dict(added)
    names = sorted(scores)
    kept = {key: stored[key] for key in stored if key not in ("arms", "scores")}
    return kept | {
        "arms": np.asarray(names),
        "scores": np.stack([scores[name] for name in names]).astype(np.float32),
    }


def without(stored: Held, families: Sequence[str]) -> dict[str, NDArray[Any]]:
    """A score file without the families named."""
    arms = [str(arm) for arm in stored["arms"]]
    kept_at = [k for k, arm in enumerate(arms) if arm.split("/")[0] not in families]
    kept = {key: stored[key] for key in stored if key not in ("arms", "scores")}
    return kept | {
        "arms": np.asarray([arms[k] for k in kept_at]),
        "scores": stored["scores"][kept_at],
    }


def refuse_uneven(arms: Mapping[str, Sequence[str]]) -> None:
    """Refuse excerpts whose arms differ, or a family of one arm: a reading would drop them.

    Raises:
        ValueError: If two excerpts' files hold different arms, or a family holds one arm.
    """
    held = {excerpt: frozenset(names) for excerpt, names in arms.items()}
    first, *others = sorted(held)
    for excerpt in others:
        if held[excerpt] != held[first]:
            apart = sorted(held[excerpt] ^ held[first])
            raise ValueError(f"{excerpt} and {first} hold different arms, {apart[0]} first")
    families: dict[str, int] = {}
    # A series named without a detector, as the share of rows out of operation, is no family.
    for name in (name for name in held[first] if "/" in name):
        family = name.split("/")[0]
        families[family] = families.get(family, 0) + 1
    if alone := sorted(family for family, count in families.items() if count < 2):
        raise ValueError(f"the family {alone[0]} holds one arm, which a reading leaves out")


@dataclass(frozen=True)
class ErrorRow:
    """One temperature's errors over an excerpt's fitted hours that every model answers.

    Attributes:
        farm: The farm's letter.
        turbine: The turbine the excerpt was cut from.
        excerpt: The excerpt's name.
        temperature: Which temperature.
        hours: How many hours the errors are taken over.
        forecaster: The forecaster's mean absolute error.
        fleet: The farm's trees'.
        own: The excerpt's own trees', out of fold.
    """

    farm: str
    turbine: int
    excerpt: str
    temperature: int
    hours: int
    forecaster: float
    fleet: float
    own: float


def error_rows(
    farm: str,
    turbine: int,
    excerpt: str,
    targets: Floats,
    fitted: int,
    answers: Mapping[str, Floats],
    left_out: Bools,
) -> list[ErrorRow]:
    """Each temperature's errors over the fitted hours every model answers, none left out.

    A model's error is taken about the median of its residuals over those hours, as a score is:
    an answer off by a constant, as a model of other turbines' years is, scores nothing for it.

    Args:
        farm: The farm's letter.
        turbine: The excerpt's turbine.
        excerpt: The excerpt's name.
        targets: ``[hours, temperatures]``, the whole hours of normal operation.
        fitted: How many hours, from the first, are the fitted year.
        answers: ``forecaster``, ``fleet`` and ``own``, each ``[hours, temperatures]``.
        left_out: Per hour, whether it holds a row of a sibling excerpt's fault.
    """
    rows = []
    for t in range(targets.shape[1]):
        held = np.isfinite(targets[:fitted, t]) & ~left_out[:fitted]
        for kind in ("forecaster", "fleet", "own"):
            held &= np.isfinite(answers[kind][:fitted, t])
        if not held.any():
            continue
        errors = {}
        for kind in ("forecaster", "fleet", "own"):
            residuals = targets[:fitted, t][held] - answers[kind][:fitted, t][held]
            errors[kind] = missed(residuals)
        rows.append(ErrorRow(farm, turbine, excerpt, t, int(held.sum()), **errors))
    return rows


def ratio_over_turbines(
    rows: Sequence[ErrorRow], *, resamples: int = 2000, seed: int = 1
) -> tuple[float, float, float]:
    """The forecaster's error over the farm's trees', and its 95 % interval over the turbines.

    The geometric mean over an excerpt's temperatures, then over a turbine's excerpts, then over
    the turbines; the interval draws the turbines again within each farm.
    """
    by_excerpt: dict[tuple[str, int, str], list[float]] = {}
    for row in rows:
        if row.forecaster > 0.0 and row.fleet > 0.0:
            key = (row.farm, row.turbine, row.excerpt)
            by_excerpt.setdefault(key, []).append(np.log(row.forecaster / row.fleet))
    by_turbine: dict[tuple[str, int], list[float]] = {}
    for (farm, turbine, _), logs in by_excerpt.items():
        by_turbine.setdefault((farm, turbine), []).append(float(np.mean(logs)))
    turbines = sorted(by_turbine)
    per_turbine = np.asarray([np.mean(by_turbine[key]) for key in turbines])
    farms = np.asarray([farm for farm, _ in turbines])
    draws = np.random.default_rng(seed)
    means = []
    for _ in range(resamples):
        drawn = np.concatenate(
            [
                draws.choice(per_turbine[farms == farm], int((farms == farm).sum()))
                for farm in sorted(set(farms))
            ]
        )
        means.append(drawn.mean())
    low, high = np.percentile(means, [2.5, 97.5])
    return float(np.exp(per_turbine.mean())), float(np.exp(low)), float(np.exp(high))


def error_level(point: float, low: float, high: float) -> str:
    """Whether the forecaster misses more than the farm's trees, less, or about as much."""
    if point > WORSE and low > 1.0:
        return "worse"
    if point < BETTER and high < 1.0:
        return "better"
    return "comparable"


def stand_in(fleet: Floats, shift: int) -> Floats:
    """The farm's trees' answers moved ``shift`` hours on: a forecaster's shape with no skill."""
    moved: Floats = np.roll(fleet, shift, axis=0)
    return moved


def saved(out: Path, name: str, arrays: Mapping[str, Any]) -> None:  # pragma: no cover
    """A score file written under another name first, so a stopped run leaves no half of one."""
    partial = out / f"partial-{name}"
    np.savez_compressed(partial, **dict(arrays))
    partial.replace(out / name)


def added_families(
    variant: str, answers: Floats, fleet: Floats, hourly: Hourly, held: Bools
) -> dict[str, Floats]:
    """The families a reading of a forecaster's variant adds to an excerpt's score file.

    The forecaster's and the farm's trees' on the cells both answer, hour by temperature, none
    of an hour whose input holds a stop, so the two differ in their residuals alone; and the
    departures of the farm's trees' residuals on every hour of theirs.
    """
    name = detector_of(variant)
    cells = common_cells({name: hourly.targets - answers, TREES: hourly.targets - fleet}, held)
    read = np.where(cells, answers, np.nan)
    return (
        behaviour_family(name, read, hourly)
        | departure_families(name, hourly.targets - read, hourly.fitted)
        | behaviour_family(TREES_AS_READ, np.where(cells, fleet, np.nan), hourly)
        | departure_families(TREES, hourly.targets - fleet, hourly.fitted)
    )


def held_of(hourly: Held, variant: str) -> Bools:
    """Per hour, whether a variant's input holds a stop, by the rotor's speed it is handed."""
    return holds_stop(stops_in(hourly), reach_of(VARIANTS[variant]))


def assembled_excerpt(
    trees: Path, departures: Path, out: Path, label: str, variant: str, answers: Floats
) -> list[str]:  # pragma: no cover - reads files
    """One excerpt's pair of score files with the forecaster's and the trees' residual families."""
    hourly = np.load(trees / f"hourly-{label}.npz")
    fleet = np.load(trees / f"answers-{label}.npz")["fleet"]
    added = added_families(variant, answers, fleet, scored_hours(hourly), held_of(hourly, variant))
    behaviour = appended(np.load(trees / f"behaviour-{label}.npz"), added)
    departed = without(np.load(departures / f"departures-{label}.npz"), DROPPED)
    if clash := sorted({str(a) for a in behaviour["arms"]} & {str(a) for a in departed["arms"]}):
        raise ValueError(f"{label}: both files hold {clash[0]}, which a reading would overwrite")
    for kind, arrays in (("behaviour", behaviour), ("departures", departed)):
        saved(out, f"{kind}-{label}.npz", arrays)
    return [str(a) for a in behaviour["arms"]] + [str(a) for a in departed["arms"]]


def answers_for(
    arguments: argparse.Namespace, label: str
) -> Floats:  # pragma: no cover - reads files
    """The forecaster's answers of an excerpt, or the stand-in for them, its hours checked."""
    hourly_path = arguments.trees / f"hourly-{label}.npz"
    if arguments.stand_in is not None:
        return stand_in(
            np.load(arguments.trees / f"answers-{label}.npz")["fleet"], arguments.stand_in
        )
    wanted = Provenance(
        file_digest(hourly_path), VARIANTS[arguments.variant], arguments.commit, dirty=False
    )
    answers: Floats = kept(arguments.chronos / answers_name(arguments.variant, label), wanted)[
        "answers"
    ]
    return answers


def assemble(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Every read excerpt's score files for a reading, then read back as the reading loads them."""
    arguments.out.mkdir(parents=True, exist_ok=True)
    events = read_events(arguments.root)
    labels = [f"{e.farm}-{e.event}" for e in events]
    with ProcessPoolExecutor(max_workers=arguments.jobs) as pool:
        arms = dict(
            zip(
                labels,
                pool.map(
                    assembled_excerpt,
                    [arguments.trees] * len(labels),
                    [arguments.departures] * len(labels),
                    [arguments.out] * len(labels),
                    labels,
                    [arguments.variant] * len(labels),
                    [answers_for(arguments, label) for label in labels],
                ),
                strict=True,
            )
        )
    refuse_uneven(arms)
    expected = sorted({arm.split("/")[0] for arm in next(iter(arms.values()))})
    read = sorted(families_of(loaded(arguments.root, arguments.out, partial=False)))
    if read != expected:
        raise SystemExit(f"the reading would load {read}, not {expected}")
    print(f"{len(labels)} excerpts, families: {', '.join(read)}", flush=True)
    if arguments.stand_in is not None:
        return
    siblings = dict(np.load(arguments.siblings))
    rows = []
    for event, label in zip(events, labels, strict=True):
        hourly = np.load(arguments.trees / f"hourly-{label}.npz")
        trees = np.load(arguments.trees / f"answers-{label}.npz")
        rows += error_rows(
            event.farm,
            event.turbine,
            label,
            hourly["targets"],
            int(hourly["fitted"]),
            {
                "forecaster": answers_for(arguments, label),
                "fleet": trees["fleet"],
                "own": trees["own"],
            },
            # The hours the forecaster's scores are not read in carry no error either.
            siblings[label] | held_of(hourly, arguments.variant),
        )
    written(arguments.out / "errors.csv", [asdict(row) for row in rows])
    point, low, high = ratio_over_turbines(rows)
    print(
        f"error over the farm's trees: {point:.3f} [{low:.3f}; {high:.3f}], "
        f"{error_level(point, low, high)}",
        flush=True,
    )


# Placebo events an excerpt lays in its fitted year, and how often labels and pairs are drawn.
PLACEBOS = 5
PLACEBO_SHUFFLES = 2000
# How closely a detector's placebo statistic may follow the share of a span's hours not read:
# the trees' and the departures' follow it at 0.07 or less by rank.
MOST_FOLLOWING = 0.2
# The chance under which a pair's difference on placebo events is taken for one.
PAIR_LEVEL = 0.05


def unread_by_hour(row_hour: NDArray[np.int64], row_read: Bools, hours: int) -> Floats:
    """Per hour, the share of its rows not read; one where it holds no row."""
    rows = np.bincount(row_hour, minlength=hours)
    read = np.bincount(row_hour, weights=row_read, minlength=hours)
    with np.errstate(invalid="ignore", divide="ignore"):
        share: Floats = np.where(rows > 0, 1.0 - read / rows, 1.0)
    return share


def placebo_starts(fitted: int, length: int, blocked: Bools, label: str, seed: int) -> list[int]:
    """Where an excerpt's placebo events of its event's length start, in the seed's order.

    In the fitted year, none of their hours blocked: a sibling's fault is no placebo.
    """
    held = np.concatenate([[0], np.cumsum(blocked[:fitted])])
    starts = [
        start for start in range(fitted - length + 1) if held[start + length] - held[start] == 0
    ]
    ranked = sorted(starts, key=lambda start: seeded_rank(seed, "placebo", label, start))
    return sorted(ranked[:PLACEBOS])


def placebo_statistic(scores: Floats, start: int, length: int, fitted: int) -> float | None:
    """The reading's statistic of a placebo event against the rest of the fitted year."""
    year = scores[:fitted]
    block = year[start : start + length]
    series = np.concatenate([year[:start], year[start + length :], block])
    begins = len(series) - length
    return unusualness(series, fitted=begins, first=begins, last=len(series) - 1)


@dataclass(frozen=True)
class PlaceboRow:
    """One placebo event of an excerpt as a detector reads it.

    Attributes:
        farm: The farm's letter.
        turbine: The excerpt's turbine.
        excerpt: The excerpt's name.
        anomaly: Whether the excerpt's own event is a fault.
        arm: The detector.
        start: The placebo's first hour.
        statistic: The reading's statistic of it; missing where the year cannot set one.
        unread: The share of its hours' rows the instrument does not read.
    """

    farm: str
    turbine: int
    excerpt: str
    anomaly: bool
    arm: str
    start: int
    statistic: float
    unread: float


def excerpt_means(rows: Sequence[PlaceboRow], arm: str) -> dict[str, float]:
    """A detector's mean placebo statistic by excerpt, where it gives one."""
    held: dict[str, list[float]] = {}
    for row in rows:
        if row.arm == arm and np.isfinite(row.statistic):
            held.setdefault(row.excerpt, []).append(row.statistic)
    return {excerpt: float(np.mean(values)) for excerpt, values in held.items()}


def placebo_reading(rows: Sequence[PlaceboRow], arm: str, seed: int = 1) -> dict[str, object]:
    """A detector on placebo events: how it follows their unread rows, and the excerpts' labels.

    How closely, by rank, the statistic follows the share of a placebo's rows not read; and the
    area of the excerpts' mean placebo statistic with their true labels, against the labels
    shuffled inside each farm, two-sided. A placebo holds no fault, so an area away from a half
    is the reading's own.
    """
    own = [r for r in rows if r.arm == arm and np.isfinite(r.statistic)]
    following = float(spearmanr([r.statistic for r in own], [r.unread for r in own]).statistic)
    means = excerpt_means(rows, arm)
    of = {r.excerpt: r for r in own}
    excerpts = sorted(means)
    ranking = Ranking(
        statistics=np.asarray([[means[e] for e in excerpts]]),
        anomaly=np.asarray([of[e].anomaly for e in excerpts], dtype=np.bool_),
        farms=[of[e].farm for e in excerpts],
    )
    area = float(ranking.areas()[0])
    shuffled = ranking.shuffled_areas(PLACEBO_SHUFFLES, seed)[:, 0]
    chance = float((np.abs(shuffled - 0.5) >= abs(area - 0.5) - 1e-12).mean())
    return {
        "arm": arm,
        "placebos": len(own),
        "following": round(following, 4),
        "area": round(area, 4),
        "chance": round(chance, 4),
        "follows": abs(following) > MOST_FOLLOWING,
    }


def placebo_pair(
    rows: Sequence[PlaceboRow], first: str, second: str, seed: int = 1
) -> dict[str, object]:
    """Two detectors' areas on placebo events, and the chance of their difference.

    On the excerpts both give a statistic. The chance swaps the two detectors' statistics in
    all of a turbine's excerpts at once, each turbine by a coin, two-sided, as the reading's
    pairs are judged: with no fault to find, two detectors read on the same hours differ by
    nothing but chance.
    """
    one, other = excerpt_means(rows, first), excerpt_means(rows, second)
    of = {r.excerpt: r for r in rows}
    excerpts = sorted(set(one) & set(other))
    pair = np.asarray([[one[e] for e in excerpts], [other[e] for e in excerpts]])
    ranking = Ranking(
        statistics=pair,
        anomaly=np.asarray([of[e].anomaly for e in excerpts], dtype=np.bool_),
        farms=[of[e].farm for e in excerpts],
    )
    turbines = np.unique([f"{of[e].farm}-{of[e].turbine}" for e in excerpts], return_inverse=True)[
        1
    ]
    observed = float(np.subtract(*ranking.areas()))
    draws = np.random.default_rng(seed)
    reached = 0
    for _ in range(PLACEBO_SHUFFLES):
        swapped = draws.random(turbines.max() + 1)[turbines] < 0.5
        drawn = replace(ranking, statistics=np.where(swapped, pair[::-1], pair))
        reached += abs(float(np.subtract(*drawn.areas()))) >= abs(observed) - 1e-12
    chance = float((1 + reached) / (1 + PLACEBO_SHUFFLES))
    return {
        "first": first,
        "second": second,
        "excerpts": len(excerpts),
        "difference": round(observed, 4),
        "chance": round(chance, 4),
        "differs": chance < PAIR_LEVEL,
    }


def series_of(held: Held) -> dict[str, Floats]:
    """A score file's hourly series by detector."""
    return {
        str(arm): scores.astype(np.float64)
        for arm, scores in zip(held["arms"], held["scores"], strict=True)
    }


def placebo(arguments: argparse.Namespace) -> None:  # pragma: no cover - reads files
    """Every ranked excerpt's placebo events for the detectors named, and whether the gate holds."""
    siblings = dict(np.load(arguments.siblings))
    arms = list(dict.fromkeys([*arguments.arms, *(arm for pair in arguments.pair for arm in pair)]))
    rows: list[PlaceboRow] = []
    for event in read_events(arguments.root):
        if not event.ranked:
            continue
        label = f"{event.farm}-{event.event}"
        departures = np.load(arguments.scores / f"departures-{label}.npz")
        behaviour = np.load(arguments.scores / f"behaviour-{label}.npz")
        fitted = int(behaviour["fitted"])
        length = arguments.length or int(behaviour["last"] - behaviour["first"]) + 1
        hours = behaviour["scores"].shape[1]
        unread = unread_by_hour(departures["row_hour"], departures["row_normal"], hours)
        blocked = siblings[label]
        series = series_of(departures) | series_of(behaviour)
        starts = placebo_starts(fitted, length, blocked, label, arguments.seed)
        for arm in arms:
            if arm not in series:
                raise SystemExit(f"{label}: neither score file holds {arm}")
            scores = np.where(blocked, np.nan, settled(series[arm], SETTLING))
            for start in starts:
                value = placebo_statistic(scores, start, length, fitted)
                rows.append(
                    PlaceboRow(
                        event.farm,
                        event.turbine,
                        label,
                        event.anomaly,
                        arm,
                        start,
                        np.nan if value is None else value,
                        float(unread[start : start + length].mean()),
                    )
                )
    written(arguments.out, [asdict(row) for row in rows])
    readings = [placebo_reading(rows, arm, arguments.seed) for arm in arms]
    pairs = [placebo_pair(rows, first, second, arguments.seed) for first, second in arguments.pair]
    for line in (*readings, *pairs):
        print(" | ".join(f"{key} {value}" for key, value in line.items()), flush=True)
    failed = [r["arm"] for r in readings if r["arm"] in arguments.arms and r["follows"]]
    failed += [f"{p['first']} against {p['second']}" for p in pairs if p["differs"]]
    if failed and not arguments.length:
        raise SystemExit(f"the placebo gate does not hold for {failed[0]}: find the cause")


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads files
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    compared = commands.add_parser("same", help="a rerun of the trees against the stored run")
    compared.add_argument("--stored", type=Path, required=True)
    compared.add_argument("--rerun", type=Path, required=True)
    assembling = commands.add_parser("assemble", help="the score files a reading loads")
    assembling.add_argument("--root", type=Path, required=True)
    assembling.add_argument("--trees", type=Path, required=True)
    assembling.add_argument("--departures", type=Path, required=True)
    assembling.add_argument("--siblings", type=Path, required=True, help="care_known_truth's")
    assembling.add_argument("--out", type=Path, required=True)
    assembling.add_argument("--variant", choices=tuple(VARIANTS), required=True)
    answered = assembling.add_mutually_exclusive_group(required=True)
    answered.add_argument("--chronos", type=Path)
    assembling.add_argument("--commit", default="", help="the declaration's, for --chronos")
    answered.add_argument("--stand-in", type=int, metavar="HOURS", help="the trees moved on")
    assembling.add_argument("--jobs", type=int, default=4)
    gated = commands.add_parser("placebo", help="the gate before a reading of new families")
    gated.add_argument("--root", type=Path, required=True)
    gated.add_argument("--scores", type=Path, required=True)
    gated.add_argument("--siblings", type=Path, required=True, help="care_known_truth's")
    gated.add_argument("--arms", nargs="+", default=[], help="held to their unread rows")
    gated.add_argument(
        "--pair",
        nargs=2,
        action="append",
        default=[],
        metavar=("FIRST", "SECOND"),
        help="two detectors of the same hours, held to no difference",
    )
    gated.add_argument("--length", type=int, help="placebos of one length, reported, no gate")
    gated.add_argument("--out", type=Path, required=True)
    gated.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args(argv)
    if arguments.command == "same" and same(arguments.stored, arguments.rerun):
        raise SystemExit(1)
    if arguments.command == "assemble":
        if arguments.chronos is not None and not arguments.commit:
            parser.error("--chronos needs the declaration's --commit")
        assemble(arguments)
    if arguments.command == "placebo":
        placebo(arguments)


if __name__ == "__main__":  # pragma: no cover
    main()
