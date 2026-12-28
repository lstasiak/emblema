r"""A model of normal behaviour over the fault benchmark's excerpts, hour by hour.

The comparator the wind industry would reach for: each component temperature of an hour answered
from the hour's operating conditions (wind speed, active power, rotor speed, pitch and the
temperatures outside) and the mean power of the 3, 6 and 24 hours before, which carries what the
components have stored; never from the temperature's own past, which follows a fault as it
grows. An hour's score is how far the temperatures lie from their answers, each in the robust
deviations of its own residuals, the largest or the mean over the temperatures.

The model is fitted on the excerpt's fitted year. Its residuals over that year are taken out of
fold, the year cut into weeks dealt to six folds in turn so every fold holds every season; a
model fitted on a week would put its residuals there far below those of the scored window, and
the year's blocks, which the scored event is read beside, would look too quiet. The scored
window is answered by the model of the whole year.

Beside, descriptively, the turbine with no history: the same model fitted on the fitted years of
the farm's other turbines that are read and none of the excerpt's own rows; its residuals are
still centred and scaled over the excerpt's own year, as the event is still read beside it.

A condition can fail inside its range: an outside temperature that reads ninety degrees. An hour
in which a condition's mean lies beyond what the farm's other turbines read (``held_to_spans``)
is answered by no model and fitted on by none; an excerpt whose condition failed for good holds
no reading of it, by the reader, and has no score. What a failed sensor wrote is not lost: the
share of an hour's readings the reader took
for a failed sensor's is written beside the models as an answer with no model (``ALARM``).

    uv run scripts/care_normal_behaviour_scores.py --root data/raw/care/CARE_To_Compare \\
        --out DIR --form trees [--farm A B C] [--event FARM NUMBER]... [--seed 1] [--jobs 8] \\
        [--answers]

Writes ``hourly-<farm>-<event>.npz``, each excerpt's hours as the model reads them, the share
of each hour's readings that were a failed sensor's (``alarm``) and, for a forecaster, every
row's hourly means with the sensors' names, anew for every excerpt of the farms named, since a
farm's model reads them all and a condition is held to the others' span;
then ``behaviour-<farm>-<event>.npz`` per excerpt, as ``care_departure_scores.py`` writes its
files, and with ``--answers`` beside it ``answers-<farm>-<event>.npz``, every temperature's
answers by both models; and prints per excerpt the share of the temperatures' variance the
out-of-fold answers explain.
The excerpts run side by side, a fit on one thread. Refuses to run where torch is loaded, whose
OpenMP the trees' must not meet.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.catalog.domain.channels.channel_statistics import MAD_TO_DEVIATION  # noqa: E402
from scripts.care_chronos2_answers import source_state  # noqa: E402
from scripts.care_excerpts import (  # noqa: E402
    FARMS,
    POWER,
    Event,
    Excerpt,
    Hours,
    Sensors,
    beyond_span,
    chosen,
    read_events,
    read_excerpt,
    sensors_of,
    typical_span,
)
from scripts.cold_start_cells import Ridge  # noqa: E402
from scripts.fleet_tree_answers import MOST_ROWS, Fit, xgboost_fit  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

FAMILY = "normal_behaviour"
FLEET = "normal_behaviour_fleet"
# The answer with no model: the share of an hour's readings that were a failed sensor's.
ALARM = "range_alarm"
ALARM_SHARE = f"{ALARM}/share"
# The hours before an hour over which the power's mean is known to the model.
LOADS = (3, 6, 24)
FOLDS = 6
HOURS_PER_WEEK = 168


@dataclass(frozen=True)
class Hourly:
    """An excerpt as a normal-behaviour model reads it.

    Attributes:
        features: ``[hours, conditions + loads]``, missing where an hour is not whole, the
            hours before it hold too little power, or a condition lies beyond the span the
            farm's other turbines keep to.
        targets: ``[hours, temperatures]``, the whole hours' means.
        fitted: How many hours, from the first, the model may be fitted on.
    """

    features: Floats
    targets: Floats
    fitted: int

    @classmethod
    def of(cls, excerpt: Excerpt, hours: Hours, sensors: Sensors) -> Hourly:
        conditions = hours.readings(excerpt.values[:, excerpt.columns_at(sensors.conditions)])
        targets = hours.readings(excerpt.values[:, excerpt.columns_at(sensors.temperatures)])
        power = excerpt.values[:, excerpt.columns_at(sensors.conditions[POWER : POWER + 1])[0]]
        return cls(
            features=np.column_stack(
                [conditions.mean(axis=2), loads_before(hourly_mean(power, hours))]
            ),
            targets=targets.mean(axis=2),
            fitted=hours.fitted,
        )


def hourly_mean(values: Floats, hours: Hours) -> Floats:
    """Per hour, the mean of the rows that hold a reading, whatever their status."""
    held = ~np.isnan(values)
    count = np.bincount(hours.of_row[held], minlength=hours.count)
    total = np.bincount(hours.of_row[held], weights=values[held], minlength=hours.count)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean: Floats = np.where(count > 0, total / count, np.nan)
    return mean


def context_of(excerpt: Excerpt, hours: Hours, sensors: Sensors) -> Floats:
    """``[hours, temperatures + conditions]``: every row's hourly means, whatever their status.

    What a forecaster reads of the hours before the one it answers: a stopped turbine's hours
    count, as they do for the loads, so the components cooling through a stop are seen.
    """
    columns = excerpt.columns_at([*sensors.temperatures, *sensors.conditions])
    return np.column_stack([hourly_mean(excerpt.values[:, column], hours) for column in columns])


def loads_before(power: Floats) -> Floats:
    """``[hours, loads]``: the mean power of the hours before each hour, the hour itself left out.

    Missing where fewer than half of them hold a reading. A stopped turbine's hours count, since
    the components cool through them. Each mean is summed over its own hours, so the same hours
    give the same load to the last bit wherever an excerpt starts.
    """
    loads = np.full((len(power), len(LOADS)), np.nan)
    for column, reach in enumerate(LOADS):
        before = sliding_window_view(np.concatenate([np.full(reach, np.nan), power]), reach)[:-1]
        known = (~np.isnan(before)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(np.isnan(before), 0.0, before).sum(axis=1) / known
        loads[:, column] = np.where(known * 2 >= reach, mean, np.nan)
    return loads


def folds_of(hours: int) -> Ints:
    """Each hour's fold: the weeks dealt to the folds in turn."""
    dealt: Ints = (np.arange(hours) // HOURS_PER_WEEK) % FOLDS
    return dealt


def ridge_fit(
    rows: Floats, targets: Floats, seed: int, *, clipped: bool = True
) -> Callable[[Floats], Floats]:
    """A ridge on the standardised rows, its penalty the one each half answers the other best by.

    ``clipped``, it answers a row beyond the span of those it was fitted on as the span's end;
    otherwise the line runs on.
    """
    centre, spread = rows.mean(axis=0), rows.std(axis=0)
    spread = np.where(spread > 0.0, spread, 1.0)
    ridge = Ridge.fitted((rows - centre) / spread, targets)

    def answer(new: Floats) -> Floats:
        if ridge is None:
            return np.full(len(new), np.nan)
        scaled = (new - centre) / spread
        if clipped:
            scaled = np.clip(scaled, ridge.low, ridge.high)
        answers: Floats = scaled @ ridge.weights + ridge.intercept
        return answers

    return answer


def answers_of(hourly: Hourly, target: int, fit: Fit, seed: int) -> Floats:
    """One temperature's answer in every hour whose features are whole.

    Over the fitted hours out of fold; after them by the model of all the fitted hours.
    """
    rows, values = hourly.features, hourly.targets[:, target]
    whole = np.isfinite(rows).all(axis=1)
    known = whole & np.isfinite(values)
    known[hourly.fitted :] = False
    answers = np.full(len(values), np.nan)
    if known.sum() < 2 * FOLDS:
        return answers
    folds = folds_of(len(values))
    for fold in range(FOLDS):
        held = whole & (folds == fold)
        held[hourly.fitted :] = False
        fitted_on = known & (folds != fold)
        if held.any() and fitted_on.any():
            answers[held] = fit(rows[fitted_on], values[fitted_on], seed)(rows[held])
    after = whole.copy()
    after[: hourly.fitted] = False
    if after.any():
        answers[after] = fit(rows[known], values[known], seed)(rows[after])
    return answers


def fleet_answers(
    hourly: Hourly, others: Sequence[Hourly], target: int, fit: Fit, seed: int
) -> Floats:
    """One temperature's answer in every whole hour by a model of the other turbines' years."""
    rows = np.concatenate([other.features[: other.fitted] for other in others])
    values = np.concatenate([other.targets[: other.fitted, target] for other in others])
    known = np.isfinite(rows).all(axis=1) & np.isfinite(values)
    table = np.column_stack([rows[known], values[known]])
    # Two excerpts of a turbine can hold the same year; each of its hours is fitted on once,
    # in the order the hours were read.
    table = table[np.sort(np.unique(table, axis=0, return_index=True)[1])]
    if len(table) > MOST_ROWS:
        kept = np.random.default_rng(seed).choice(len(table), MOST_ROWS, replace=False)
        table = table[np.sort(kept)]
    answers = np.full(len(hourly.targets), np.nan)
    whole = np.isfinite(hourly.features).all(axis=1)
    if len(table) >= 2 * FOLDS and whole.any():
        answers[whole] = fit(table[:, :-1], table[:, -1], seed)(hourly.features[whole])
    return answers


def scale_of(residuals: Floats, fitted: int) -> tuple[float, float] | None:
    """The centre and spread a temperature's residuals are measured in; None with no fitted one.

    The fitted hours' median and robust deviation about it; their standard deviation where most
    residuals agree.
    """
    year = residuals[:fitted][np.isfinite(residuals[:fitted])]
    if not len(year):
        return None
    centre = float(np.median(year))
    spread = MAD_TO_DEVIATION * float(np.median(np.abs(year - centre)))
    if spread <= 0.0:
        spread = float(year.std()) or 1.0
    return centre, spread


def deviations(answers: Floats, values: Floats, fitted: int) -> Floats:
    """How far a temperature lies from its answer, in the fitted hours' residuals' scale."""
    residuals = values - answers
    scale = scale_of(residuals, fitted)
    if scale is None:
        return np.full(len(values), np.nan)
    centre, spread = scale
    far: Floats = np.abs(residuals - centre) / spread
    return far


def reduced(far: Floats) -> dict[str, Floats]:
    """The hour's largest deviation over its temperatures and their mean.

    Missing where no temperature has one.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {"max": np.nanmax(far, axis=1), "mean": np.nanmean(far, axis=1)}


def explained(answers: Floats, values: Floats, fitted: int) -> float:
    """The share of a temperature's variance over the fitted hours its answers explain."""
    held = np.isfinite(answers[:fitted]) & np.isfinite(values[:fitted])
    if held.sum() < 2:
        return float("nan")
    spread = float(values[:fitted][held].var())
    missed = float(((values[:fitted][held] - answers[:fitted][held]) ** 2).mean())
    return 1.0 - missed / spread if spread > 0.0 else float("nan")


@dataclass(frozen=True)
class TemperatureAnswers:
    """Every temperature's answers over an excerpt's hours.

    Attributes:
        own: ``[hours, temperatures]`` by the model of the excerpt's year, out of fold over it.
        fleet: The same by the model of the farm's other turbines; None for an excerpt alone in
            its farm.
        shares: Per temperature, the share of its fitted hours' variance the own answers explain.
    """

    own: Floats
    fleet: Floats | None
    shares: Floats


def temperature_answers(
    hourly: Hourly, others: Sequence[Hourly], fit: Fit, seed: int
) -> TemperatureAnswers:
    """Each temperature answered by the excerpt's own model and, beside others, by the farm's."""
    temperatures = hourly.targets.shape[1]
    own = np.full(hourly.targets.shape, np.nan)
    fleet = np.full(hourly.targets.shape, np.nan) if others else None
    shares = np.full(temperatures, np.nan)
    for target in range(temperatures):
        own[:, target] = answers_of(hourly, target, fit, seed)
        shares[target] = explained(own[:, target], hourly.targets[:, target], hourly.fitted)
        if fleet is not None:
            fleet[:, target] = fleet_answers(hourly, others, target, fit, seed)
    return TemperatureAnswers(own=own, fleet=fleet, shares=shares)


def deviations_of(answers: Floats, hourly: Hourly) -> Floats:
    """``[hours, temperatures]``: how far each temperature lies from its answer."""
    far = np.full(hourly.targets.shape, np.nan)
    for target in range(hourly.targets.shape[1]):
        far[:, target] = deviations(answers[:, target], hourly.targets[:, target], hourly.fitted)
    return far


def scored(answered: TemperatureAnswers, hourly: Hourly) -> dict[str, Floats]:
    """The score series by family and reduction, from every temperature's answers."""
    scores = {
        f"{FAMILY}/{name}": series
        for name, series in reduced(deviations_of(answered.own, hourly)).items()
    }
    if answered.fleet is not None:
        scores |= {
            f"{FLEET}/{name}": series
            for name, series in reduced(deviations_of(answered.fleet, hourly)).items()
        }
    return scores


def behaviour_scores(
    hourly: Hourly, others: Sequence[Hourly], fit: Fit, seed: int
) -> tuple[dict[str, Floats], Floats]:
    """An excerpt's score series by family and reduction, and each temperature's share explained."""
    answered = temperature_answers(hourly, others, fit, seed)
    return scored(answered, hourly), answered.shares


def others_of(event: Event, every: Sequence[Event]) -> list[Event]:
    """The farm's excerpts of other turbines, which a model for a turbine with no history reads.

    The turbine's own other excerpts are left out: their fitted years can hold this excerpt's
    scored rows.
    """
    return [other for other in every if other.farm == event.farm and other.turbine != event.turbine]


def other_spans(
    turbine: int, years: Mapping[int, Sequence[Floats]]
) -> list[tuple[float, float]] | None:
    """Per condition, the typical span of the farm's other turbines over their fitted hours.

    ``years`` holds, per turbine, its excerpts' fitted hours, ``[hours, conditions]`` each. A
    turbine that is not among them is held to them all, as one held unread is to its farm's
    read turbines. None where there is no other turbine: then no condition can be held to
    anything.
    """
    others = [np.concatenate(parts) for other, parts in years.items() if other != turbine]
    if not others:
        return None
    return [
        typical_span([year[:, condition] for year in others])
        for condition in range(others[0].shape[1])
    ]


def held_to(
    features: Floats, context: Floats, temperatures: int, spans: Sequence[tuple[float, float]]
) -> tuple[Floats, Floats, int, int]:
    """An excerpt's hours with the conditions beyond the other turbines' spans made missing.

    An hour whose features hold such a condition loses every feature, so no model answers it or
    is fitted on it; in ``context``, laid ``[hours, temperatures + conditions]`` over every row
    whatever its status, the condition alone goes missing. Also returns how many hours with
    whole features were lost and how many of the context's conditions were made missing.
    """
    beyond = np.column_stack(
        [beyond_span(features[:, condition], span) for condition, span in enumerate(spans)]
    )
    lost = beyond.any(axis=1)
    whole = ~np.isnan(features).any(axis=1)
    held = np.where(lost[:, None], np.nan, features)
    read = context.copy()
    removed = 0
    for condition, span in enumerate(spans):
        column = temperatures + condition
        out = beyond_span(context[:, column], span)
        read[out, column] = np.nan
        removed += int(out.sum())
    return held, read, int((lost & whole).sum()), removed


def held_to_spans(paths: Mapping[tuple[str, int], Path], every: Sequence[Event]) -> list[str]:
    """Every laid excerpt held to its farm's other turbines' spans, in place; what each lost."""
    years: dict[str, dict[int, list[Floats]]] = {}
    for event in every:
        held = np.load(paths[event.farm, event.event])
        conditions = len(held["conditions"])
        years.setdefault(event.farm, {}).setdefault(event.turbine, []).append(
            held["features"][: int(held["fitted"]), :conditions]
        )
    lines: list[str] = []
    for event in every:
        path = paths[event.farm, event.event]
        # A file held before says what it lost then; it is counted anew.
        held = {name: array for name, array in np.load(path).items() if name != "unanswered"}
        spans = other_spans(event.turbine, years[event.farm])
        lost = removed = 0
        if spans is not None:
            held["features"], held["context"], lost, removed = held_to(
                held["features"], held["context"], held["targets"].shape[1], spans
            )
        partial = path.with_name(f"partial-{path.name}")
        np.savez_compressed(partial, **held, unanswered=lost)
        partial.replace(path)
        if lost or removed:
            lines.append(
                f"{event.farm}-{event.event}: {lost} hours answered by no model and {removed} "
                "conditions of hours of any status, beyond the other turbines' span"
            )
    return lines


def laid(root: Path, event: Event, out: Path) -> Path:  # pragma: no cover - reads files
    """An excerpt's hours as the model reads them, written anew by every run."""
    path = out / f"hourly-{event.farm}-{event.event}.npz"
    excerpt = read_excerpt(root, event)
    hours = Hours.of(excerpt)
    sensors = sensors_of(root, event.farm)
    hourly = Hourly.of(excerpt, hours, sensors)
    # Written under another name first, so a run that is stopped leaves no half-written file.
    partial = out / f"partial-{event.farm}-{event.event}.npz"
    np.savez_compressed(
        partial,
        features=hourly.features,
        targets=hourly.targets,
        fitted=hours.fitted,
        first=hours.first,
        last=hours.last,
        context=context_of(excerpt, hours, sensors),
        temperatures=np.asarray(sensors.temperatures),
        conditions=np.asarray(sensors.conditions),
        alarm=hours.failed_share(
            excerpt.failed[:, excerpt.columns_at([*sensors.temperatures, *sensors.conditions])]
        ),
    )
    partial.replace(path)
    return path


def written(
    own: Path,
    others: Sequence[Path],
    out: Path,
    form: str,
    seed: int,
    keep_answers: bool,
    commit: str,
    dirty: bool,
) -> str:  # pragma: no cover - reads files
    """One excerpt's score file from its hours and the other turbines', and its answers if kept.

    The file says the commit it was scored at and whether a tracked file differed from it, so
    a reading can refuse the scores of other code.
    """
    if "torch" in sys.modules:
        raise SystemExit("torch is loaded: XGBoost's OpenMP must not share its process")
    fit = xgboost_fit(1) if form == "trees" else ridge_fit
    held = np.load(own)
    hourly = Hourly(held["features"], held["targets"], int(held["fitted"]))
    beside = []
    for path in others:
        other = np.load(path)
        beside.append(Hourly(other["features"], other["targets"], int(other["fitted"])))
    answered = temperature_answers(hourly, beside, fit, seed)
    scores, shares = scored(answered, hourly), answered.shares
    scores[ALARM_SHARE] = held["alarm"]
    names = sorted(scores)
    name = own.name.removeprefix("hourly-")
    if keep_answers:
        if answered.fleet is None:
            np.savez_compressed(out / f"answers-{name}", own=answered.own)
        else:
            np.savez_compressed(out / f"answers-{name}", own=answered.own, fleet=answered.fleet)
    np.savez_compressed(
        out / f"behaviour-{name}",
        arms=np.asarray(names),
        scores=np.stack([scores[series] for series in names]).astype(np.float32),
        fitted=held["fitted"],
        first=held["first"],
        last=held["last"],
        explained=shares,
        commit=np.asarray(commit),
        dirty=np.asarray(dirty),
    )
    label, known = name.removesuffix(".npz"), shares[np.isfinite(shares)]
    if not len(known):
        return f"{label}: no temperature answered"
    return (
        f"{label}: {len(known)} of {hourly.targets.shape[1]} temperatures answered, median share "
        f"explained {np.median(known):.3f}, least {known.min():.3f}"
    )


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads files
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--form", choices=("trees", "ridge"), required=True)
    parser.add_argument("--farm", nargs="+", default=list(FARMS), choices=FARMS)
    parser.add_argument("--event", nargs=2, action="append", default=[], metavar=("FARM", "NUMBER"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--answers", action="store_true", help="also keep every answer")
    arguments = parser.parse_args(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    every = [event for event in read_events(arguments.root) if event.farm in arguments.farm]
    with ProcessPoolExecutor(max_workers=arguments.jobs) as pool:
        paths = dict(
            zip(
                ((event.farm, event.event) for event in every),
                pool.map(laid, [arguments.root] * len(every), every, [arguments.out] * len(every)),
                strict=True,
            )
        )
        for line in held_to_spans(paths, every):
            print(line, flush=True)
        read = chosen(every, arguments.farm, arguments.event)
        commit, dirty = source_state()
        lines = pool.map(
            written,
            [paths[event.farm, event.event] for event in read],
            [
                [paths[other.farm, other.event] for other in others_of(event, every)]
                for event in read
            ],
            [arguments.out] * len(read),
            [arguments.form] * len(read),
            [arguments.seed] * len(read),
            [arguments.answers] * len(read),
            [commit] * len(read),
            [dirty] * len(read),
        )
        for line in lines:
            print(line, flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
