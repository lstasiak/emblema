r"""The farm's boosted trees' answers for the cells of turbines read as new systems.

For each turbine read as new and each of its temperatures, trees are fitted on the farm's other
turbines' hours before the first of January of the start's year, and nothing of the new one, on
the rows the farm's ridges read (``fleet_cold_start_cells.py``):

- ``fleet_trees``: the channel's 47 hours and the window's other channels' latest hour, as the
  farm's window ridge;
- ``fleet_nbm_trees``: the channel's 47 hours, the power's last day and the six signals of the
  forecast hour's operating conditions, as the farm's normal-behaviour ridge;
- ``fleet_nbm_trees_currents``, beside: the same with the pitch motors' currents of the hour.

Trees as the project's classical bar takes them: 300 rounds at a learning rate of 0.1, histogram
splits, seeded. A fit reads at most 100,000 rows, drawn by seed where there are more, so that a
farm's trees cost an hour or so. A cell is answered only where every reading its rows need is
there. The trees run in a process without torch, whose OpenMP runtime clashes with XGBoost's on
macOS:

    uv run scripts/fleet_tree_answers.py --farm kelmarsh --hourly DIR --cells DIR [--seed 1]

Reads ``answers-<farm>-N<days>.csv`` from ``--cells`` and writes ``trees-<farm>-N<days>.csv``
beside them: window, axis, channel and each answer.

The fine-tuned forecaster's pilot reads trees on the same footing as its fits, under answers of
their own names, written as ``<kind>-<farm>-N<days>.csv``:

- ``--fit-until DAY``: every tree fitted on the hours before that day, whatever the start's year
  (``_until<year>``);
- ``--folds K``: the new turbine's whole fold left out with it, as ``fleet_adaptation.folds``
  deals the farm (``_folds``);
- ``--fleet-from DIR``: fitted on the other farm's turbines, every one, instead of the
  farm's own (``other_farm_`` for ``fleet_``);
- ``--farm-from DIR``: fitted on the farm's own turbines as that directory holds them, before
  ``--fit-until``, where ``--hourly`` holds turbines the trees must not read. The one reading
  of the turbines held unread is answered so: its directory holds them in the years held unread
  alone, the farm's read directory the others before those years, and both must be scored by
  the same statistics (``--units ANSWERED READ``). Such a directory is answered by no trees
  fitted on itself, and by the trees of normal behaviour alone.

Each farm is published scored by its own statistics, so the same reading in degrees or kilowatts
is another score on each farm. The other farm's hours, read instead of the farm's or beside them,
are first scored as the farm's own would be: ``--units OWN OTHER...`` names each farm's
statistics, the farm's own first and then the other farms' in the order they are named, each the
publication's manifest or the file of statistics its hourly means were scored by. A farm of
another maker holds other channels: each of the farm's channels is then read from the other
farm's counterpart (``fleet_hours.counterparts``), and one with no counterpart is missing, so
such trees are fitted with ``--gaps`` and only as the normal-behaviour trees, whose rows read no
channel at nought where it is missing.

The trees are handed the tuning the forecaster's recipe is, each setting an answer of its own,
named by ``--variant`` (``_<variant>``): more rounds at a lower rate (``--rounds``,
``--rate``), every row or another most (``--most-rows``, nought for every row), the rows whose
operating conditions are not all read, which the forecaster's fits read too (``--gaps``), and
the other farm's turbines beside the farm's own (``--fleet-beside DIR``). With ``--history``
each tree answer is also written corrected by the new turbine's own hours since its start
(``fleet_history_answers.py``: ``_offset``, ``_ridge``, ``_boosted``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from emblema.catalog.application.assemblers.published_corpus_manifest_assembler import (  # noqa: E402
    PublishedCorpusManifestAssembler,
)
from emblema.catalog.contracts.published_corpus_manifest_json import (  # noqa: E402
    PublishedCorpusManifestJson,
)
from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics  # noqa: E402
from emblema.catalog.domain.channels.normalisation import Normalisation  # noqa: E402
from scripts.chronos2_ladder import read_cells, write  # noqa: E402
from scripts.cold_start_cells import ROWS_PER_FEATURE  # noqa: E402
from scripts.fleet_adaptation import folds  # noqa: E402
from scripts.fleet_cold_start_cells import (  # noqa: E402
    FLEET,
    FLEET_NBM,
    FLEET_NBM_CURRENTS,
    FLEET_ROWS,
    Rows,
    latest,
    rows_of_farm,
    scorable,
)
from scripts.fleet_held_out import opening_of  # noqa: E402
from scripts.fleet_history_answers import SUFFIXES, corrected, history_of  # noqa: E402
from scripts.fleet_history_answers import Fit as Fit  # noqa: E402
from scripts.fleet_hours import (  # noqa: E402
    READ_UNTIL,
    SENVION,
    Layout,
    Turbine,
    another_farm,
    counterparts,
    farm_layout,
    hour_of,
    loaded_farm,
    parsed_axis,
)
from scripts.hill_of_towie_hours import statistics_in  # noqa: E402

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]
Mask = NDArray[np.bool_]
Key = tuple[int, str, int]
# Each tree answer and the farm's ridge whose rows it reads.
TREES = {
    "fleet_trees": FLEET[1],
    "fleet_nbm_trees": FLEET_NBM,
    "fleet_nbm_trees_currents": FLEET_NBM_CURRENTS,
}
ROWS: Mapping[str, Rows] = {
    tree: next(r for r in FLEET_ROWS if r.name == ridge) for tree, ridge in TREES.items()
}


def rows_of_tree(tree: str, layout: Layout) -> Rows:
    """The rows a tree answer reads, by the layout of the turbines it is fitted on.

    Raises:
        ValueError: If the layout has no rows for the tree, as one without a pitch motor's
            current has none for the trees that read the currents.
    """
    kinds = {kind.name: kind for kind in rows_of_farm(layout)}
    if TREES[tree] not in kinds:
        raise ValueError(f"{layout.maker}'s layout holds no rows for {tree}")
    return kinds[TREES[tree]]


MOST_ROWS = 100_000


def year_start(day: date) -> int:
    return hour_of(date(day.year, 1, 1))


def fleet_rows(
    turbines: Sequence[Turbine],
    read: Mapping[str, tuple[Mask, Floats]],
    kind: Rows,
    channel: int,
    until: int,
    *,
    gaps: bool = False,
) -> dict[str, tuple[Floats, Floats]]:
    """Per turbine, its rows of the channel before ``until`` and their targets.

    An hour is kept where the channel is scored and every reading the rows need is there;
    with ``gaps``, wherever the channel is scored, a reading the rows lack left missing.
    ``read`` holds each turbine's ``scorable`` and ``latest``, which read no hour after their
    own, so one pass serves every year.
    """
    out = {}
    for turbine in turbines:
        scored, recent = read[turbine.name]
        hours = np.flatnonzero(scored[:until, channel])
        rows = kind.of(turbine.values, recent, hours, channel)
        kept = np.ones(len(rows), dtype=np.bool_) if gaps else np.isfinite(rows).all(axis=1)
        out[turbine.name] = (rows[kept], turbine.values[hours[kept], channel])
    return out


def fitted_without(
    rows_of: Mapping[str, tuple[Floats, Floats]],
    unread: Collection[str],
    fit: Fit,
    *,
    seed: int,
    channel: int,
    most: int = MOST_ROWS,
) -> Callable[[Floats], Floats] | None:
    """The channel's trees fitted on every turbine's rows but those ``unread``, if enough.

    ``rows_of`` is ``fleet_rows``'s, its turbines in the order they are read; the rows kept are
    drawn by ``seed`` and the channel, and the fit is seeded by ``seed``.
    """
    others = [v for t, v in rows_of.items() if t not in unread]
    if not others:
        return None
    rows = np.concatenate([r for r, _ in others])
    if len(rows) < ROWS_PER_FEATURE * rows.shape[1]:
        return None
    targets = np.concatenate([y for _, y in others])
    return fit(*drawn(rows, targets, seed + channel, most), seed)


def drawn(rows: Floats, targets: Floats, seed: int, most: int = MOST_ROWS) -> tuple[Floats, Floats]:
    """At most ``most`` of the rows, drawn by ``seed``, in their order; every row at nought."""
    if not most or len(rows) <= most:
        return rows, targets
    keep = np.sort(np.random.default_rng(seed).choice(len(rows), most, replace=False))
    return rows[keep], targets[keep]


def answered(
    turbines: Sequence[Turbine],
    cells: Sequence[Key],
    fit: Fit,
    *,
    seed: int,
    cut: date | None = None,
    fleet: Sequence[Turbine] | None = None,
    left_out: Mapping[str, Sequence[str]] | None = None,
    trees: Sequence[str] = tuple(TREES),
    beside: Sequence[Turbine] = (),
    most: int = MOST_ROWS,
    gaps: bool = False,
    small: Fit | None = None,
    say: Callable[[str], None] = lambda _: None,
) -> dict[str, dict[Key, float]]:
    """Every tree answer for every cell it can answer.

    The trees read the farm's other turbines before the start's year; before ``cut`` instead,
    when given; ``fleet``'s turbines instead of the farm's, when given, and ``beside``'s with
    them; and none that ``left_out`` names beside the new turbine. A fit reads at most ``most``
    rows, and with ``gaps`` those too whose conditions are not all read. With ``small``, the
    fit of the small trees, each answer is also given corrected by the new turbine's own hours,
    under ``<tree><suffix>`` for each of ``fleet_history_answers.SUFFIXES``.

    Raises:
        ValueError: If a cell names a turbine not loaded, or starts before the cut, or two
            turbines the trees read share a name, or the turbines answered and read are of
            several layouts.
    """
    by_name = {t.name: t for t in turbines}
    groups: dict[tuple[str, int], list[Key]] = {}
    for key in cells:
        name, day = parsed_axis(key[1])
        if name not in by_name:
            raise ValueError(f"{key[1]} names a turbine not loaded")
        if cut is not None and day < cut:
            raise ValueError(f"{key[1]} starts before the trees' cut {cut}")
        groups.setdefault((name, hour_of(cut) if cut else year_start(day)), []).append(key)
    source = [*(turbines if fleet is None else fleet), *beside]
    if len({t.name for t in source}) != len(source):
        raise ValueError("two turbines the trees read share a name")
    layout = farm_layout([*turbines, *source])
    # Every tree's rows before the first fit, so a tree the layout cannot feed costs none.
    kinds = {tree: rows_of_tree(tree, layout) for tree in trees}
    suffixes = ("", *SUFFIXES) if small else ("",)
    out: dict[str, dict[Key, float]] = {tree + s: {} for tree in trees for s in suffixes}
    read = {t.name: (scorable(t.values), latest(t.values)) for t in source}
    started = time.monotonic()
    for until in sorted({u for _, u in groups}):
        for tree in trees:
            kind = kinds[tree]
            for channel in range(len(layout.targets)):
                rows_of = fleet_rows(source, read, kind, channel, until, gaps=gaps)
                # The trees depend on the turbines left unread among those read: where another
                # farm is read, none of them, so one fit serves every turbine answered.
                fits: dict[frozenset[str], Callable[[Floats], Floats] | None] = {}
                for (name, year), keys in groups.items():
                    if year != until:
                        continue
                    wanted = [k for k in keys if k[2] == channel]
                    if not wanted:
                        continue
                    unread = {name, *(left_out or {}).get(name, ())}
                    among = frozenset(unread & rows_of.keys())
                    if among not in fits:
                        fits[among] = fitted_without(
                            rows_of, unread, fit, seed=seed, channel=channel, most=most
                        )
                    model = fits[among]
                    if model is None:
                        continue
                    into = {s: out[tree + s] for s in suffixes}
                    answer_cells(
                        into,
                        by_name[name],
                        kind,
                        channel,
                        wanted,
                        model,
                        small=small,
                        seed=seed,
                    )
            say(
                f"{tree} before {until}: {len(out[tree])} cells, {time.monotonic() - started:.0f} s"
            )
    return out


def answer_cells(
    out: Mapping[str, dict[Key, float]],
    turbine: Turbine,
    kind: Rows,
    channel: int,
    keys: Sequence[Key],
    model: Callable[[Floats], Floats],
    *,
    small: Fit | None = None,
    seed: int = 0,
) -> None:
    """The model's answer for each of the new turbine's cells whose rows are whole.

    ``out`` holds the answers by suffix: the model's own under the empty one and, with
    ``small``, each correction by the turbine's own hours before the cell.
    """
    for axis in sorted({k[1] for k in keys}):
        start = hour_of(parsed_axis(axis)[1])
        new = turbine.before(start)
        mine = [k for k in keys if k[1] == axis]
        hours = np.asarray([k[0] for k in mine], dtype=np.int64)
        recent = latest(new.values)
        rows = kind.of(new.values, recent, hours, channel)
        kept = np.isfinite(rows).all(axis=1)
        if not kept.any():
            continue
        hours, rows = hours[kept], rows[kept]
        given = {"": model(rows)}
        if small:
            end = int(hours.max())
            own = history_of(new.values, recent, kind, channel, start, end, model)
            conditions = new.values[hours][:, list(kind.conditions)]
            given |= corrected(
                own, hours, rows, given[""], conditions, start=start, small=small, seed=seed
            )
        answered_keys = [k for k, w in zip(mine, kept, strict=True) if w]
        for suffix, values in given.items():
            for key, value in zip(answered_keys, values, strict=True):
                out[suffix][key] = float(value)


def named_as(
    tree: str, *, cut: date | None, folds: bool, other: bool, variant: str = "", suffix: str = ""
) -> str:
    """A tree answer's name when its trees read otherwise than the farm's before the year."""
    name = tree.replace("fleet_", "other_farm_", 1) if other else tree
    name += ("_folds" if folds else "") + (f"_until{cut.year}" if cut else "")
    return name + (f"_{variant}" if variant else "") + suffix


def publication_scores(
    manifest: Path, hourly: Path, layout: Layout = SENVION
) -> dict[str, ChannelStatistics]:
    """Each channel read's statistics in the publication a farm's hourly means were read from.

    Raises:
        ValueError: If the hourly means name another manifest, or the manifest scores no channel
            read of their corpus.
    """
    data = manifest.read_bytes()
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    stated = [json.loads(p.read_text()) for p in sorted(hourly.glob("hourly-*.json"))]
    named = {s["manifest"][1] for s in stated}
    if named != {digest}:
        raise ValueError(f"{hourly} was read from {sorted(named)}, not {manifest} ({digest})")
    (corpus,) = {s["corpus"] for s in stated}
    published = PublishedCorpusManifestJson().decode(data)
    scheme = PublishedCorpusManifestAssembler().restore_scheme(published.channels)
    scores = {
        c.channel: scheme.statistics_of(c.channel_id)
        for c in published.channels
        if c.corpus == corpus and c.channel in layout.channels and c.statistics is not None
    }
    missing = [c for c in layout.channels if c not in scores]
    if missing:
        raise ValueError(f"{manifest} scores no {missing} of {corpus}")
    return scores


def stated_scores(statistics: Path, hourly: Path, layout: Layout) -> dict[str, ChannelStatistics]:
    """Each channel read's statistics in the file a farm's hourly means were scored by.

    The form a farm read straight from its files keeps them in, where no publication holds them.

    Raises:
        ValueError: If the hourly means name another file of statistics, or it scores no
            channel read.
    """
    data = statistics.read_bytes()
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    named = {
        json.loads(p.read_text())["statistics"][1] for p in sorted(hourly.glob("hourly-*.json"))
    }
    if named != {digest}:
        raise ValueError(f"{hourly} was scored by {sorted(named)}, not {statistics} ({digest})")
    stated = json.loads(data)
    missing = [c for c in layout.channels if c not in stated["channels"]]
    if missing:
        raise ValueError(f"{statistics} scores no {missing}")
    return {
        channel: statistics
        for channel, statistics in statistics_in(stated).items()
        if channel in layout.channels
    }


def scores_of(units: Path, hourly: Path, layout: Layout) -> dict[str, ChannelStatistics]:
    """A farm's statistics, from a publication's manifest or from a file of statistics.

    The hourly means say which: each turbine's file beside them names the one it was read from.

    Raises:
        ValueError: If the hourly means name neither, or the two readers' refusals.
    """
    kinds = {
        key
        for p in hourly.glob("hourly-*.json")
        for key in ("manifest", "statistics")
        if key in json.loads(p.read_text())
    }
    if kinds == {"manifest"}:
        return publication_scores(units, hourly, layout)
    if kinds == {"statistics"}:
        return stated_scores(units, hourly, layout)
    raise ValueError(f"{hourly} names {sorted(kinds) or 'nothing'} its hourly means were scored by")


def rescored(
    turbines: Sequence[Turbine],
    source: Mapping[str, ChannelStatistics],
    target: Mapping[str, ChannelStatistics],
    onto: Layout | None = None,
) -> list[Turbine]:
    """The turbines' hours, scored by ``source``'s statistics, in the scores of ``target``'s.

    Both scores are affine in the raw value within their bounds, so each channel maps by one
    line; a value held at the source's bound comes back as the raw value at that bound, and every
    value is held to the target's bound, as the target's own hours are. With ``onto``, the
    layout of the farm whose scores ``target`` holds, each of its channels is read from the
    turbines' counterpart of it, and one without a counterpart is missing.

    Raises:
        ValueError: If a channel's score is not affine in the raw value, as a quantile score is,
            or the turbines' layout has no table of counterparts with ``onto``.
    """
    held = farm_layout(turbines) if turbines else (onto or SENVION)
    onto = onto or held
    pairs = counterparts(onto, held)
    affine = (Normalisation.STANDARD, Normalisation.ROBUST)
    bent = [
        channel
        for channel, pair in pairs.items()
        if {source[pair].normalisation, target[channel].normalisation} - set(affine)
    ]
    if bent:
        raise ValueError(f"{bent} are not scored affinely: no line maps one score to the other")
    mapped = [i for i, channel in enumerate(onto.channels) if channel in pairs]
    taken = [held.channels.index(pairs[onto.channels[i]]) for i in mapped]
    slopes, shifts, lows, highs = (np.empty(len(mapped)) for _ in range(4))
    for place, i in enumerate(mapped):
        a, b = source[pairs[onto.channels[i]]], target[onto.channels[i]]
        raw_zero, raw_one = a.denormalise(0.0), a.denormalise(1.0)
        own_zero, own_one = b.denormalise(0.0), b.denormalise(1.0)
        slopes[place] = (raw_one - raw_zero) / (own_one - own_zero)
        shifts[place] = (raw_zero - own_zero) / (own_one - own_zero)
        lows[place] = b.normalise(-float("inf"))
        highs[place] = b.normalise(float("inf"))
    out = []
    for turbine in turbines:
        values = np.full((len(turbine.values), len(onto.channels)), np.nan)
        values[:, mapped] = np.clip(turbine.values[:, taken] * slopes + shifts, lows, highs)
        out.append(Turbine(turbine.name, values, onto))
    return out


def unfit_for(own: Layout, other: Layout, trees: Sequence[str], gaps: bool) -> str | None:
    """Why trees of the farm's layout cannot be fitted on a farm of another, or None.

    Raises:
        ValueError: If no table of counterparts pairs the two layouts.
    """
    if own == other:
        return None
    pairs = counterparts(own, other)
    if tuple(trees) != ("fleet_nbm_trees",):
        return (
            f"a farm of {other.maker}'s layout is read through counterparts by the "
            "normal-behaviour trees alone: the others read a channel at nought where it is missing"
        )
    lacking = [channel for channel in own.known if channel not in pairs]
    if lacking and not gaps:
        return (
            f"{other.maker}'s layout holds no counterpart of {lacking}, so no row of it is "
            "whole: fit with --gaps"
        )
    return None


def misread(
    *,
    opened: bool,
    farm_from: bool,
    fleet_from: bool,
    folds: bool,
    fit_until: date | None,
    trees: Sequence[str],
) -> str | None:
    """Why the trees may not be fitted as asked, or None.

    The farm's turbines may be read from a directory of their own, in place of the one
    answered: before a cut, with no fold and no other farm instead. A directory opened for the
    one reading of the turbines held unread is answered no other way than by trees of normal
    behaviour fitted elsewhere, before the years held unread: fitted on the directory itself
    they would read its other turbines, and by a start's year those turbines' first year.
    """
    if farm_from and (fleet_from or folds):
        return "the farm's own turbines are read from a directory with no fold and no farm instead"
    if farm_from and fit_until is None:
        return "the farm's own turbines are read from a directory before a cut: --fit-until"
    if not opened:
        return None
    if not (farm_from or fleet_from):
        return "opened turbines are answered by trees fitted elsewhere: --farm-from or --fleet-from"
    if fit_until is None or fit_until > READ_UNTIL:
        return f"opened turbines are answered by trees fitted before {READ_UNTIL}: --fit-until"
    if tuple(trees) != ("fleet_nbm_trees",):
        return "opened turbines are answered by the trees of normal behaviour alone: --trees"
    return None


def scored_apart(
    own: Mapping[str, ChannelStatistics], other: Mapping[str, ChannelStatistics]
) -> list[str]:
    """The channels two directories of one farm score otherwise, or hold apart."""
    return sorted(c for c in set(own) | set(other) if own.get(c) != other.get(c))


def other_farm(
    directory: Path, own: Path, own_units: Path, other_units: Path
) -> list[Turbine]:  # pragma: no cover - reads the data
    """Another farm's turbines in the farm's channels and scores, named under their directory."""
    layout = farm_layout(loaded_farm(own))
    others = another_farm(directory, own)
    turbines = rescored(
        others,
        scores_of(other_units, directory, farm_layout(others)),
        scores_of(own_units, own, layout),
        layout,
    )
    return [Turbine(f"{directory.name}/{t.name}", t.values, layout) for t in turbines]


def small_fit() -> Fit:  # pragma: no cover - needs XGBoost
    """The small trees fitted to a new turbine's own residuals.

    They read several hundred rows of a first month, so they are shallow and slow, each round
    reads a share of the rows, and 32 bins hold a feature; one thread, as a fit takes
    milliseconds.
    """
    return xgboost_fit(1, rounds=100, rate=0.05, max_depth=3, subsample=0.8, max_bin=32)


def xgboost_fit(
    jobs: int, *, rounds: int = 300, rate: float = 0.1, **settings: float
) -> Fit:  # pragma: no cover - needs XGBoost
    import xgboost as xgb

    def fit(rows: Floats, targets: Floats, seed: int) -> Callable[[Floats], Floats]:
        model = xgb.XGBRegressor(
            n_estimators=rounds,
            learning_rate=rate,
            tree_method="hist",
            n_jobs=jobs,
            random_state=seed,
            **settings,
        )
        model.fit(rows, targets)

        def answer(new: Floats) -> Floats:
            out: Floats = model.predict(new).astype(np.float64)
            return out

        return answer

    return fit


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - reads the data
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--farm", required=True)
    parser.add_argument("--hourly", type=Path, required=True, help="telemetry_hourly_means's")
    parser.add_argument("--cells", type=Path, required=True, help="fleet_cold_start_cells's")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--fit-until", type=date.fromisoformat, help="the first day not read")
    parser.add_argument("--folds", type=int, help="leave the new turbine's fold out")
    parser.add_argument(
        "--fleet-from", type=Path, metavar="DIR", help="the other farm's hourly means"
    )
    parser.add_argument(
        "--farm-from", type=Path, metavar="DIR", help="the farm's own turbines the trees read"
    )
    parser.add_argument("--fleet-beside", type=Path, metavar="DIR", help="read it as well")
    parser.add_argument(
        "--units",
        nargs="+",
        type=Path,
        metavar="STATISTICS",
        help="the answered directory's, then --farm-from's, --fleet-from's and --fleet-beside's",
    )
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--rate", type=float, default=0.1)
    parser.add_argument("--most-rows", type=int, default=MOST_ROWS, help="0: every row")
    parser.add_argument("--gaps", action="store_true", help="fit rows lacking a condition too")
    parser.add_argument("--variant", default="", help="names the answers of trees tuned otherwise")
    parser.add_argument("--history", action="store_true", help="corrected by own hours too")
    parser.add_argument("--trees", nargs="+", choices=tuple(TREES), default=tuple(TREES))
    parser.add_argument("--kind", default="trees", help="the written files' prefix")
    arguments = parser.parse_args(argv)
    if "torch" in sys.modules:
        raise SystemExit("torch is loaded: XGBoost's OpenMP must not share its process")
    tuned = (
        arguments.rounds,
        arguments.rate,
        arguments.most_rows,
        arguments.gaps,
        arguments.fleet_beside,
    ) != (300, 0.1, MOST_ROWS, False, None)
    # A farm read instead may bear a name too, since a farm may be read from several others.
    named = tuned or (bool(arguments.variant) and bool(arguments.fleet_from))
    if named != bool(arguments.variant):
        raise SystemExit("trees tuned or answering otherwise are named by --variant, and no others")
    varied = (arguments.fit_until, arguments.folds, arguments.fleet_from, arguments.farm_from) != (
        None,
        None,
        None,
        None,
    )
    if (varied or tuned or arguments.history) and arguments.kind == "trees":
        raise SystemExit("trees read otherwise are written under a --kind of their own")
    why = misread(
        opened=opening_of(arguments.hourly) is not None,
        farm_from=bool(arguments.farm_from),
        fleet_from=bool(arguments.fleet_from),
        folds=arguments.folds is not None,
        fit_until=arguments.fit_until,
        trees=arguments.trees,
    )
    if why:
        raise SystemExit(why)

    apart = [d for d in (arguments.farm_from, arguments.fleet_from, arguments.fleet_beside) if d]
    others = apart[1:] if arguments.farm_from else apart
    units = arguments.units or []
    if len(units) != (len(apart) + 1 if apart else 0):
        raise SystemExit("hours of other directories are read in the farm's scores, by --units")
    turbines = loaded_farm(arguments.hourly)
    own = None
    if arguments.farm_from:
        try:
            own = another_farm(arguments.farm_from, arguments.hourly)
            layout = farm_layout([*turbines, *own])
            differing = scored_apart(
                scores_of(units[0], arguments.hourly, layout),
                scores_of(units[1], arguments.farm_from, layout),
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if differing:
            raise SystemExit(f"the farm's two directories score {differing[:3]} otherwise")
    read = {}
    for directory, other_units in zip(others, units[len(units) - len(others) :], strict=True):
        try:
            unfit = unfit_for(
                farm_layout(turbines),
                farm_layout(another_farm(directory, arguments.hourly)),
                arguments.trees,
                arguments.gaps,
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if unfit:
            raise SystemExit(unfit)
        read[directory] = other_farm(directory, arguments.hourly, units[0], other_units)
    fleet = read[arguments.fleet_from] if arguments.fleet_from else own
    left_out = None
    if arguments.folds is not None:
        dealt = folds([t.name for t in turbines], arguments.folds)
        left_out = {name: fold for fold in dealt for name in fold}
    files = sorted(arguments.cells.glob(f"answers-{arguments.farm}-N*.csv"))
    by_file = {path: read_cells(path) for path in files}
    every = [k for keys in by_file.values() for k in keys]
    out = answered(
        turbines,
        every,
        xgboost_fit(arguments.jobs, rounds=arguments.rounds, rate=arguments.rate),
        seed=arguments.seed,
        cut=arguments.fit_until,
        fleet=fleet,
        left_out=left_out,
        trees=arguments.trees,
        beside=read[arguments.fleet_beside] if arguments.fleet_beside else (),
        most=arguments.most_rows,
        gaps=arguments.gaps,
        small=small_fit() if arguments.history else None,
        say=lambda text: print(text, file=sys.stderr, flush=True),
    )
    renamed = {
        named_as(
            tree,
            cut=arguments.fit_until,
            folds=arguments.folds is not None,
            other=bool(arguments.fleet_from),
            variant=arguments.variant,
            suffix=suffix,
        ): out[tree + suffix]
        for tree in arguments.trees
        for suffix in (("", *SUFFIXES) if arguments.history else ("",))
    }
    for path, keys in by_file.items():
        label = path.stem.removeprefix("answers-")
        write(arguments.cells / f"{arguments.kind}-{label}.csv", keys, renamed, tuple(renamed))
        print(f"{label}: {len(keys)} cells")


if __name__ == "__main__":  # pragma: no cover
    main()
