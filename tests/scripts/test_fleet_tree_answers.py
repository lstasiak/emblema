"""The farm's trees for a new turbine: fitted on the others before the start's year."""

import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from emblema.catalog.contracts.published_channel import PublishedChannel
from emblema.catalog.contracts.published_channel_statistics import PublishedChannelStatistics
from emblema.catalog.contracts.published_corpus_manifest_json import PublishedCorpusManifestJson
from emblema.catalog.domain.channels.channel_statistics import ChannelStatistics
from emblema.catalog.domain.channels.normalisation import Normalisation
from scripts.cold_start_cells import CONTEXT
from scripts.fleet_cold_start_cells import FLEET_NBM, FLEET_ROWS, latest, scorable
from scripts.fleet_history_answers import SUFFIXES
from scripts.fleet_hours import (
    CHANNELS,
    CONDITIONS,
    HELD_UNTIL,
    READ_UNTIL,
    SENVION,
    SIEMENS,
    Turbine,
    axis_of,
    hour_of,
)
from scripts.fleet_tree_answers import (
    MOST_ROWS,
    ROWS,
    TREES,
    answered,
    drawn,
    fleet_rows,
    misread,
    named_as,
    publication_scores,
    rescored,
    rows_of_tree,
    scored_apart,
    scores_of,
    stated_scores,
    unfit_for,
)
from tests.catalog.contracts.support import manifest
from tests.support.layouts import ANOTHER
from tests.support.pinned import digest_of, patterned

START = date(2021, 3, 1)
YEAR = hour_of(date(2021, 1, 1))


def farm(seed: int = 5) -> list[Turbine]:
    """Three turbines read from 100 days before the start's year to 60 days after the start."""
    rng = np.random.default_rng(seed)
    begin, end = YEAR - 100 * 24, hour_of(START) + 60 * 24
    turbines = []
    for name in ("1", "2", "3"):
        values = np.full((hour_of(READ_UNTIL), len(CHANNELS)), np.nan)
        values[begin:end] = np.cumsum(rng.normal(size=(end - begin, len(CHANNELS))), axis=0) * 0.1
        turbines.append(Turbine(name, values))
    return turbines


def mean_of_targets(
    rows: np.ndarray, targets: np.ndarray, seed: int
) -> Callable[[np.ndarray], np.ndarray]:
    """A model standing in: answers the fitted targets' mean plus each row's last feature."""
    level = float(targets.mean()) + 1e-3 * float(rows.sum())

    def answer(new: np.ndarray) -> np.ndarray:
        return level + new[:, -1]

    return answer


def counting(fits: list[int]) -> Callable[..., Callable[[np.ndarray], np.ndarray]]:
    """The stand-in model, noting each fit's rows in ``fits``."""

    def counted(
        rows: np.ndarray, targets: np.ndarray, seed: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        fits.append(len(rows))
        return mean_of_targets(rows, targets, seed)

    return counted


def cells(hours: range) -> list[tuple[int, str, int]]:
    return [(h, axis_of("1", START), c) for h in hours for c in (0, 10)]


def test_the_trees_read_nothing_of_the_new_turbine_nor_of_the_start_year() -> None:
    turbines = farm()
    keys = cells(range(hour_of(START) + 200, hour_of(START) + 260, 7))
    first = answered(turbines, keys, mean_of_targets, seed=1)

    changed = [Turbine(t.name, t.values.copy()) for t in turbines]
    changed[0].values[: hour_of(START)] += 50.0
    for other in changed[1:]:
        other.values[YEAR:] -= 9.0
    again = answered(changed, keys, mean_of_targets, seed=1)

    for tree in TREES:
        assert first[tree]
        assert again[tree] == pytest.approx(first[tree])


def test_the_normal_behaviour_trees_answer_only_where_the_hours_conditions_read() -> None:
    turbines = farm()
    keys = cells(range(hour_of(START) + 200, hour_of(START) + 230))
    gap = keys[4][0]
    turbines[0].values[gap, CONDITIONS[3]] = np.nan

    out = answered(turbines, keys, mean_of_targets, seed=1)

    assert {k[0] for k in out["fleet_nbm_trees"]} == {k[0] for k in keys} - {gap}
    assert {k[0] for k in out["fleet_trees"]} == {k[0] for k in keys}


def test_a_fit_reads_at_most_its_rows_drawn_by_seed_in_their_order() -> None:
    rows = np.arange(MOST_ROWS + 50, dtype=np.float64)[:, None]
    targets = rows[:, 0] * 2

    kept, aims = drawn(rows, targets, seed=3)

    assert len(kept) == MOST_ROWS
    assert (np.diff(kept[:, 0]) > 0).all()
    assert (aims == kept[:, 0] * 2).all()
    assert (drawn(rows, targets, seed=3)[0] == kept).all()
    assert len(drawn(rows[:10], targets[:10], seed=3)[0]) == 10
    assert len(drawn(rows, targets, seed=3, most=0)[0]) == MOST_ROWS + 50


def test_a_cell_of_a_turbine_not_loaded_is_refused() -> None:
    with pytest.raises(ValueError, match="not loaded"):
        answered(farm(), [(hour_of(START) + 200, axis_of("9", START), 0)], mean_of_targets, seed=1)


def test_under_a_cut_the_trees_read_nothing_from_it_nor_of_the_fold() -> None:
    turbines = farm()
    cut = date(2020, 12, 1)
    keys = cells(range(hour_of(START) + 200, hour_of(START) + 260, 7))
    first = answered(turbines, keys, mean_of_targets, seed=1, cut=cut, left_out={"1": ("2",)})

    changed = [Turbine(t.name, t.values.copy()) for t in turbines]
    changed[1].values[:] += 40.0
    # Between the cut and the start's year: read by the trees of that year, not under the cut.
    changed[2].values[hour_of(cut) : YEAR] -= 9.0
    again = answered(changed, keys, mean_of_targets, seed=1, cut=cut, left_out={"1": ("2",)})
    moved = answered(changed, keys, mean_of_targets, seed=1, left_out={"1": ("2",)})

    assert first["fleet_nbm_trees"]
    assert again["fleet_nbm_trees"] == pytest.approx(first["fleet_nbm_trees"])
    assert moved["fleet_nbm_trees"] != pytest.approx(first["fleet_nbm_trees"])
    with pytest.raises(ValueError, match="before the trees' cut"):
        answered(turbines, keys, mean_of_targets, seed=1, cut=date(2021, 6, 1))


def test_trees_from_another_farm_read_none_of_the_new_turbines_farm() -> None:
    turbines, other = farm(), farm(seed=9)
    renamed = [Turbine(f"0{t.name}", t.values) for t in other]
    keys = cells(range(hour_of(START) + 200, hour_of(START) + 230))

    first = answered(
        turbines, keys, mean_of_targets, seed=1, fleet=renamed, trees=["fleet_nbm_trees"]
    )
    turbines[1].values[:] += 40.0
    again = answered(
        turbines, keys, mean_of_targets, seed=1, fleet=renamed, trees=["fleet_nbm_trees"]
    )

    assert set(first) == {"fleet_nbm_trees"}
    assert first["fleet_nbm_trees"]
    assert again["fleet_nbm_trees"] == pytest.approx(first["fleet_nbm_trees"])


def test_trees_fitted_on_the_farms_read_directory_read_nothing_of_the_opened_turbines() -> None:
    # The read directory: three turbines before the years held unread. The opened one: two
    # turbines held unread, in those years alone, on the longer axis.
    read = farm()
    cut, start = READ_UNTIL, date(2023, 3, 1)
    rng = np.random.default_rng(3)
    opened = []
    for name in ("2", "6"):
        values = np.full((hour_of(HELD_UNTIL), len(CHANNELS)), np.nan)
        span = slice(hour_of(cut), hour_of(start) + 60 * 24)
        values[span] = rng.normal(size=(span.stop - span.start, len(CHANNELS)))
        opened.append(Turbine(name, values))
    read = [Turbine(f"r{t.name}", t.values) for t in read]
    keys = [
        (h, axis_of("2", start), c)
        for h in range(hour_of(start) + 200, hour_of(start) + 230)
        for c in (0, 10)
    ]
    only = ["fleet_nbm_trees"]

    first = answered(opened, keys, mean_of_targets, seed=1, cut=cut, fleet=read, trees=only)
    moved = [Turbine(t.name, t.values.copy()) for t in opened]
    moved[1].values[:] += 40.0
    again = answered(moved, keys, mean_of_targets, seed=1, cut=cut, fleet=read, trees=only)
    fitted_on_itself = answered(opened, keys, mean_of_targets, seed=1, trees=only)

    # The other opened turbine moves no answer; trees fitted on the opened directory would
    # read its first year.
    assert first["fleet_nbm_trees"]
    assert again["fleet_nbm_trees"] == first["fleet_nbm_trees"]
    assert fitted_on_itself["fleet_nbm_trees"] != first["fleet_nbm_trees"]
    assert named_as("fleet_nbm_trees", cut=cut, folds=False, other=False, variant="slow") == (
        "fleet_nbm_trees_until2023_slow"
    )


def test_opened_turbines_are_answered_only_by_trees_fitted_elsewhere_before_the_years_held() -> (
    None
):
    only = ("fleet_nbm_trees",)

    def asked(
        *,
        opened: bool = True,
        farm_from: bool = True,
        fleet_from: bool = False,
        folds: bool = False,
        fit_until: date | None = READ_UNTIL,
        trees: Sequence[str] = only,
    ) -> str | None:
        return misread(
            opened=opened,
            farm_from=farm_from,
            fleet_from=fleet_from,
            folds=folds,
            fit_until=fit_until,
            trees=trees,
        )

    assert asked() is None
    assert asked(farm_from=False, fleet_from=True) is None
    assert "fitted elsewhere" in str(asked(farm_from=False))
    assert "before 2023-01-01" in str(asked(fit_until=date(2023, 1, 2)))
    assert "before 2023-01-01" in str(asked(farm_from=False, fleet_from=True, fit_until=None))
    assert "normal behaviour alone" in str(asked(trees=tuple(TREES)))
    assert "no fold and no farm instead" in str(asked(fleet_from=True))
    assert "no fold and no farm instead" in str(asked(opened=False, folds=True))
    assert "before a cut" in str(asked(opened=False, fit_until=None))
    # A directory no door wrote is read as ever.
    assert asked(opened=False, farm_from=False, fit_until=None, trees=tuple(TREES)) is None


def test_two_directories_of_a_farm_are_told_apart_by_their_scores() -> None:
    wind, power = robust(8.0, 2.0), robust(900.0, 300.0)

    assert scored_apart({"wind": wind, "power": power}, {"power": power, "wind": wind}) == []
    assert scored_apart({"wind": wind, "power": power}, {"wind": robust(8.0, 2.5)}) == [
        "power",
        "wind",
    ]


def test_trees_read_otherwise_answer_under_names_of_their_own() -> None:
    cut = date(2020, 1, 1)

    assert named_as("fleet_nbm_trees", cut=None, folds=False, other=False) == "fleet_nbm_trees"
    assert (
        named_as("fleet_nbm_trees", cut=cut, folds=True, other=False)
        == "fleet_nbm_trees_folds_until2020"
    )
    assert (
        named_as("fleet_nbm_trees", cut=cut, folds=False, other=True)
        == "other_farm_nbm_trees_until2020"
    )
    assert (
        named_as(
            "fleet_nbm_trees", cut=cut, folds=True, other=False, variant="both", suffix="_ridge"
        )
        == "fleet_nbm_trees_folds_until2020_both_ridge"
    )


def test_trees_read_the_other_farms_turbines_beside_the_farms_own() -> None:
    turbines, other = farm(), farm(seed=9)
    beside = [Turbine(f"other/{t.name}", t.values) for t in other]
    keys = cells(range(hour_of(START) + 200, hour_of(START) + 230))
    only = ["fleet_nbm_trees"]

    alone = answered(turbines, keys, mean_of_targets, seed=1, trees=only)
    first = answered(turbines, keys, mean_of_targets, seed=1, trees=only, beside=beside)
    turbines[1].values[:YEAR] += 3.0
    again = answered(turbines, keys, mean_of_targets, seed=1, trees=only, beside=beside)

    assert first["fleet_nbm_trees"] != pytest.approx(alone["fleet_nbm_trees"])
    assert again["fleet_nbm_trees"] != pytest.approx(first["fleet_nbm_trees"])
    with pytest.raises(ValueError, match="share a name"):
        answered(turbines, keys, mean_of_targets, seed=1, trees=only, beside=other)


def test_with_gaps_a_fit_reads_the_rows_whose_conditions_are_not_all_read() -> None:
    turbines = farm()
    turbines[1].values[: YEAR - 50 * 24, CONDITIONS[1]] = np.nan
    kind = next(r for r in FLEET_ROWS if r.name == FLEET_NBM)
    read = {t.name: (scorable(t.values), latest(t.values)) for t in turbines}

    whole = fleet_rows(turbines, read, kind, 0, YEAR)
    every = fleet_rows(turbines, read, kind, 0, YEAR, gaps=True)

    assert len(every["2"][0]) - len(whole["2"][0]) == pytest.approx(50 * 24, abs=CONTEXT)
    assert np.isfinite(whole["2"][0]).all()
    assert not np.isfinite(every["2"][0]).all()
    assert len(every["3"][0]) == len(whole["3"][0])


def test_the_corrected_answers_read_the_new_turbines_hours_before_each_cell_alone() -> None:
    turbines = farm()
    early, late = hour_of(START) + 200, hour_of(START) + 400
    first_cell, last_cell = (early, axis_of("1", START), 0), (late, axis_of("1", START), 0)
    only = ["fleet_nbm_trees"]
    names = [f"fleet_nbm_trees{suffix}" for suffix in SUFFIXES]
    seeds: list[int] = []

    def small(
        rows: np.ndarray, targets: np.ndarray, seed: int
    ) -> Callable[[np.ndarray], np.ndarray]:
        seeds.append(seed)
        return mean_of_targets(rows, targets, seed)

    def read(given: list[Turbine]) -> dict[str, dict[tuple[int, str, int], float]]:
        return answered(
            given, [first_cell, last_cell], mean_of_targets, seed=7, trees=only, small=small
        )

    first = read(turbines)
    after = [Turbine(t.name, t.values.copy()) for t in turbines]
    after[0].values[late + 1 :] += 50.0
    after[0].values[: hour_of(START)] -= 50.0
    after[0].values[late, 0] += 50.0
    unread = read(after)
    between = [Turbine(t.name, t.values.copy()) for t in turbines]
    # Own hours after the first cell that the last cell's 47 do not reach: only the last cell's
    # corrections read them.
    between[0].values[early + 20 : late - 100, 0] += 0.5
    moved = read(between)

    assert set(first) == {"fleet_nbm_trees", *names}
    assert set(seeds) == {7}
    for name in names:
        assert set(first[name]) == {first_cell, last_cell}
        assert first[name] != pytest.approx(first["fleet_nbm_trees"])
        assert unread[name] == pytest.approx(first[name])
        assert moved[name][first_cell] == pytest.approx(first[name][first_cell])
        assert moved[name][last_cell] != pytest.approx(first[name][last_cell])
    assert moved["fleet_nbm_trees"] == pytest.approx(first["fleet_nbm_trees"])


def test_the_ridge_reads_the_conditions_of_the_cells_own_hour() -> None:
    turbines = farm()
    cell = (hour_of(START) + 400, axis_of("1", START), 0)
    only = ["fleet_nbm_trees"]

    first = answered(turbines, [cell], mean_of_targets, seed=1, trees=only, small=mean_of_targets)
    turbines[0].values[cell[0], CONDITIONS[2]] += 1.0
    again = answered(turbines, [cell], mean_of_targets, seed=1, trees=only, small=mean_of_targets)

    assert again["fleet_nbm_trees_ridge"] != pytest.approx(first["fleet_nbm_trees_ridge"])
    assert again["fleet_nbm_trees_offset"] == pytest.approx(first["fleet_nbm_trees_offset"])
    assert again["fleet_nbm_trees"] == pytest.approx(first["fleet_nbm_trees"])


def test_trees_that_read_no_condition_are_corrected_too() -> None:
    cell = (hour_of(START) + 400, axis_of("1", START), 0)

    out = answered(
        farm(), [cell], mean_of_targets, seed=1, trees=["fleet_trees"], small=mean_of_targets
    )

    assert set(out) == {"fleet_trees", *(f"fleet_trees{suffix}" for suffix in SUFFIXES)}
    assert all(cell in answers for answers in out.values())


def robust(median: float, mad: float, bound: float = 100.0) -> ChannelStatistics:
    return ChannelStatistics(
        10, median, 3.0, Normalisation.ROBUST, median=median, mad=mad, bound=bound
    )


def test_the_other_farms_hours_are_scored_as_the_farms_own_would_be() -> None:
    # The same raw reading, 52 degrees, scored by each farm's statistics.
    source = {c: robust(40.0, 2.0) for c in CHANNELS}
    target = {c: robust(50.0, 1.0) for c in CHANNELS}
    target[CHANNELS[1]] = ChannelStatistics(10, 45.0, 4.0, Normalisation.STANDARD)
    values = np.full((3, len(CHANNELS)), (52.0 - 40.0) / (1.4826 * 2.0))
    values[1, 0] = np.nan
    values[2, 0] = 100.0

    (out,) = rescored([Turbine("t", values)], source, target)

    assert out.values[0, 0] == pytest.approx((52.0 - 50.0) / 1.4826)
    assert out.values[0, 1] == pytest.approx((52.0 - 45.0) / 4.0)
    assert np.isnan(out.values[1, 0])
    # At the source's bound the reading is 40 + 100 robust deviations of 2.97: past the target's.
    assert out.values[2, 0] == pytest.approx(100.0)
    assert out.values[0, 0] == pytest.approx(target[CHANNELS[0]].normalise(52.0))


def test_a_score_no_line_maps_is_refused() -> None:
    source = {c: robust(40.0, 2.0) for c in CHANNELS}
    target = dict(source)
    target[CHANNELS[3]] = ChannelStatistics(
        10, 0.0, 1.0, Normalisation.QUANTILE, quantiles=tuple(np.linspace(-3.0, 3.0, 1001))
    )
    with pytest.raises(ValueError, match="not scored affinely"):
        rescored([], source, target)


def published(path: Path, hourly: Path, channels: tuple[str, ...] = CHANNELS) -> None:
    statistics = PublishedChannelStatistics(
        10, 5.0, 3.0, normalisation="robust", median=5.0, mad=1.0, bound=100.0
    )
    stated = tuple(
        PublishedChannel(channel_id=i + 1, corpus="alpha", channel=c, statistics=statistics)
        for i, c in enumerate(channels)
    )
    data = PublishedCorpusManifestJson().encode(manifest(channels=stated))
    path.write_bytes(data)
    hourly.mkdir(exist_ok=True)
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    for turbine in ("1", "2"):
        (hourly / f"hourly-{turbine}.json").write_text(
            json.dumps({"manifest": [f"durable/{digest}", digest], "corpus": "alpha"})
        )


def test_a_farms_scores_come_from_the_manifest_its_hours_were_read_from(tmp_path: Path) -> None:
    published(tmp_path / "m.json", tmp_path / "h")

    scores = publication_scores(tmp_path / "m.json", tmp_path / "h")

    assert sorted(scores) == sorted(CHANNELS)
    assert scores[CHANNELS[0]].normalise(5.0 + 1.4826) == pytest.approx(1.0)
    published(tmp_path / "other.json", tmp_path / "g", channels=(*CHANNELS, "Extra"))
    with pytest.raises(ValueError, match="was read from"):
        publication_scores(tmp_path / "other.json", tmp_path / "h")
    published(tmp_path / "short.json", tmp_path / "s", channels=CHANNELS[:-1])
    with pytest.raises(ValueError, match="scores no"):
        publication_scores(tmp_path / "short.json", tmp_path / "s")


def test_a_senvion_farms_tree_rows_and_rescored_hours_are_what_they_were_to_the_bit() -> None:
    turbines = [
        Turbine(name, patterned(700, len(CHANNELS)) + shift)
        for name, shift in (("1", 0.0), ("2", 0.5))
    ]
    read = {t.name: (scorable(t.values), latest(t.values)) for t in turbines}

    parts: list[np.ndarray | str] = []
    for tree in TREES:
        for gaps in (False, True):
            for name, (rows, targets) in fleet_rows(
                turbines, read, ROWS[tree], 4, 650, gaps=gaps
            ).items():
                parts += [tree, name, rows, targets]
    robust = {
        c: ChannelStatistics(
            100,
            3.0 + i,
            2.0,
            Normalisation.ROBUST,
            median=2.5 + i,
            mad=1.5,
            bound=100.0,
            floor=0.05,
        )
        for i, c in enumerate(CHANNELS)
    }
    standard = {c: ChannelStatistics(100, 1.0 + i, 4.0 + i) for i, c in enumerate(CHANNELS)}
    parts += [t.values for t in rescored(turbines, robust, standard)]
    parts += [t.values for t in rescored(turbines, standard, robust)]
    assert digest_of(*parts) == "6097dd1053e7a8d1cc42a5673562b87f50a49446b084eaa108a7d0c8c417777f"


def test_a_farm_of_another_layout_is_answered_by_trees_on_its_own_rows() -> None:
    rng = np.random.default_rng(6)
    begin, end = YEAR - 100 * 24, hour_of(START) + 60 * 24
    width = len(ANOTHER.channels)
    turbines = []
    for name in ("T01", "T04", "T05"):
        values = np.full((hour_of(READ_UNTIL), width), np.nan)
        values[begin:end] = np.cumsum(rng.normal(size=(end - begin, width)), axis=0) * 0.1
        turbines.append(Turbine(name, values, ANOTHER))
    hours = range(hour_of(START) + 200, hour_of(START) + 210)
    keys = [(hour, axis_of("T01", START), channel) for hour in hours for channel in (0, 1)]

    out = answered(turbines, keys, mean_of_targets, seed=1, trees=("fleet_nbm_trees",))

    assert set(out["fleet_nbm_trees"]) == set(keys)
    # 47 hours of the temperature, the layout's three conditions and a day of its power.
    rows = fleet_rows(
        turbines,
        {t.name: (scorable(t.values), latest(t.values)) for t in turbines},
        rows_of_tree("fleet_nbm_trees", ANOTHER),
        1,
        YEAR,
    )
    assert rows["T04"][0].shape[1] == CONTEXT + 3 + 24
    fits: list[int] = []
    counted = counting(fits)
    # Refused before the first fit, though the tree before the one refused could be fitted.
    with pytest.raises(ValueError, match="holds no rows for fleet_nbm_trees_currents"):
        answered(
            turbines, keys, counted, seed=1, trees=("fleet_nbm_trees", "fleet_nbm_trees_currents")
        )
    assert fits == []
    with pytest.raises(ValueError, match="are not one farm's"):
        answered(turbines, keys, mean_of_targets, seed=1, beside=farm())


def standard(
    layout_channels: tuple[str, ...], mean: float, std: float
) -> dict[str, ChannelStatistics]:
    """Standard statistics for a layout's channels: each channel's mean its place past ``mean``."""
    return {c: ChannelStatistics(100, mean + i, std) for i, c in enumerate(layout_channels)}


def test_a_farm_of_another_maker_is_read_through_its_counterparts_in_the_farms_scores() -> None:
    siemens = Turbine("T01", patterned(50, len(SIEMENS.channels)), SIEMENS)
    theirs, ours = standard(SIEMENS.channels, 1.0, 2.0), standard(SENVION.channels, 10.0, 4.0)

    (read,) = rescored([siemens], theirs, ours, SENVION)

    assert read.layout is SENVION
    assert read.values.shape == (50, len(SENVION.channels))
    stator, winding = SENVION.channels.index("Stator temperature 1"), 0
    assert SIEMENS.channels[winding] == "wtc_Gen1U1Tm_mean"
    # A score of two degrees a unit about one becomes the degrees, then the farm's own score.
    degrees = siemens.values[:, winding] * 2.0 + (1.0 + winding)
    expected = (degrees - (10.0 + stator)) / 4.0
    assert np.allclose(read.values[:, stator], expected, equal_nan=True)
    assert (
        np.isfinite(read.values[:, stator]).sum() == np.isfinite(siemens.values[:, winding]).sum()
    )
    # No counterpart: the converter's inlet air and the pitch motors' currents are missing.
    for channel in ("Ambient temperature (converter)", "Motor current axis 2"):
        assert np.isnan(read.values[:, SENVION.channels.index(channel)]).all()
    wind = read.values[:, SENVION.channels.index("Wind speed")]
    assert np.isfinite(wind).sum() == np.isfinite(siemens.values[:, 30]).sum()

    senvion = Turbine("1", patterned(50, len(SENVION.channels)))
    (back,) = rescored([senvion], ours, theirs, SIEMENS)
    assert back.layout is SIEMENS
    # The three windings all read the one stator: the same degrees, each in its own score.
    for column in range(3):
        raw = senvion.values[:, stator] * 4.0 + (10.0 + stator)
        assert np.allclose(back.values[:, column], (raw - (1.0 + column)) / 2.0, equal_nan=True)
    assert np.isfinite(back.values).any(axis=0).all()
    with pytest.raises(ValueError, match="no table pairs another's channels with Senvion's"):
        rescored([senvion], ours, ours, ANOTHER)


def stated_farm(directory: Path, bound: float = 100.0) -> Path:
    """A farm's file of statistics and one turbine's file that names it by its digest."""
    directory.mkdir()
    statistics = directory / "statistics.json"
    channels = {
        c: {"count": 50, "mean": 1.0 + i, "std": 2.0, "median": 1.5 + i, "mad": 1.0}
        for i, c in enumerate(SIEMENS.channels)
    }
    statistics.write_text(json.dumps({"bound": bound, "floor": 0.05, "channels": channels}))
    digest = f"sha256:{hashlib.sha256(statistics.read_bytes()).hexdigest()}"
    (directory / "hourly-T01.json").write_text(
        json.dumps({"statistics": ["statistics.json", digest]})
    )
    return statistics


def test_a_farm_read_from_its_files_is_scored_by_the_statistics_its_hours_name(
    tmp_path: Path,
) -> None:
    statistics = stated_farm(tmp_path / "h")

    scores = scores_of(statistics, tmp_path / "h", SIEMENS)

    assert set(scores) == set(SIEMENS.channels)
    hub = scores["wtc_HubTemp_mean"]
    place = SIEMENS.channels.index("wtc_HubTemp_mean")
    assert (hub.normalisation, hub.bound, hub.floor) == (Normalisation.ROBUST, 100.0, 0.05)
    assert (hub.count, hub.median, hub.mad, hub.std) == (50, 1.5 + place, 1.0, 2.0)
    assert hub.normalise(1.5 + place + 1.4826) == pytest.approx(1.0)
    other = tmp_path / "other.json"
    other.write_text(statistics.read_text() + " ")
    with pytest.raises(ValueError, match="was scored by"):
        stated_scores(other, tmp_path / "h", SIEMENS)
    with pytest.raises(ValueError, match=r"scores no \['CPU temperature'"):
        stated_scores(statistics, tmp_path / "h", SENVION)
    (tmp_path / "bare").mkdir()
    (tmp_path / "bare" / "hourly-T01.json").write_text("{}")
    with pytest.raises(ValueError, match="names nothing its hourly means were scored by"):
        scores_of(statistics, tmp_path / "bare", SIEMENS)


def test_trees_are_fitted_on_another_makers_farm_only_where_no_row_of_theirs_is_misread() -> None:
    only = ("fleet_nbm_trees",)

    assert unfit_for(SENVION, SENVION, tuple(TREES), gaps=False) is None
    # Every condition a Siemens turbine knows has a Senvion counterpart.
    assert unfit_for(SIEMENS, SENVION, only, gaps=False) is None
    # A Senvion turbine's sixth condition has none on Siemens: no row is whole.
    lacking = unfit_for(SENVION, SIEMENS, only, gaps=False)
    assert lacking is not None
    assert "Ambient temperature (converter)" in lacking
    assert "--gaps" in lacking
    assert unfit_for(SENVION, SIEMENS, only, gaps=True) is None
    window = unfit_for(SIEMENS, SENVION, ("fleet_trees", "fleet_nbm_trees"), gaps=True)
    assert window is not None
    assert "normal-behaviour trees alone" in window
    with pytest.raises(ValueError, match="no table pairs"):
        unfit_for(ANOTHER, SENVION, only, gaps=True)


def test_trees_fitted_on_another_farm_are_fitted_once_for_every_turbine_answered() -> None:
    turbines = farm()
    others = [Turbine(f"other/{t.name}", t.values + 0.25) for t in farm(seed=9)]
    hours = range(hour_of(START) + 200, hour_of(START) + 204)
    keys = [(hour, axis_of(name, START), 0) for hour in hours for name in ("1", "2", "3")]
    only = ("fleet_nbm_trees",)
    fits: list[int] = []
    counted = counting(fits)
    from_other = answered(turbines, keys, counted, seed=1, trees=only, fleet=others)
    once = len(fits)
    own = answered(turbines, keys, counted, seed=1, trees=only)

    # One fit of the channel serves the three turbines; the farm's own trees leave each out.
    assert (once, len(fits) - once) == (1, 3)
    assert set(from_other["fleet_nbm_trees"]) == set(own["fleet_nbm_trees"]) == set(keys)
    again = answered(turbines, keys, mean_of_targets, seed=1, trees=only, fleet=others)
    assert again == from_other
