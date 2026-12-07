import random
from math import comb
from statistics import NormalDist, variance

import pytest

from emblema.evaluation.domain.exceptions import InvalidCrossedUnitBootstrapError
from emblema.evaluation.domain.identifiers import UnitKey
from emblema.evaluation.domain.statistics.crossed_unit_bootstrap import CrossedUnitBootstrap
from emblema.evaluation.domain.statistics.crossed_units import CrossedCell, CrossedUnits
from emblema.evaluation.domain.statistics.student_t import StudentT

MONTHS = tuple(f"2023-{month:02d}" for month in range(1, 13))


def group(
    name: str,
    means: dict[str, float],
    *,
    occasions: tuple[str, ...] = MONTHS,
    effects: dict[str, float] | None = None,
) -> CrossedUnits:
    """Units at their ``means`` with an occasion's ``effects`` on all of them, one window a cell."""
    cells = tuple(
        CrossedCell(
            unit=UnitKey(unit),
            occasion=occasion,
            windows=1,
            sums=(mean + (effects or {}).get(occasion, 0.0),),
        )
        for unit, mean in means.items()
        for occasion in occasions
    )
    return CrossedUnits(group=name, members=("trees",), cells=cells)


def test_units_that_read_alike_on_every_occasion_leave_their_own_spread_alone() -> None:
    # Means -0.1, -0.2, -0.3, -0.4: their variance 1/60 over four units, three degrees.
    read = CrossedUnitBootstrap(resamples=200).read(
        [group("farm", {"a": -0.1, "b": -0.2, "c": -0.3, "d": -0.4})]
    )

    assert read.log_ratio == pytest.approx(-0.25)
    assert read.occasion_variance == pytest.approx(0.0, abs=1e-24)
    assert read.unit_variance == pytest.approx(1 / 60 / 4)
    assert read.degrees == 3
    # 3.1824 at three degrees.
    assert read.edges()[1] == pytest.approx(-0.25 + 3.1824 * (1 / 240) ** 0.5, abs=1e-5)


def test_an_occasion_that_moves_every_unit_alike_shows_in_the_draws_and_not_between_units() -> None:
    effects = {month: 0.3 * ((n % 3) - 1) for n, month in enumerate(MONTHS)}
    read = CrossedUnitBootstrap(resamples=20_000).read(
        [group("farm", {"a": -0.2, "b": -0.2, "c": -0.2}, effects=effects)]
    )

    # A mean of twelve occasions drawn with replacement varies by eleven twelfths of their
    # variance over twelve; scaled back up, the spread is the mean's own.
    assert read.unit_variance == pytest.approx(0.0, abs=1e-24)
    assert read.occasion_variance == pytest.approx(variance(effects.values()) / 12, rel=0.05)


def test_the_member_led_least_is_chosen_again_in_every_draw() -> None:
    # Half the months lead the trees by 0.4 and the ridge by nothing, half the reverse. A draw
    # of k months of the first kind reads the member led least at -0.4 min(k, 12 - k) / 12; a
    # member fixed beforehand would read -0.4 k / 12, which spreads nearly three times as far.
    cells = tuple(
        CrossedCell(
            unit=UnitKey(unit),
            occasion=month,
            windows=1,
            sums=(-0.4, 0.0) if n % 2 else (0.0, -0.4),
        )
        for unit in ("a", "b")
        for n, month in enumerate(MONTHS)
    )
    crossed = CrossedUnits(group="farm", members=("trees", "ridge"), cells=cells)

    read = CrossedUnitBootstrap(resamples=20_000).read([crossed])

    share = [comb(12, k) / 2**12 for k in range(13)]
    value = [-0.4 * min(k, 12 - k) / 12 for k in range(13)]
    mean = sum(s * v for s, v in zip(share, value, strict=True))
    spread = sum(s * (v - mean) ** 2 for s, v in zip(share, value, strict=True))
    assert read.occasion_variance == pytest.approx(spread * 12 / 11, rel=0.05)
    assert read.log_ratio == pytest.approx(-0.2)


def test_an_occasion_reaches_every_group_that_shares_it() -> None:
    effects = {month: 0.2 * (-1) ** n for n, month in enumerate(MONTHS)}
    later = tuple(month.replace("2023", "2024") for month in MONTHS)
    shared = [
        group("one", {"a": -0.2, "b": -0.2}, effects=effects),
        group("two", {"c": -0.2, "d": -0.2}, effects=effects),
    ]
    apart = [
        shared[0],
        group(
            "two",
            {"c": -0.2, "d": -0.2},
            occasions=later,
            effects=dict(zip(later, effects.values(), strict=True)),
        ),
    ]
    bootstrap = CrossedUnitBootstrap(resamples=20_000)

    # Drawn together the two groups' means move as one; drawn apart they average out by half.
    assert bootstrap.read(shared).occasion_variance == pytest.approx(
        2 * bootstrap.read(apart).occasion_variance, rel=0.08
    )


def test_the_units_of_every_group_are_read_as_one() -> None:
    # Two units at -0.5 and four at -0.1: each unit weighs alike, and the gap between the
    # groups' levels is spread between units like any other, 0.64 / 15 over six units.
    groups = [
        group("one", {"a": -0.5, "b": -0.5}),
        group("two", {"c": -0.1, "d": -0.1, "e": -0.1, "f": -0.1}),
    ]

    read = CrossedUnitBootstrap(resamples=50, repeat_variance=0.01).read(groups)

    assert read.degrees == 5
    assert read.log_ratio == pytest.approx(-1.4 / 6)
    assert read.unit_variance == pytest.approx(0.64 / 90)
    assert read.standard_error**2 == pytest.approx(0.64 / 90 + 0.01)
    assert [(part.group, part.member) for part in read.groups] == [
        ("one", "trees"),
        ("two", "trees"),
    ]
    assert [str(unit) for unit, _ in read.groups[1].unit_log_ratios] == ["c", "d", "e", "f"]
    assert [value for _, value in read.groups[0].unit_log_ratios] == pytest.approx([-0.5, -0.5])


def test_fewer_occasions_than_units_set_the_degrees() -> None:
    crossed = group("farm", {"a": -0.1, "b": -0.2, "c": -0.3, "d": -0.4}, occasions=MONTHS[:3])

    assert CrossedUnitBootstrap(resamples=50).read([crossed]).degrees == 2


def test_a_lead_that_is_not_there_is_confirmed_no_more_often_than_the_level_allows() -> None:
    # Six units a tenth apart and months that move them all by 0.13, with no lead planted. At
    # 2.5 % one-sided, 150 readings may confirm some four; either spread read alone, the
    # months' under the normal distribution or the units' under Student's t, confirms more.
    normal, student = NormalDist().inv_cdf(0.975), StudentT(degrees=5).quantile(0.975)
    both = months_alone = units_alone = 0
    for draw in range(150):
        rng = random.Random(draw)
        effects = {month: rng.gauss(0.0, 0.13) for month in MONTHS}
        made = group("farm", {unit: rng.gauss(0.0, 0.1) for unit in "abcdef"}, effects=effects)
        read = CrossedUnitBootstrap(resamples=100, seed=draw).read([made])
        both += read.edges()[1] < 0
        months_alone += read.log_ratio + normal * read.occasion_variance**0.5 < 0
        units_alone += read.log_ratio + student * read.unit_variance**0.5 < 0

    assert both <= 6 < months_alone
    assert units_alone > both


def test_one_seed_reads_the_same_and_another_differently() -> None:
    effects = {month: 0.1 * n for n, month in enumerate(MONTHS)}
    crossed = [group("farm", {"a": -0.1, "b": -0.3}, effects=effects)]

    first = CrossedUnitBootstrap(resamples=100, seed=1).read(crossed)

    assert CrossedUnitBootstrap(resamples=100, seed=1).read(crossed) == first
    assert CrossedUnitBootstrap(resamples=100, seed=2).read(crossed) != first


def test_a_unit_read_on_fewer_occasions_is_left_out_of_a_draw_that_misses_them() -> None:
    # Unit b is read in January alone; a draw without January reads unit a on its own.
    short = CrossedUnits(
        group="farm",
        members=("trees",),
        cells=(
            *group("farm", {"a": -0.1}).cells,
            CrossedCell(unit=UnitKey("b"), occasion=MONTHS[0], windows=1, sums=(-0.9,)),
        ),
    )

    read = CrossedUnitBootstrap(resamples=2_000).read([short])

    # About a third of the draws miss January, and read -0.1 where the others read -0.5.
    assert read.log_ratio == pytest.approx(-0.5)
    assert read.occasion_variance == pytest.approx(0.16 * 0.352 * 0.648 * 12 / 11, rel=0.1)


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        ([], "groups"),
        ([group("one", {"a": 0.0, "b": 0.0}), group("one", {"c": 0.0})], "groups"),
        ([group("one", {"a": 0.0, "b": 0.0}, occasions=MONTHS[:1])], "two of them"),
        ([group("one", {"a": 0.0})], "no spread"),
    ],
)
def test_groups_that_leave_no_spread_are_refused(groups: list[CrossedUnits], match: str) -> None:
    with pytest.raises(InvalidCrossedUnitBootstrapError, match=match):
        CrossedUnitBootstrap(resamples=10).read(groups)


def test_settings_that_read_nothing_are_refused() -> None:
    with pytest.raises(InvalidCrossedUnitBootstrapError, match="two resamples"):
        CrossedUnitBootstrap(resamples=1)
    for spread in (-0.1, float("nan"), float("inf")):
        with pytest.raises(InvalidCrossedUnitBootstrapError, match="repeat_variance"):
            CrossedUnitBootstrap(repeat_variance=spread)
