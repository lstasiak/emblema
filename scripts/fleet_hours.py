"""A wind farm's turbines as the cold-start readings take them: channels, time axis, axes.

The farm's publication holds sixty signals per turbine; a window of a cold-start reading holds
the seventeen component temperatures it scores and four signals it reads as context, and the
normal-behaviour answers also read the operating point, and in a variant the pitch motors'
currents, in the forecast hour. A farm of another maker names its signals otherwise and holds
other temperatures, so the channels read are a maker's layout, and a turbine carries its own.
Hours run from midnight UTC of 2016-01-01, the publication's origin, to the end of 2022, the last
year read: six turbines of the two farms, ten of the third and every hour from 2023 on are held
unread for one reading. A directory written through that reading's door (``fleet_held_out.py``)
names the declaration it was opened under; from it the turbines held unread load, on an axis that
runs to the end of 2024 and holds nothing before 2023. Only numpy and the standard library are
imported, so the published forecaster's own environment reads the turbines as the cells' script
does.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scripts.fleet_held_out import HeldUnreadError, opening_of

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


@dataclass(frozen=True)
class Layout:
    """The channels a maker's turbines are read by, in the order a turbine's columns hold them.

    The columns run: the temperatures scored, the signals a window reads beside them, the
    operating point, the pitch motors' currents.

    Attributes:
        maker: Whose turbines name their signals so.
        targets: The component temperatures a reading scores.
        context: The signals a window reads as context beside them.
        operating_point: What the controller sets from the wind, not from a temperature; read in
            the forecast hour by the normal-behaviour answers.
        currents: The pitch motors' currents, each a source of heat in a scored temperature,
            read in a descriptive variant only; none where the maker's pitch has no motor.
        known: The operating conditions a normal-behaviour answer knows in the forecast hour, in
            the order it reads them.
        load: The active power.
        groups: The temperatures by what they measure, for a comparison within each.
    """

    maker: str
    targets: tuple[str, ...]
    context: tuple[str, ...]
    operating_point: tuple[str, ...]
    currents: tuple[str, ...]
    known: tuple[str, ...]
    load: str
    groups: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @cached_property
    def window(self) -> tuple[str, ...]:
        return (*self.targets, *self.context)

    @cached_property
    def channels(self) -> tuple[str, ...]:
        return (*self.window, *self.operating_point, *self.currents)

    @cached_property
    def conditions(self) -> tuple[int, ...]:
        """Where the known conditions stand among the channels."""
        return tuple(self.channels.index(c) for c in self.known)

    @cached_property
    def currents_at(self) -> tuple[int, ...]:
        return tuple(self.channels.index(c) for c in self.currents)

    @cached_property
    def power(self) -> int:
        return self.channels.index(self.load)


SENVION = Layout(
    maker="Senvion",
    targets=(
        "CPU temperature",
        "Front bearing temperature",
        "Gear oil inlet temperature",
        "Gear oil temperature",
        "Generator bearing front temperature",
        "Generator bearing rear temperature",
        "Hub temperature",
        "Nacelle temperature",
        "Rear bearing temperature",
        "Rotor bearing temp",
        "Stator temperature 1",
        "Temp. top box",
        "Temperature motor axis 1",
        "Temperature motor axis 2",
        "Temperature motor axis 3",
        "Transformer cell temperature",
        "Transformer temperature",
    ),
    context=(
        "Wind speed",
        "Power",
        "Nacelle ambient temperature",
        "Ambient temperature (converter)",
    ),
    operating_point=("Rotor speed", "Blade angle (pitch position) A"),
    currents=("Motor current axis 1", "Motor current axis 2", "Motor current axis 3"),
    known=(
        "Wind speed",
        "Power",
        "Rotor speed",
        "Blade angle (pitch position) A",
        "Nacelle ambient temperature",
        "Ambient temperature (converter)",
    ),
    load="Power",
    groups=(
        ("stator", ("Stator temperature 1",)),
        (
            "main bearings",
            ("Front bearing temperature", "Rear bearing temperature", "Rotor bearing temp"),
        ),
        (
            "generator bearings",
            ("Generator bearing front temperature", "Generator bearing rear temperature"),
        ),
        (
            "pitch motors",
            ("Temperature motor axis 1", "Temperature motor axis 2", "Temperature motor axis 3"),
        ),
        ("gear oil", ("Gear oil inlet temperature", "Gear oil temperature")),
        ("transformer", ("Transformer temperature", "Transformer cell temperature")),
        (
            "cabinets and nacelle",
            ("CPU temperature", "Temp. top box", "Nacelle temperature", "Hub temperature"),
        ),
    ),
)
# Hill of Towie's turbines, by the columns of the publisher's ten-minute tables: every average of
# the temperature table held in every month of the years read but the ambient one, which is a
# condition. The publisher's description names the first fourteen; the other sixteen, all measured
# temperatures, it described only when asked.
SIEMENS = Layout(
    maker="Siemens",
    targets=(
        "wtc_Gen1U1Tm_mean",
        "wtc_Gen1V1Tm_mean",
        "wtc_Gen1W1Tm_mean",
        "wtc_GenBeGTm_mean",
        "wtc_GenBeRTm_mean",
        "wtc_GeOilTmp_mean",
        "wtc_HSGenTmp_mean",
        "wtc_HSRotTmp_mean",
        "wtc_IMSGenTm_mean",
        "wtc_IMSRotTm_mean",
        "wtc_HubTemp_mean",
        "wtc_HydOilTm_mean",
        "wtc_MainBTmp_mean",
        "wtc_NacelTmp_mean",
        "wtc_TraOilTF_mean",
        "wtc_TraRooTF_mean",
        "wtc_ConvWTmp_mean",
        "wtc_ReacUTmp_mean",
        "wtc_ReacVTmp_mean",
        "wtc_ReacWTmp_mean",
        "wtc_GFilB1Tm_mean",
        "wtc_GFilB2Tm_mean",
        "wtc_GFilB3Tm_mean",
        "wtc_BrkTmpGn_mean",
        "wtc_A1ExtTmp_mean",
        "wtc_A3LefTmp_mean",
        "wtc_A3RigTmp_mean",
        "wtc_A9IntTmp_mean",
        "wtc_A21IntTm_mean",
        "wtc_DeltaTmp_mean",
    ),
    context=("wtc_AcWindSp_mean", "wtc_ActPower_mean", "wtc_AmbieTmp_mean"),
    operating_point=("wtc_MainSRpm_mean", "wtc_PitcPosA_mean"),
    currents=(),
    known=(
        "wtc_AcWindSp_mean",
        "wtc_ActPower_mean",
        "wtc_MainSRpm_mean",
        "wtc_PitcPosA_mean",
        "wtc_AmbieTmp_mean",
    ),
    load="wtc_ActPower_mean",
    groups=(
        ("generator windings", ("wtc_Gen1U1Tm_mean", "wtc_Gen1V1Tm_mean", "wtc_Gen1W1Tm_mean")),
        ("generator bearings", ("wtc_GenBeGTm_mean", "wtc_GenBeRTm_mean")),
        (
            "gearbox",
            (
                "wtc_GeOilTmp_mean",
                "wtc_HSGenTmp_mean",
                "wtc_HSRotTmp_mean",
                "wtc_IMSGenTm_mean",
                "wtc_IMSRotTm_mean",
            ),
        ),
        ("main bearing", ("wtc_MainBTmp_mean",)),
        ("hub and pitch hydraulics", ("wtc_HubTemp_mean", "wtc_HydOilTm_mean")),
        ("transformer", ("wtc_TraOilTF_mean", "wtc_TraRooTF_mean")),
        (
            "converter",
            (
                "wtc_ConvWTmp_mean",
                "wtc_ReacUTmp_mean",
                "wtc_ReacVTmp_mean",
                "wtc_ReacWTmp_mean",
                "wtc_GFilB1Tm_mean",
                "wtc_GFilB2Tm_mean",
                "wtc_GFilB3Tm_mean",
                "wtc_DeltaTmp_mean",
            ),
        ),
        (
            "cabinets, brake and nacelle",
            (
                "wtc_A1ExtTmp_mean",
                "wtc_A3LefTmp_mean",
                "wtc_A3RigTmp_mean",
                "wtc_A9IntTmp_mean",
                "wtc_A21IntTm_mean",
                "wtc_BrkTmpGn_mean",
                "wtc_NacelTmp_mean",
            ),
        ),
    ),
)
LAYOUTS = (SENVION, SIEMENS)
# Which Senvion channel stands for each Siemens channel when a model fitted on one maker's farm
# answers the other's, written from the components' names before any value was read: the same
# component where both makers measure it, else the nearest by what heats it. A model's answer is
# corrected on the answered turbine's own hours, so a loose pair gives a weaker answer, not a
# wrong one.
SIEMENS_AS_SENVION = {
    "wtc_Gen1U1Tm_mean": "Stator temperature 1",
    "wtc_Gen1V1Tm_mean": "Stator temperature 1",
    "wtc_Gen1W1Tm_mean": "Stator temperature 1",
    # The side towards the rotor taken as the front, for the generator's bearings and for the
    # gearbox's alike. Senvion's front and rear bearings are its two axle bearings: a shaft's
    # bearings as the gearbox's are, the side of each a guess.
    "wtc_GenBeRTm_mean": "Generator bearing front temperature",
    "wtc_GenBeGTm_mean": "Generator bearing rear temperature",
    "wtc_GeOilTmp_mean": "Gear oil temperature",
    "wtc_HSRotTmp_mean": "Front bearing temperature",
    "wtc_HSGenTmp_mean": "Rear bearing temperature",
    "wtc_IMSRotTm_mean": "Front bearing temperature",
    "wtc_IMSGenTm_mean": "Rear bearing temperature",
    "wtc_HubTemp_mean": "Hub temperature",
    "wtc_MainBTmp_mean": "Rotor bearing temp",
    "wtc_NacelTmp_mean": "Nacelle temperature",
    "wtc_TraOilTF_mean": "Transformer temperature",
    "wtc_TraRooTF_mean": "Transformer cell temperature",
    # No such component on a Senvion turbine, whose pitch is electric and whose converter has no
    # temperature among the signals read: the nearest by what heats it.
    "wtc_HydOilTm_mean": "Temperature motor axis 1",
    "wtc_ConvWTmp_mean": "Transformer temperature",
    "wtc_ReacUTmp_mean": "Transformer temperature",
    "wtc_ReacVTmp_mean": "Transformer temperature",
    "wtc_ReacWTmp_mean": "Transformer temperature",
    "wtc_GFilB1Tm_mean": "Transformer temperature",
    "wtc_GFilB2Tm_mean": "Transformer temperature",
    "wtc_GFilB3Tm_mean": "Transformer temperature",
    # Cabinets, by the one cabinet Senvion reads; a brake that seldom heats and the converter's
    # delta modules, by the air around them. The modules' pair was set before the publisher
    # named the signal and stays, so that earlier readings repeat; their group follows the name.
    "wtc_A1ExtTmp_mean": "Temp. top box",
    "wtc_A3LefTmp_mean": "Temp. top box",
    "wtc_A3RigTmp_mean": "Temp. top box",
    "wtc_A9IntTmp_mean": "Temp. top box",
    "wtc_A21IntTm_mean": "Temp. top box",
    "wtc_BrkTmpGn_mean": "Nacelle temperature",
    "wtc_DeltaTmp_mean": "Nacelle temperature",
    "wtc_AcWindSp_mean": "Wind speed",
    "wtc_ActPower_mean": "Power",
    "wtc_MainSRpm_mean": "Rotor speed",
    "wtc_PitcPosA_mean": "Blade angle (pitch position) A",
    "wtc_AmbieTmp_mean": "Nacelle ambient temperature",
}
# The other way; the converter's inlet air and the pitch motors' currents have no counterpart.
SENVION_AS_SIEMENS = {
    "Stator temperature 1": "wtc_Gen1U1Tm_mean",
    "Generator bearing front temperature": "wtc_GenBeRTm_mean",
    "Generator bearing rear temperature": "wtc_GenBeGTm_mean",
    "Gear oil temperature": "wtc_GeOilTmp_mean",
    "Gear oil inlet temperature": "wtc_GeOilTmp_mean",
    "Front bearing temperature": "wtc_HSRotTmp_mean",
    "Rear bearing temperature": "wtc_HSGenTmp_mean",
    "Hub temperature": "wtc_HubTemp_mean",
    "Rotor bearing temp": "wtc_MainBTmp_mean",
    "Nacelle temperature": "wtc_NacelTmp_mean",
    "Transformer temperature": "wtc_TraOilTF_mean",
    "Transformer cell temperature": "wtc_TraRooTF_mean",
    "Temperature motor axis 1": "wtc_HydOilTm_mean",
    "Temperature motor axis 2": "wtc_HydOilTm_mean",
    "Temperature motor axis 3": "wtc_HydOilTm_mean",
    "CPU temperature": "wtc_A9IntTmp_mean",
    "Temp. top box": "wtc_A9IntTmp_mean",
    "Wind speed": "wtc_AcWindSp_mean",
    "Power": "wtc_ActPower_mean",
    "Rotor speed": "wtc_MainSRpm_mean",
    "Blade angle (pitch position) A": "wtc_PitcPosA_mean",
    "Nacelle ambient temperature": "wtc_AmbieTmp_mean",
}
# The first farms read are Senvion's, and what reads only them names their channels so.
TARGETS = SENVION.targets
WINDOW = SENVION.window
CHANNELS = SENVION.channels
CONDITIONS = SENVION.conditions
POWER = SENVION.power
# The publication's time axis starts here and holds no hour from the year it ends.
ORIGIN = date(2016, 1, 1)
READ_UNTIL = date(2023, 1, 1)
# The years held unread end here; what the farms hold of later years stays closed after the one
# reading too.
HELD_UNTIL = date(2025, 1, 1)
HOURS_PER_DAY = 24
# The turbines held unread for one final reading, as ``wind_fleet_audit.py held`` and
# ``hill_of_towie_hours.py held`` draw them with seed 1; written out because this module must load
# where the package does not, and pinned to those draws by a test. The farms name their turbines
# in different forms, so one set serves.
HELD_UNREAD = frozenset(
    {"2", "6"}
    | {"05", "09", "11", "12"}
    | {"T02", "T03", "T08", "T09", "T11", "T12", "T14", "T15", "T16", "T21"}
)


def hour_of(day: date) -> int:
    return (day - ORIGIN).days * HOURS_PER_DAY


def axis_of(turbine: str, start: date) -> str:
    return f"{turbine}@{start.isoformat()}"


def parsed_axis(axis: str) -> tuple[str, date]:
    """The turbine and start an axis names.

    Raises:
        ValueError: If the axis is not ``<turbine>@<date>``.
    """
    turbine, _, day = axis.partition("@")
    if not turbine or not day:
        raise ValueError(f"{axis!r} names no turbine and start")
    return turbine, date.fromisoformat(day)


def counterparts(answered: Layout, source: Layout) -> dict[str, str]:
    """For each channel of ``answered`` that ``source`` has one for, the source's channel.

    A layout stands for itself. A target always has a counterpart; a condition may have none.

    Raises:
        ValueError: If no table pairs the two makers, or it leaves a target without a pair or
            names a channel the source's layout does not hold.
    """
    if answered == source:
        return {channel: channel for channel in answered.channels}
    tables = {
        ("Siemens", "Senvion"): SIEMENS_AS_SENVION,
        ("Senvion", "Siemens"): SENVION_AS_SIEMENS,
    }
    if (answered.maker, source.maker) not in tables:
        raise ValueError(f"no table pairs {answered.maker}'s channels with {source.maker}'s")
    table = tables[answered.maker, source.maker]
    pairs = {channel: table[channel] for channel in answered.channels if channel in table}
    bare = [target for target in answered.targets if target not in pairs]
    astray = sorted(set(pairs.values()) - set(source.channels))
    if bare or astray:
        raise ValueError(f"the table leaves {bare} without a pair and names {astray}")
    return pairs


def layout_of(channels: Sequence[str]) -> Layout:
    """The one layout whose every channel is among ``channels``.

    Raises:
        ValueError: If no layout's channels are all there, naming those the nearest lacks, or
            several layouts' are.
    """
    lacking = {
        layout.maker: [c for c in layout.channels if c not in channels] for layout in LAYOUTS
    }
    whole = [layout for layout in LAYOUTS if not lacking[layout.maker]]
    if len(whole) > 1:
        raise ValueError(f"holds the channels of {[layout.maker for layout in whole]} alike")
    if not whole:
        raise ValueError(f"holds no {min(lacking.values(), key=len)}")
    return whole[0]


@dataclass(frozen=True)
class Turbine:
    """A turbine's hourly means of its layout's channels, on the farm's axis, NaN where unread.

    Invariant: the values hold one column for each channel of the layout.
    """

    name: str
    values: Floats
    layout: Layout = SENVION

    def __post_init__(self) -> None:
        if self.values.shape[1] != len(self.layout.channels):
            raise ValueError(
                f"turbine {self.name} holds {self.values.shape[1]} columns, not the "
                f"{len(self.layout.channels)} channels of {self.layout.maker}'s layout"
            )

    def before(self, start: int) -> Turbine:
        """The turbine as a new system from ``start``: every hour before it unknown."""
        values = self.values.copy()
        values[:start] = np.nan
        return replace(self, values=values)


def farm_layout(turbines: Sequence[Turbine]) -> Layout:
    """The layout a farm's turbines share.

    Raises:
        ValueError: If there is no turbine, or they are of several layouts.
    """
    layouts = {t.layout for t in turbines}
    if not layouts:
        raise ValueError("no turbine was loaded, so no layout is the farm's")
    if len(layouts) > 1:
        makers = sorted(layout.maker for layout in layouts)
        raise ValueError(f"turbines of the layouts {makers} are not one farm's")
    (layout,) = layouts
    return layout


def loaded(directory: Path, turbines: Sequence[str]) -> list[Turbine]:
    """The turbines' hourly means of their layout's channels, on one axis to the end read.

    A turbine's layout is the one whose channels its file holds. A directory opened for the
    one reading of the turbines and years held unread holds those years alone, and its axis
    runs to their end.

    Raises:
        HeldUnreadError: If a turbine is held unread or the directory's door does not open.
        ValueError: If a turbine holds no layout's channels whole, or an hour outside the
            years the directory may hold.
    """
    first, end = years_of(directory, turbines)
    out = []
    for name in turbines:
        with np.load(directory / f"hourly-{name}.npz") as arrays:
            channels = [str(c) for c in arrays["channels"]]
            hours, means = arrays["hours"], arrays["means"].astype(np.float64)
        try:
            layout = layout_of(channels)
        except ValueError as error:
            raise ValueError(f"turbine {name} {error}") from error
        if hours.max() >= end:
            raise ValueError(
                f"turbine {name} holds an hour past {HELD_UNTIL if first else READ_UNTIL}"
            )
        if hours.min() < first:
            raise ValueError(f"turbine {name} holds an hour before {READ_UNTIL}, among opened ones")
        values = np.full((end, len(layout.channels)), np.nan)
        values[hours] = means[:, [channels.index(c) for c in layout.channels]]
        out.append(Turbine(name, values, layout))
    return out


def years_of(directory: Path, turbines: Sequence[str]) -> tuple[int, int]:
    """The hours a directory's turbines may hold, from the first to before the last.

    The years read, in a directory no door wrote; the years held unread and nothing else, in
    one opened for their reading.

    Raises:
        HeldUnreadError: If no door wrote the directory and a turbine is held unread, or the
            door that wrote it does not open.
    """
    if opening_of(directory) is not None:
        return hour_of(READ_UNTIL), hour_of(HELD_UNTIL)
    held = sorted(HELD_UNREAD.intersection(turbines))
    if held:
        raise HeldUnreadError(f"turbines {held} are held unread")
    return 0, hour_of(READ_UNTIL)


def standing(directory: Path, turbine: str) -> Ints:
    """The hours of a turbine's record that repeat the hour before on every channel it holds.

    A record that stands still holds no reading of its own, and an answer that repeats the last
    hour hits it exactly. The first hour of such a stretch is a reading; those that repeat it
    are not. Every channel the turbine ever reads must read in both hours: taken over the
    channels that happen to read, a farm whose slow signals read alone for an hour would lose
    thousands of hours no record stood still in.

    Raises:
        HeldUnreadError: If the turbine is held unread and no door opened the directory.
        ValueError: If the record holds an hour outside the years the directory may hold.
    """
    first, end = years_of(directory, [turbine])
    with np.load(directory / f"hourly-{turbine}.npz") as arrays:
        hours, means = arrays["hours"], arrays["means"]
    if hours.size and (hours.max() >= end or hours.min() < first):
        raise ValueError(f"turbine {turbine} holds an hour outside the years its directory may")
    # A channel the turbine never reads repeats nothing, and would hide every hour that stands.
    means = means[:, ~np.isnan(means).all(axis=0)]
    repeats = np.all(means[1:] == means[:-1], axis=1) & (np.diff(hours) == 1)
    out: Ints = hours[1:][repeats].astype(np.int64)
    return out


def another_farm(directory: Path, own: Path) -> list[Turbine]:
    """Every turbine of a farm read beside or instead of the farm answered, by name.

    Raises:
        ValueError: If ``directory`` is ``own``, the farm answered: its turbines would be read
            under another farm's name, the new turbine among them.
    """
    if directory.resolve() == own.resolve():
        raise ValueError(f"{directory} is the farm answered, not another one")
    return loaded_farm(directory)


def farm_of(directory: Path) -> str:
    """The farm whose turbines ``directory`` holds, as the files beside their means name it.

    Raises:
        ValueError: If the files name no farm, or more than one.
    """
    named = {
        str(json.loads(path.read_text()).get("corpus", ""))
        for path in directory.glob("hourly-*.json")
    }
    if len(named) != 1 or "" in named:
        raise ValueError(f"{directory} names {sorted(named) or 'no farm'}, not one farm")
    (farm,) = named
    return farm


def loaded_farm(directory: Path) -> list[Turbine]:
    """Every turbine whose hourly means ``directory`` holds, by name."""
    names = sorted(p.stem.removeprefix("hourly-") for p in directory.glob("hourly-*.npz"))
    return loaded(directory, names)
