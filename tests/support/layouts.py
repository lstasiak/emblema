"""A maker's layout unlike Senvion's, for what must read a turbine by its own channels."""

from scripts.fleet_hours import Layout

# Two temperatures, three signals of context, one of the operating point and no current; the
# conditions are known in another order than the columns hold them.
ANOTHER = Layout(
    maker="another",
    targets=("oil", "bearing"),
    context=("wind", "power", "outside"),
    operating_point=("speed",),
    currents=(),
    known=("power", "speed", "outside"),
    load="power",
    groups=(("drive", ("oil", "bearing")),),
)
