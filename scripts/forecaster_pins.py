"""The forecaster's packages and the torch its fits run on, at the versions they were compared at.

A machine's image moves these between sessions; the fits compared with one another ran these. The
cell a run is generated as installs them (``adaptation_cell.py``), and a fit refuses to run under
any other (``fleet_chronos2_fit.py``), whose library code it repeats.
"""

FORECASTER = (
    "chronos-forecasting==2.3.2",
    "peft==0.18.1",
    "transformers==5.23.0",
    "accelerate==1.16.0",
)
TORCH = "2.14.1"


def pinned() -> dict[str, str]:
    """Each package's pinned version by its distribution's name, torch's included."""
    named = dict(pin.partition("==")[::2] for pin in FORECASTER)
    return {**named, "torch": TORCH}
