# ADR-0091: A sensor that failed for good keeps no reading

- Status: accepted (2026-12-28)
- Date: 2026-12-28
- Extends ADR-0090

## Context

The fault benchmark's reader makes a reading in degrees outside −50 to 200 missing, with an
average whose own least or largest reading lies outside it (ADR-0090). A reading of the bars on
that input ([`wind-fleet-detection.md`](../verification/wind-fleet-detection.md), 2026-12-27)
found a sensor that fails inside the range. The stator winding temperature of one turbine of
the third farm drifts between its level and its code: the rule removes 83 % of its ten-minute
readings of the fitted year, and in one excerpt the hourly means that stay have a median of 93
degrees against 59 to 70 on the farm's other turbines, with 222 hours above 120 where no
other turbine has one. Every model read those hours, in an excerpt with a fault and in one
without.

Counted without the events' labels on the 52 excerpts of the read turbines
(`scripts/care_value_audit.py`), the share of a sensor's fitted readings the rule removes is
above a half for three pairs of a sensor and an excerpt (0.83, 0.83 and 0.87) and at most
0.16 for every other.

## Decision

- **A sensor in degrees keeps no reading in an excerpt where a failed sensor wrote more than
  half of the readings it holds in the fitted year.** Readings the file does not hold, and
  those of a logger's dropped row, count on neither side; rows of every status count.
- **Only the fitted year decides.** What a sensor writes in the scored window does not choose
  what a detector reads of it; the readings removed there by ADR-0090 stay removed.
- The readings so removed are counted with the others in the share read beside the detectors.
- The threshold was set from no label, after the bars were read on the earlier input and
  before they are read again, with no file of a turbine held unread opened.

## Consequences

- On the read turbines the rule takes one component temperature from two excerpts of one
  turbine. The third pair is the outside temperature of the excerpt that already had no
  answered hour.
- The farm's model is fitted without those readings, so its answers for that temperature
  change in the farm's 27 other answered excerpts.
- Two excerpts of one turbine decide each on its own fitted year and may differ. Where
  their rows are matched, as for a sibling's fault hours and a table of a farm's hours, a
  sensor one of them keeps none of is left out of the match.
- A sensor that fails for good only in the scored window is still read through its fitted
  year: its codes are removed, and a drift inside the range there stays.
- A sensor failing through less than half of the year keeps its readings inside the range.
- The readings already made stand; the bars are read again on the changed input.

## Alternatives considered

- *Leaving it as a limitation*: the one reading on the held-out turbines would rest on any
  such sensor there.
- *A share over the whole excerpt*: the scored window would choose the detector's input.
- *Removing readings far from the farm's other turbines*: a component that overheats reads
  far from them too, and that is the fault.

## Revisit when

- The benchmark's publisher states which sensors failed → that list replaces the threshold.
