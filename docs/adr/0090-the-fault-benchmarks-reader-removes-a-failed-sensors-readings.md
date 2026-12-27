# ADR-0090: The fault benchmark's reader removes a failed sensor's readings and answers no hour from a failed condition

- Status: accepted (2026-12-27)
- Date: 2026-12-27
- Extends ADR-0085 to the fault benchmark; its ranges are not carried over

## Context

The fault benchmark's reader (`scripts/care_excerpts.py`) read values raw; only a logger's
dropped row was made missing. An audit of the 52 excerpts of the 19 read turbines, without the
events' labels ([`wind-fleet-detection.md`](../verification/wind-fleet-detection.md),
2026-12-27), found:

- **A failed sensor's codes.** In the third farm 30 sensors in degrees hold readings no
  thermometer gives: 850.0 (93,000 ten-minute readings, a turbine's rows counted once),
  −3,276.7, about 2,090, −125, and averages spread between a code and the temperature. In the
  first farm two generator bearings stand at exactly 205.0 in 827 readings, with next to
  nothing between 100 and 200 degrees.
- **Readings that are measurements.** A transformer's cell in the second farm reads 150 to 191
  degrees in 50 readings that vary, and 100 to 150 degrees in ordinary operation.
- **A condition that failed inside any range.** In one excerpt the outside temperature a model
  is handed stands at 850 through most of the year, reads 59 to 200 through the rest and 89 to
  106 through the scored window; the farm's other turbines read 0 to 38.
- **Other units.** Pitch motors turn both ways and a wind speed reads below nought in a calm.
- The benchmark's authors remove no such value.

In six excerpts more than two hundred such readings lie in the event's own rows; a detector
that reads them ranks the excerpt high whatever the fault was.

## Decision

- **A reading of a sensor in degrees Celsius outside −50 to 200 is missing**, and so is an
  average whose own least or largest reading of the same ten minutes lies outside it, where the
  file holds them. The reader applies this once, for every consumer, in the fitted year and
  the scored window alike.
- **Other units are read as written.** No range there separates a failed sensor from load.
- **An hour is answered by no model of normal behaviour, and fitted on by none, where a
  condition's hourly mean lies beyond the typical span of the farm's other read turbines,
  widened by half its width on either side.** The typical span is the median, over those
  turbines, of each one's least and largest hourly mean over its fitted whole hours; among
  three or more, one failed turbine moves neither end. In the hourly means over rows of every
  status, which a forecaster reads, the condition alone goes missing. A turbine held unread is
  held to the span of its farm's read turbines.
- **The reader keeps which readings it removed.** The share of an hour's readings removed is
  written beside the detectors and read like one, as an answer with no model.
- The bounds and the margin were set after the audit, from no label, before any reading on
  the changed input and with no file of a turbine held unread opened.

## Consequences

- A sensor at its ceiling or at a code is no longer read as a large residual: what a limit
  alarm would catch is reported as such.
- The excerpt with the failed outside temperature loses every hour and leaves the ranking,
  counted. On the read turbines no other excerpt loses an answered hour to the rule.
- The first farm has three read turbines, so each is held to two: there the median is their
  middle, and a failed one would move it.
- The earlier readings of faults stand as made; the bars are read again on the changed input.
- Averages over a sensor failing part-way stay where a file holds no least and largest reading.
- The channel-local detector still reads codes in other units, bounded by its robust score.

## Alternatives considered

- *An upper bound of 150 degrees, as for the other wind farms*: removes the transformer's
  ordinary excursions in the second farm.
- *An upper bound of 250 degrees*: keeps a bearing sensor at its ceiling as a value, so a
  model is credited with what a limit catches.
- *The span of every other turbine*: takes hours from 34 of the 52 excerpts, each turbine
  having its own records, and one failed turbine widens it for the rest.
- *A margin of a quarter of the width*: takes 16 hours from four excerpts whose sensors work.
- *Answering the hour without the failed condition*: one excerpt would be answered from
  other inputs than the rest.
- *Removing that sensor from the farm's conditions*: no rule for a turbine held unread.

## Revisit when

- The benchmark's publisher states valid ranges or failure codes → those replace the bounds.
