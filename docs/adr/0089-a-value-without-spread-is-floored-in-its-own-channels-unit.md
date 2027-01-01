# ADR-0089: A value summary without spread is floored in its own channel's unit

- Status: accepted (2026-12-20)
- Date: 2026-12-20
- Amends ADR-0075 and ADR-0088 in how a value summary without spread is floored

## Context

The channel-local detector (ADR-0075) floors the spread of a channel's history at a tenth of
each summary's spread over the fitting side. A value summary without spread there took a tenth
of the median spread of every value summary that had one, across all channels (ADR-0088 kept
this for the values). Its departures were therefore measured in a unit set by how the other
channels are scaled.

On the satellite telemetry every value summary spreads over the whole fitting side, so the rule
never bound there. On the wind farms' benchmark up to 12 % of value summaries lack spread over the fitted year. Over
the fitted hours of 15 read excerpts, no label, an affine map of each channel's readings changed
the hour scores by up to 52 times their value under that rule. When the robust score was
replaced by the standard score with the same bound, farm C kept 0.00 to 0.26 of its top 1 %
hours.

## Decision

Every floor is in its own channel's unit (`ChannelDepartures.floor_of`):

- A value summary that spreads is floored at a tenth of its spread, as before.
- One without spread takes a tenth of the median spread of its own channel's value summaries that
  have one.
- Where none of the channel's values spreads, the floor is the smallest step between two readings
  the channel took. These are its least, largest and last values, which are readings; the mean is
  not, and floating-point rounding between means would set a step at rounding level.
- A channel that took one reading, or none, has no step. Its floor is infinite and its values
  depart nothing. Its count still departs (ADR-0088).

## Evidence

The rule was chosen by a comparison declared before it was read, on the benchmark's 51 ranked
excerpts of the 19 read turbines. These labels had been read before, so the areas are validation
numbers ([wind-fleet-detection.md](../verification/wind-fleet-detection.md), 2026-12-19 and
2026-12-20).

| | The rule before | This rule |
|---|---|---|
| Hour scores under an affine map of each channel, fitted hours, relative change | up to 52 | up to 6 × 10⁻¹⁰ |
| Farm C top 1 % kept, standard score for robust, fitted year | 0.00 to 0.26 | 0.40 to 1.00 |
| Family's best area, 48 excerpts | 0.680 | 0.727 |
| `max-bins-6h`, the rule before less this rule | | −0.047, chance 0.47 over every swap of turbines |

Farm C gains and farm A falls (0.714 to 0.571): A's grid frequency moves in steps of 0.1 Hz,
and each step no longer departs about 80 floors. The bound still clips the scores, so a change
of normalisation still moves some hours. The
declared rule took this floor unless its family's best fell more than 0.10 below the rule
before's with the named pair against it. No difference can be seen at ±0.18 on 48 excerpts, so
the floor is chosen for not depending on other channels' scaling, which the fitted hours show.

## Alternatives

- **The rule before.** Its departures depend on the scale of every other channel.
- **A channel of one reading borrows the typical spread.** On the benchmark every such channel
  keeps its one reading after the fitted year, so its scores equal this rule's to the bit. It
  would read a constant channel that moves in a unit set by the other channels, which is the
  flaw this decision removes.
- **The step over the means too.** Rounding between means sets floors near 10⁻¹⁷.

## Consequences

- The departures of every channel that holds two distinct readings on the fitting side are
  invariant to an affine map of that channel; the package's tests hold this as known truth.
- On the satellite telemetry no floor of a channel read on the fitting side changes, since
  every value summary there spreads. On a mission's first days some lack spread (ADR-0088), and
  the cold-start curves move.
- On the wind farms' benchmark the departures change where values lack spread, mostly in farm C.
  Readings already made stand at their commits.
- A channel constant over the fitting side, such as a command or a status, cannot depart in its
  values. Fitted on a turbine's first 7 days, 180 of 279 such channels take another reading
  later. A change of such a channel is an event of another kind and needs a detector of its own,
  or a floor fitted again once the channel has moved.
