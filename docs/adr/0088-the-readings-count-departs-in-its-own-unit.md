# ADR-0088: The readings count departs in its own unit, never in the values'

- Status: accepted (2026-12-19)
- Date: 2026-12-19
- Amends ADR-0075 in how the readings count is floored

## Context

The channel-local detector (ADR-0075) reads each channel's window through five summaries, the
mean, the least and the largest value, the last reading and the log of the readings counted,
against the channel's recent windows. The history's spread is floored at a tenth of the
summary's spread over the fitting side. A summary without spread there took a tenth of the
median spread of every summary that had one, across all channels.

On the satellite telemetry the readings count never spreads on the fitting side, since the
sampling is regular. Its floor was therefore a tenth of the values' typical spread: on the first
mission 0.114 under the standard score and 0.096 under the robust score, on the second 0.061
under the standard score.
The count's departures were measured in a unit that the values' publication set
([telemetry-input.md](../verification/telemetry-input.md), 2026-11-12). The count carried 50 to
71 % of the top 1 % windows, and the `mean` over 72 hours of spans fell from 9.4 to 4.7 events
beyond chance when the telemetry moved to the robust score
([telemetry-channel-local.md](../verification/telemetry-channel-local.md), 2026-11-12).
ADR-0080 named this a flaw of the instrument.

## Decision

The count is floored in its own unit: one floor is a ratio of 1.1 between a window's readings
and its history's, either way (`READINGS_RATIO`; log 1.1 in the log of one more than the count).
The count takes no part in the typical spread a value summary without spread borrows.

One rule, `ChannelDepartures.floor_of`, serves the package's detector and the host reports.

## Evidence

The evidence was read on the first mission's fitting side under the robust score: 61,324
windows, no label. It used the reports' own history arrays, recomputed to the bit first
([telemetry-input.md](../verification/telemetry-input.md), 2026-12-19).

| | The rule before | This rule |
|---|---|---|
| Scores under a stress map of each channel's values (a from 0.05 to 50, b from −5 to 5) | change by up to 8.4 % | equal to 6 × 10⁻¹⁴ |
| Top 1 % windows of the `mean` over 24 hours of spans, kept against the rule before | — | 0.998 to 1.000 |
| A loss of half a channel's readings in an hour of 40 or of 176 | 6.97 or 7.16 floors, in a unit the values' scale sets | 7.02 or 7.21 floors, in the count's own |

Every value summary spreads over both missions' whole fitting sides (none of 192 on the first,
none of 44 on the second). A detector fitted there therefore no longer depends on how the
publication scales a channel. Fitted on a mission's first days, as the cold-start curves fit it,
9 to 47 of the first mission's 192 value summaries lack spread and still borrow.

The robust publication's ranking is kept because its borrowed floor, 0.096, lay close to
log 1.1. On the second mission, where the floor binds, the count's departures shrink to 0.64.

The package's tests hold this as known truth. Where every value spreads and the count is steady
over the fitting windows, departures under an affine map of each channel's values equal those
without it; the rule before fails this. Half the readings lost departs by log 2 over log 1.1,
about seven floors, at any density.

## Alternatives

- **The count leaves the departure.** It changes 14 to 31 % of the top 1 % windows, and whether
  the count's departures find events is unread. It is read beside this rule when the bars are
  read again.
- **The count floored at a tenth of its own standard deviation on the fitting side.** The floor
  then follows how often readings dropped (median 0.019). The count carries 58 to 79 % of the
  top 1 %, and on the spans' arms the ranking keeps a rank correlation as low as 0.24 with the
  old one.

## Consequences

- The bars are read again on the robust publication under this rule.
- Readings already made stand at their commits. On the second mission, and in the cold-start
  curves, the count's departures move.
- On the wind farms' benchmark the detectors read only whole hours of six readings. The count
  never departs there, and nothing changes.
- **A value summary without spread still borrows the typical spread of the other channels'
  values.** On the telemetry's whole fitting sides none lacks spread. On the wind farms'
  benchmark up to 12 % do, and there the departures still depend on how the other channels are
  scaled. How such a summary is floored is measured on the benchmark's read turbines before it
  is decided.

## 2026-12-20

The last consequence is decided by ADR-0089: a value summary without spread is floored in its own
channel's unit.
