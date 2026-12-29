# Faults on wind turbines: do detectors with no label rank them above quiet stretches?

The product's alarms on satellite telemetry are departures of each channel from its own recent
hours, with no model and no label (`telemetry-channel-local.md`). This note reads the same
detectors on a second kind of system, wind turbines with labelled faults, beside the comparator
that industry would reach for, a model of normal behaviour. The data is CARE to Compare
(`wind-fleet-sources.md`): 95 excerpts of 36 turbines. An excerpt is a year to fit on (the
fitted year) and a window after it that is scored (the scored window), holding one event: the
lead-up to a fault, or a stretch without one.

## 2026-11-22 — measured: a pilot of the detectors on the fitted years

**Question.** Before any scored window is read: which form of the model of normal behaviour
answers the temperatures better, do residuals taken out of fold stand for those of later hours,
and does the statistic rank placebo events at chance?

**Conditions.** Commit `ac14b709` and the working tree that became the instrument; Mac (M1 Pro),
CPU; `data/report/l62c/pilot.py` and `pilot_placebo.py`. The fitted years of the 19 turbines
read, without the hours lying in a scored window of the same turbine (matched by a hash of the
row's averages, whatever its stamp). The last 61 days of each year stand in for a scored
window; scale, floor and models are fitted on the hours before them. Limits were written before
the run. The departures on an hour's readings ran on farms A and B only (21 excerpts).

| Check | Limit | Read |
|---|---|---|
| Normal behaviour, form | the lower squared error out of fold | trees 1.71, ridge 4.74: trees |
| Residuals of the stand-in window over those out of fold; temperatures answered at all | 0.8 to 1.25; at least 90 % | trees 1.13, ridge 1.00; 99.9 % |
| Hours of the stand-in window above the earlier hours' 98th percentile, median | 1 to 6 % | departures 0.9 to 2.1 % (two of twelve under 1 %), trees 3.4 % |
| Placebo: events of the true lengths and labels laid at random in the year, area | 0.5 ± 0.04 | trees 0.49 and 0.51; the answer with no model 0.49; departures 0.49 to 0.60, four of twelve outside; the event's length alone 0.57, outside by construction |

**Conclusions.**

- The model of normal behaviour is boosted trees; its out-of-fold residuals run about a tenth
  below those of later hours.
- The placebo limit was too tight for the 14 to 43 excerpts a placebo ranks: shuffled labels
  spread its mean area by 0.014 to 0.043, and one series of seventeen lies beyond two such
  spreads (the largest departure of the readings over 24 hours, chance 0.01).
- Eleven of the twelve departures stand above 0.5, mean 0.53, with no consistent tie to the
  event's length (rank correlation −0.32 to +0.38). A lean that follows the labels is not
  removed by shuffling them; it is a limit of the reading below.

## 2026-11-22 — declared before the run: the channel-local departures and a model of normal behaviour on the read half of the fault benchmark

**Question.** Does the family of channel-local departures, taken from the telemetry unchanged,
rank the excerpts with a fault above those without? Does a model of normal behaviour?

**Conditions.**

| | |
|---|---|
| Commit | the one that adds this section; the instrument at `a7db1abb` |
| Machine | Mac (M1 Pro), CPU; validation numbers |
| Data | CARE to Compare, version 6 (Zenodo 15846963), read from its files. Read: 19 turbines, 52 excerpts, 24 with a fault and 28 without (farm A 6 and 7, B 4 and 5, C 14 and 16). Held unread: 17 turbines, 43 excerpts (`docs/preregistration.md`); the scripts refuse their files. |
| Hours | An excerpt is laid on its clock hours. An hour is whole with six rows, all of normal operation (status 0 or 2). Detectors read whole hours only: 99.7 %, 97.1 % and 94.7 % of the hours with a normal row in farms A, B and C. A row with half its averages at exactly nought is a dropped row. A channel is read in an hour only with all six readings. |
| Channel-local departures | The package's `ChannelDepartures` on hourly windows of six readings, the twelve detectors of the telemetry's verdict: largest or mean over channels, the hour's summary or its readings, against the 5, 23 or 71 hours before. Channels: every ten-minute average except angles and counters (42, 56 and 226). Each is scored in robust deviations from its median over the fitted year, clipped at ±100; in standard deviations where the robust spread is nought (up to 42 of farm C's 238 averages). An hour is scored where it is whole and half its history holds a reading. |
| Normal behaviour | Per component temperature (24, 24 and 74): boosted trees (XGBoost, rate 0.1, 300 rounds) from the hour's wind speed, power, rotor speed, pitch and outside temperatures and the mean power of the 3, 6 and 24 hours before. Never the temperature's own past. Fitted on the excerpt's year; its residuals there out of fold, weeks dealt to six folds in turn; the scored window answered by the whole year's model. An hour's score is the largest, or the mean, over temperatures of the absolute residual in the robust deviations of the year's. Two detectors. |
| Statistic | Per excerpt and detector: the largest median of the hourly score over 12 hours running inside the event, at least 9 of them scored (12 hours is the span the benchmark's counter needs). The statistic is one minus the share of the fitted year's blocks whose largest such median is as high; a block is any run of consecutive hours of the event's length. Events no block reaches tie at the top. An event a detector cannot read takes the lowest statistic. |
| Measure | The area under the curve between excerpts with a fault and without, pairs inside a farm only, for the best detector of a family. Its chance is the share of 10,000 shuffles of the labels inside each farm (seed 1) whose best reaches it. One excerpt without a fault (87, farm B) lies inside the lead-up of excerpt 27 and is ranked by nothing: 51 excerpts, 24 and 27. |
| Reading | `data/report/l62c/run.sh` (`care_departure_scores.py`, `care_normal_behaviour_scores.py --form trees`), then `care_detection_reading.py read`. |

**Rules.** Two verdicts, each a family's best against chance. The smaller chance is held to
1.25 % and the other to 2.5 % (Holm, one-sided). A verdict can confirm and cannot close: on 19
turbines a family that fails has not been shown to read nothing.

| Outcome | What follows |
|---|---|
| The departures pass, their best above the answer with no model | the telemetry's detectors carry to a second kind of system with no label and no tuning; the read half is a detection task for a model of new systems, the departures its bar |
| The departures pass, their best not above it | the pass is read as stops, not as faults seen early |
| Normal behaviour passes and the departures do not | a system driven by its operating conditions is read next through the residuals of a model of normal behaviour; a forecaster that knows the conditions is read as that model, against the trees |
| Neither passes | unresolved; the areas stand as descriptions and detection for new systems stays on the satellites |

Descriptive, with no verdict:

- every detector's own area: inside each farm, with its own uncorrected chance and an
  approximate interval over turbines drawn again; each verdict's best with excerpt 87 ranked;
- the difference of a named pair, the mean residual against the mean departure of the hour's
  readings over 24 hours, its chance from swapping the two inside each turbine;
- the answer with no model, the share of an hour's rows not of normal operation; the event's
  length alone;
- the departures over the temperatures only, and scaled on a turbine's first 7, 30 and 90 days
  (by the hour's summary, six detectors each); the model of normal behaviour fitted on the
  farm's other read turbines, its residuals still scaled on the excerpt's own year;
- the benchmark's own score and its four parts over all 52 excerpts as labelled, with the alarm
  at the level that 0.5, 1, 2, 5 and 10 % of the fitted year's scored hours exceed; no level is
  chosen;
- should a verdict pass, its family read again with the hours of each fitted year that lie in
  a sibling excerpt's fault lead-up left out of the year's blocks.

**Seen before this declaration.**

- The tables of events: labels, lengths and descriptions. The event's length alone ranks at
  0.57: 23 of 24 faults last less than 9 or more than 16 days, 23 of 28 quiet events between.
  By their descriptions at least five of farm C's 14 read faults leave no trace a sensor would
  show. The detectors and channels were fixed by rule, not by the descriptions.
- The wind speed of all 95 excerpts (2026-11-20, `wind-fleet-sources.md`); no value was joined
  to a label.
- The fitted years of the read turbines (the pilot above and `data/report/l62c/audit.py`). In
  45 ordered pairs of one turbine's excerpts the scored window of one lies in the other's year,
  8 under shifted stamps. The years are fitted as given, so the earlier note's "no scored window
  lies in another excerpt's training year" holds only between the two halves.
- No sensor of a scored window but the wind speed.

**Predictions.** No earlier interval of ours exists on turbines; the ranges rest on mechanism
and on two published readings.

| | Predicted | Source |
|---|---|---|
| Departures, best of twelve | area 0.50 to 0.68; does not pass | a history of at most 71 hours against lead-ups of 2 to 66 days; a conformal detector found 5 of 18 faults on held turbines (Liu, Chen and Wang, WES Discussions, wes-2026-145) |
| Normal behaviour, best of two | 0.55 to 0.75; unresolved, or passes narrowly | the trees explain 0.94 of the temperatures' variance; the benchmark's authors separate faults with an autoencoder of normal behaviour (Gück and others, *Data* 9(12):138, 2024) |
| The answer with no model | 0.50 to 0.70 | stops inside lead-ups, by the events' descriptions |
| The benchmark's score at 2 %, the named pair's two detectors | 0.40 to 0.56 | a coin scores 0.5 and the authors' autoencoder 0.66 (Gück and others); the held-turbine reading above 0.506 [0.378; 0.632]; a nearly silent alarm scores about 0.4 by its accuracy alone |

**Power** (`care_detection_reading.py power` on the 51 excerpts' layout; bars from 20,000 draws,
powers from 2,000).

| Family | Area its best must reach at 1.25 % / 2.5 % | Power at 1.25 %, true area 0.75 | true area 0.80 |
|---|---|---|---|
| Departures, twelve | 0.75 to 0.77 / 0.73 to 0.75 | 0.41 to 0.91 | 0.71 to 0.99 |
| Normal behaviour, two | 0.71 to 0.72 / 0.69 to 0.70 | 0.68 to 0.85 | 0.89 to 0.96 |

The lower power is where one detector of the family carries the fault, the higher where all do.
With no skill the best of twelve stands at about 0.59 and the best of two at 0.53. With no fault
the shuffle passes a family of twelve at its level where excerpts are independent (1.25 % and
2.95 % at the two levels, within the draws' noise) and less often where a turbine's excerpts
share a part of their score (0.4 to 0.6 % and 0.9 to 1.5 %).

**Trial, before this declaration.** The exact commands ran on six excerpts: per farm, the first
with a fault and the first without (`data/report/l62c/trial.sh`). The reading shuffled labels
inside each farm, wrote no excerpt's statistic and printed only the sizes of its tables; its
files were deleted unopened.

**Limitations (declared).**

- Half the benchmark, 19 turbines: every number is a validation number. The held half waits for
  one reading of a later detector.
- Shuffling labels inside a farm takes the quiet events for exchangeable with the faults. 24 of
  the 52 events run beside another read turbine's in real time, and a turbine's excerpts share
  rows.
- 16 of the 24 faults and 11 of the 28 quiet excerpts hold a sibling's event in their fitted
  year, and 15 years hold a fault's lead-up, 9 of them a quiet excerpt's. A lead-up in the year
  raises its blocks and lowers the excerpt's statistic, which leans towards a larger area.
- The events are read as annotated; a lead-up's true start is unknown.
- The benchmark's score reads the alarm's level more than the ranking: its accuracy is two
  fifths of it and gates the rest.

## 2026-11-22 — measured: the first reading, by an instrument that tied an event's score to its stops

**Question.** As declared above. The reading ran once. Its instrument scored an event lower the
less of it was in normal operation, which follows the label, so its numbers say nothing of the
detectors and are kept as the record of what was read.

**Conditions.** Declaration `5b60406e`, instrument `a7db1abb`; Mac (M1 Pro), CPU; validation
numbers. `data/report/l62c/run.sh` in parts of six excerpts, then `read.sh`. Six workers on farm
C's excerpts exhausted the memory; from the fifth part four ran. Departures 4 h 14 min, normal
behaviour 28 min.

| | Best detector | Area | Chance | Verdict |
|---|---|---|---|---|
| Departures, twelve | mean of the hour's summary, 6 hours | 0.486 | 0.95 | not confirmed |
| Normal behaviour, two | largest residual | 0.463 | 0.78 | not confirmed |

| Beside | Area | In farms A, B, C |
|---|---|---|
| The answer with no model | 0.775, interval 0.64 to 0.91, own chance 0.001 | 0.98, 0.22, 0.78 |
| The event's length alone | 0.574 | 0.30, 0.75, 0.61 |
| The twelve departures, each | 0.30 to 0.49 | 0.02 to 0.17, 0.50 to 1.00, 0.30 to 0.54 |
| Normal behaviour fitted on the farm's other turbines | 0.50 and 0.55 | 0.10, 0.69 and 0.75, 0.56 and 0.62 |
| The benchmark's score at 2 % | departures 0 to 0.47; normal behaviour 0.52 and 0.57 | |

The named pair differed by 0.000 (chance 1.0). No verdict passed, so the check without sibling
faults' hours did not run.

**Why the areas lie below a half** (`data/report/l62c/posthoc_coverage.py`, `pilot_gaps.py`).

- The detectors read whole hours of normal operation only. A fault's event held 55 % such hours
  on average, a quiet one 93 %.
- In farm A five of the six read faults hold no row of normal operation in their event, by
  the score files' row masks, so no hour a detector could score. The
  farm's status was derived from its failure logs; the publisher's guidance for the benchmark
  (`docs/care2compare_faq.rst` in its code) is that there the labels "should mainly be used for
  filtering training data. For prediction-time evaluation, they should largely be ignored."
  All five events no detector could read were these faults, and the rule ranked them lowest.
- The statistic set an event with gaps beside whole blocks of its year. The largest of fewer
  medians is smaller, whatever a detector saw: the share of an event's hours that were scored
  ranks the faults at 0.15 by itself.
- The fitted years show it with no event read. Placebo events with the true events' gaps rank
  at 0.33 to 0.39 by the first statistic, 2.2 to 3.6 spreads of shuffled labels below a half.

**Seen after the reading, on its labels** (`posthoc_read_only.py`). Among the 46 excerpts a
detector could read, the first statistic gave 0.35 to 0.63. The median of an event's running
medians instead of their largest gave the departures 0.46 to 0.68, normal behaviour 0.68 and
0.70, and the model fitted on the farm's other turbines 0.76 and 0.77; the upper quartile
0.41 to 0.69. These were chosen among after the labels were read and confirm nothing.

**Conclusions.**

- The first reading is void as a reading of the detectors: its masks and its statistic tied an
  event's score to how much of it was in normal operation.
- The fault is the instrument's and is repaired at its source; the reading is repeated below.
- The status alone ranks the faults at 0.77: in farm A by construction (0.98), since its status
  marks the lead-up; at 0.22 in B and 0.78 in C, where it is the operator's.

## 2026-11-23 — declared before the run: the corrected reading on the same read half

**Question.** As on 2026-11-22, by an instrument whose reading of an event does not hang on its
stops: do the departures, a model of normal behaviour, and that model fitted with none of the
turbine's own rows rank the excerpts with a fault above those without?

**What changes, and why.** Measured on the fitted years of the read turbines, with no score of
a scored window read (`data/report/l62c/fitside_stops.py`, `fitside_decay.py`, `pilot_gaps.py`,
`fitside_settled.py`).

| | First reading | Corrected | Why |
|---|---|---|---|
| Farm A's scored window | read by its status | every row read; the fitted year still by its status | the publisher's guidance; and the rows of status 3 and 4 there are a running turbine (without power in wind above 5 m/s 2 to 3 % of the time, as with status 0), where in farms B and C the rows not of normal operation are mostly a stopped one (93 to 99 % in B; in C 99 % for status 3, 60 % for 4, 40 % for 5) |
| Hours read | every scored hour | settled hours: the 24 before all scored, in the year and the event alike | 1 to 3 hours after a stop of six hours or more a score stands 1.1 to 2.6 times a settled hour's, 13 to 24 hours after 1.0 to 1.4, later 1.0; settled hours are 52 % of a year's |
| Blocks of the year | whole | read at the hours, from their start, where the event holds a running median; left out with fewer than half of them | an event with gaps is set beside blocks with the same gaps |
| What is compared | the largest running median | their median, the event's level | a fault that grows over days lifts the level through its lead-up; seen to rank higher after the first reading |
| An event a detector cannot read | ranked lowest | left out, counted | an event with no 12 hours running of which 9 are settled, or whose year holds no block to set beside it, gives an early detector nothing to judge its turbine by, and such events are mostly faults. An excerpt leaves a family's ranking when any of its detectors cannot read it, so the verdicts may rank different excerpts |
| Verdicts | departures; normal behaviour | those and normal behaviour fitted on the farm's other read turbines | a turbine with no history is the product's question; made a verdict after it was seen to rank highest |
| Answers with no model | the share of an hour's rows not of normal operation | that, and the share of an event's rows not read; both in farms B and C, where the status says what the turbine did | in farm A the status is the label |

Everything else is as declared on 2026-11-22: data, held turbines, whole hours, detectors,
measure, shuffles, the excerpt left out of rankings, the benchmark's score, which in farm A
counts every scored row.

The checks below read six of the sixteen detectors of the verdicts: three departures, both of
normal behaviour, one of the farm's model. The last row counts the scored windows' settled hours
and reads no label.

| Check on the fitted years | Limit, written before | Read |
|---|---|---|
| Placebo events with the true events' gaps, read through them, before the settled rule and with an unreadable placebo ranked lowest: area | within two spreads of shuffled labels of a half | level 0.44 to 0.50, peak 0.44 to 0.52; all within, the level below a half in all six |
| Placebo events with the gaps the year has, settled hours, on the 27 excerpts whose every placement was read: area | the same | 0.47 to 0.56; all within (−0.8 to +1.7 spreads) |
| That placebo's statistic: rank correlation with the block's share not settled | within ±0.10 | −0.04 to +0.04 for the departures and the farm's model; normal behaviour +0.10 and +0.13, one outside |
| A year's blocks: rank correlation of the level with the share not settled | within ±0.10 | departures −0.06 to +0.02; normal behaviour and the farm's model +0.12 to +0.14, outside |
| True events with a settled span | | farm B 8 of 8, farm C 27 of 30 |

**Conditions.** Commit: the one that adds this section; the instrument at `c08aab6a`. Mac
(M1 Pro), CPU; validation numbers. Farms B
and C keep the first run's score files, which the correction does not touch: one excerpt of
farm B scored again equals its file to the bit. Farm A's 13 excerpts are scored anew
(`data/report/l62c/rerun.sh`), then `care_detection_reading.py read` with two named pairs:
normal behaviour's mean residual against the departures' mean over channels of the hour's
readings beside the 23 hours before, and the farm's model against the excerpt's own, both by
the mean residual.

**Rules.** Three verdicts, each a family's best against chance; the smallest chance is held to
0.83 %, the next to 1.25 %, the largest to 2.5 %, and a failure stops the verdicts ranked after
it (Holm, one-sided; `confirmed` in `verdicts.csv`). A pass is a hypothesis for the held
turbines, since the level was chosen on these labels; a failure closes nothing.

Two checks stand beside a pass, by point values of the reading's tables:

- It is read as faults seen early only if its best detector's area in farms B and C
  (`operators_status` in `verdicts.csv`) exceeds the areas there of both answers with no model
  (`operators_status` of `availability` and `event_unread_share` in `areas.csv`).
- It is read as the events' length if its best detector's area by the last seven days
  (`last_week`) is below 0.70 for a family of two or 0.75 for the twelve.

Also beside every verdict: its best detector's areas with every scored hour read, by the events'
peaks, with the unreadable events ranked lowest, and with excerpt 87 ranked. Should a verdict
pass, its family is read again with the hours of each fitted year that hold a row of a sibling
excerpt's fault lead-up left out of the year's blocks; that script is written after the reading.

A row below follows only from a pass that clears both checks; otherwise the pass is reported and
nothing follows. The rows add.

| Outcome | What follows |
|---|---|
| The farm's model passes | a model that never read the turbine ranks its faults; it is the bar a model of new systems is read against on the held turbines |
| Normal behaviour passes | a system driven by its operating conditions is read through the residuals of a model of normal behaviour |
| The departures pass | the telemetry's detectors carry to a second kind of system |
| None passes | unresolved; detection for new systems stays on the satellites |

**Seen before this declaration.** Everything listed on 2026-11-22; the whole first reading;
the areas quoted above under the median, the upper quartile and the largest median on 46
excerpts, with each detector's own chance (the farm's model's below 0.005) and the areas in
farms B and C; the share of each event's hours that were scored, by label and farm; and, from
the trial, the count of hours scored in two of farm A's excerpts. The level and the third verdict
were chosen with those in view.

**Predictions.** From what was seen after the first reading, by another statistic on 46
excerpts, so wide.

| | Predicted | Source |
|---|---|---|
| Departures, best of twelve | 0.45 to 0.70; does not pass | 0.46 to 0.68 after the first reading |
| Normal behaviour, best of two | 0.55 to 0.75; unresolved | 0.68 and 0.70 |
| The farm's model, best of two | 0.60 to 0.80; unresolved, or passes | 0.76 and 0.77 |
| The answers with no model, farms B and C | 0.55 to 0.75 | the first reading: 0.22 and 0.78 by the status; the share of an event's hours not scored ranked the faults at 0.85 over all farms |

**Power** (`care_detection_reading.py power`, the layout of 51 excerpts; bars from 20,000 draws,
powers from 2,000). A family of two must reach 0.73, 0.72 and 0.69 to 0.70 at the three levels, a family
of twelve 0.76 to 0.78, 0.75 to 0.77 and 0.73 to 0.75. At the strictest level a true area of 0.75
passes with power 0.61 to 0.78 for two detectors and 0.38 to 0.87 for twelve; at 0.80, 0.84 to
0.93 and 0.62 to 0.98. With no skill the best of two stands at about 0.53 and the best of twelve
at 0.57 to 0.61 (`fitside_decay.py`). Events left out lower the power below these.

**Trial.** The exact commands ran on two excerpts of farm A and one of farm B
(`data/report/l62c/trial_corrected.sh`). Farm B's files equal the first run's to the bit; the
departures' fitted years of farm A's two are unchanged, and the hours scored in the scored window of its excerpt with a
fault rose from 0 to 381 of 385. The reading ran over those and the first run's files of farms B
and C with labels shuffled inside each farm, wrote no excerpt's statistic and printed only the
sizes of its tables; its files were deleted unopened.

**Limitations (declared).** Those of 2026-11-22, and:

- The statistic and the third verdict were chosen after the labels were read.
- Over the fitted years a block's level under a model of normal behaviour follows its share of
  unsettled hours at +0.12 to +0.14 beyond the day after a gap: stretches with many stops read
  rougher. That cannot be told from a fault's own trace; the answers with no model stand beside.
- In farm A no answer with no model exists: its status is the label.
- Events left out for want of a settled span are mostly faults; what a detector does there is
  not read.

## 2026-11-23 — measured: the corrected reading

**Question.** As declared above: by the corrected instrument, do the departures, a model of
normal behaviour, and that model fitted with none of the turbine's own rows rank the excerpts
with a fault above those without?

**Conditions.** Declaration `a779180f`, instrument `dcd38225` and `c08aab6a`; Mac (M1 Pro), CPU;
validation numbers, the statistic chosen on these labels. Farm A's 13 excerpts scored anew
(`data/report/l62c/rerun.sh`); the 78 score files of farms B and C are the first run's, equal to
the byte. Read once (`read.sh data/report/l62c/run2`). Every detector read 48 of the 51 ranked
excerpts; three faults of farm C left the ranking, their turbines out of normal operation for
78 to 87 % of the event.

| Verdict | Best detector | Area | Approximate interval | Chance | Held to | |
|---|---|---|---|---|---|---|
| The farm's model, two | mean residual | 0.731 | 0.56 to 0.87 | 0.0084 | 0.0083 | not confirmed |
| Normal behaviour, two | largest residual | 0.727 | 0.55 to 0.85 | 0.0097 | 0.0125 | not confirmed: the step before failed |
| Departures, twelve | largest over channels of the hour's readings, 6 hours | 0.680 | 0.46 to 0.86 | 0.179 | 0.025 | not confirmed |

| The best detector beside | Farms B and C | Every hour | Peak | Last week | Unreadable lowest | With excerpt 87 | Follows the length |
|---|---|---|---|---|---|---|---|
| The farm's model | 0.755 | 0.723 | 0.733 | 0.706 | 0.606 | 0.723 | +0.25 |
| Normal behaviour | 0.789 | 0.633 | 0.686 | 0.677 | 0.603 | 0.727 | +0.52 |
| Departures | 0.672 | 0.677 | 0.536 | 0.606 | 0.569 | 0.685 | −0.05 |

| With no model | Area | Farms B and C | In A, B, C |
|---|---|---|---|
| The share of an event's rows not read | 0.798 | 0.850 | 0.50, 0.63, 0.87 |
| The share of an hour's rows not of normal operation, by its level | 0.647 | 0.600 | 0.92, 0.50, 0.61 |
| The event's length | 0.574 | 0.623 | 0.30, 0.75, 0.61 |

Beside:

- Per farm the farm's model reads 0.62, 0.63 and 0.77, normal behaviour 0.44, 0.69 and 0.80: the
  area is farm C's, 11 faults and 16 quiet excerpts.
- The twelve departures read 0.45 to 0.68 each; over the temperatures alone their best of six
  reads 0.65, scaled on a turbine's first 7, 30 and 90 days 0.60, 0.63 and 0.67.
- Normal behaviour's mean residual against the departures' named detector: +0.145 (chance
  0.24). The farm's model against the excerpt's own: +0.013 (chance 0.89).
- The benchmark's score at an alarm of 2 %: the farm's model 0.57 and 0.58 (8 faults found of
  24, 1 and 3 quiet excerpts falsely), normal behaviour 0.54 and 0.58, the departures 0 to 0.48
  (at most 5 found; the detector that ranks best finds none). The largest over every detector
  and alarm is 0.60. A coin scores 0.5 and the authors' autoencoder 0.66 over all 95 excerpts.

**Checked after the reading.**

| | Read |
|---|---|
| The chances over 2,000,000 shuffles (`posthoc2_shuffles.py`) | the farm's model 0.0094, normal behaviour 0.0098, departures 0.171, each ±0.0001 or less: the 0.0084 of the declared 10,000 lay on the low side of its own error, and the verdict fails clear of the level |
| Sibling faults' hours left out of the fitted years (`sibling_faults.py`; 6 of 24 faults and 9 of 27 quiet excerpts hold such hours) | the farm's model 0.735, normal behaviour 0.727, departures 0.680: unchanged to 0.005 |
| The inputs | 52 and 52 score files; the areas counted again from `excerpts.csv` by pairs, with none of the reading's code, agree to four places |

**Seen after the reading, on its labels** (`posthoc2_stops.py`). Among the events with at most
a tenth of their rows not read, 17 faults and 25 quiet, the four model detectors read 0.73 to
0.75 and the status by its level 0.61. The sum of a detector's rank and the rank of the share
not read reads 0.78 to 0.83, where that share alone reads 0.76 on the same excerpts.

**Conclusions.**

- No verdict is confirmed at the registered level. Both models of normal behaviour rank the
  faults at 0.73 with a chance of 0.009 to 0.010. Three verdicts hold the smallest chance to
  0.0083; the two verdicts first declared would have held normal behaviour's to 0.0125.
- A model that never read the turbine ranks its faults as the model fitted on its own year
  does. A year of the turbine's history adds nothing here to the farm's.
- The telemetry's departures, unchanged, do not rank the faults: 0.68 is where the best of
  twelve stands by chance one time in six. Slower histories, and departures of a model's
  residuals, were not read.
- Stops say more than any detector. The share of an event's rows not read ranks the faults at
  0.85 in farms B and C, above every best detector there, so by the declared check even a pass
  would not have been read as faults seen early.
- Part of the models' area is the events' length: their statistic follows it at +0.25 to +0.52,
  and by the last seven days alone they read 0.71 and 0.68.

**What follows.** The declared row for no pass kept detection for new systems on the
satellites. With two families a hair from their level, the faults of turbines stay a task for
the model of new systems instead (decided 2026-11-23): on the held turbines it is read against
the farm's model and the share of an event's rows not read, by this instrument.

**Limitations.**

- Nothing here is confirmed until the held turbines are read.
- The area is farm C's. Farm A's six faults and seven quiet excerpts read 0.36 to 0.62 over the four model detectors, farm
  B's four and four 0.63 to 0.69.
- What a detector reads apart from stops was looked at only after the labels.

## 2026-12-19 — declared before the run: how a value summary without spread is floored, read on the same read half

**Question.** The departures floor a value summary without spread over the fitted hours at a
tenth of the typical spread of every channel's values. On these turbines up to 12 % of value
summaries lack spread, and their departures then move with how the other channels are scaled:
scored by the standard score in place of the robust one, farm C's top 1 % of fitted hours keeps
0.03 to 0.42 of its hours. Floored from the channel's own readings, do the departures still rank
the faults as they did?

**Conditions.**

| | |
| --- | --- |
| Instrument | `scripts/care_detection_reading.py read` as `36134d852` holds it, unchanged; the twelve departures' scores of the reading above (`data/report/l62c/run2`), today's rule, which this commit scores to the same bits (two excerpts checked) |
| Candidates | scored by `data/report/l50/care/scores.py` (sha256 `1f7451e8…`) with the rules of `data/report/l50/blind/care_options.py` (sha256 `a7786ae1…`), added to each excerpt's score file as the families `channel_local_steps` and `channel_local_borrow`; the behaviour files linked unchanged |
| Steps | a value summary without spread takes a tenth of the median spread of its own channel's values that have one; where none has, the smallest step between two readings the channel took (its least, largest and last); a channel that took one reading departs nothing in its values |
| Borrow | as steps, but a channel that took one reading borrows today's typical spread |
| Data | the 51 ranked excerpts of the 19 read turbines; the 17 turbines held unread are refused by the module and stay unread |
| Commands | `scores.py --out DIR --jobs 4`; `care_detection_reading.py read --scores DIR --out DIR/read --pair channel_local/max-bins-6h channel_local_steps/max-bins-6h --pair channel_local_steps/max-bins-6h channel_local_borrow/max-bins-6h` |
| Tried first | three excerpts, the reading run with the labels shuffled inside each farm, printing only the tables' sizes |
| Already seen | today's rule on these labels (above); both candidates on 15 of these excerpts' fitted hours, no label: against today's, farm C's top 1 % of fitted hours keeps 0.00 to 0.05 |

**The rule.** It decides how the package floors a value summary without spread before the next
detector is read on the turbines held unread.

| What is read | Then |
| --- | --- |
| Steps' family best more than 0.10 below today's (0.680) and the named pair favours today's with chance under 0.05 | steps is not taken; the cause is found before any change |
| Borrow's family best more than 0.10 above steps' and the named pair favours borrow with chance under 0.05 | borrow is taken, and a detector of a constant channel's change is queued |
| Anything else | steps is taken |

**Power.** On 48 excerpts each departure reads within an approximate interval of about ±0.18.
This reading rules out a large loss only. A smaller difference cannot be seen, and then the floor
is chosen for not depending on how other channels are scaled, which the fitted hours show.

**Beside.** Each candidate arm's area against today's same arm, per farm, and the benchmark's
score at the declared alarms.

**What it changes.** The package's floor of a value summary without spread, and with it the
departures that the next detector on the held turbines is compared with.

**Limitations.** These labels were read before, so the numbers are validation numbers. The
families fitted on a turbine's first days keep today's rule. The steps rule was shaped on the
fitted hours of 15 of these excerpts, without labels.

## 2026-12-20 — measured: a value summary without spread floored from its channel's own readings

**Question.** As declared above: floored from the channel's own readings, do the departures still
rank the faults as they did?

**Conditions.**

| | |
| --- | --- |
| Code | `4d8fa8d9b`; the reading's instrument unchanged since `36134d852` |
| Machine | Mac (M1 Pro), CPU, four processes: scoring 3 h 50 min, reading 132 s |
| Data | 52 excerpts of the 19 read turbines, 51 ranked; every departure read 48, the same three faults of farm C left out as before |
| Commands | as declared, with `--root data/raw/care/CARE_To_Compare` |
| Checks | today's rule read 0.6795, the earlier reading's figure. Every area of the 36 arms, overall and per farm, was recomputed from `excerpts.csv` by separate code and is equal. The pair's chance over all 2¹⁹ swaps of the 19 turbines is 0.469. The declaration's 0.03 to 0.42 are farm C's medians over the fitted year and over 30 days; the ranges are 0.00 to 0.26 and 0.00 to 1.00 |

**The declared reading.**

| Family | Best detector | Area | Chance, labels shuffled |
| --- | --- | --- | --- |
| Today's rule | `max-bins-6h` | 0.680 | 0.18 |
| Steps | `max-bins-6h` | 0.727 | 0.052 |
| Borrow | `max-bins-6h` | 0.727 | 0.052 |

| Pair | Difference | Chance |
| --- | --- | --- |
| Today's rule less steps, `max-bins-6h` | −0.047 | 0.48 |
| Steps less borrow, `max-bins-6h` | 0.000 | 1.0 |

Steps' best is not below today's, and borrow's is not above steps'. **Steps is taken.**

Borrow and steps score every hour of every excerpt to the same bits, 624 series of 624. The two
differ only for a channel that took one reading over the fitted year. Farm C holds one to six
such channels in 29 of its 30 excerpts, and none of them takes another reading afterwards, so
both floors leave them departing nothing. Farms A and B hold none.

**Beside.**

| Arm | Today's rule | Steps | Follows the unread share, today's | Steps' |
| --- | --- | --- | --- | --- |
| `max-bins-6h` | 0.680 | 0.727 | −0.07 | +0.09 |
| `max-bins-24h` | 0.618 | 0.686 | +0.17 | +0.34 |
| `max-bins-72h` | 0.577 | 0.543 | +0.04 | +0.17 |
| `max-window-6h` | 0.643 | 0.684 | −0.05 | +0.23 |
| `max-window-24h` | 0.449 | 0.615 | +0.05 | +0.30 |
| `max-window-72h` | 0.560 | 0.521 | −0.07 | +0.09 |
| `mean-bins-6h` | 0.645 | 0.684 | −0.07 | +0.07 |
| `mean-bins-24h` | 0.573 | 0.654 | +0.07 | +0.16 |
| `mean-bins-72h` | 0.632 | 0.568 | +0.03 | +0.20 |
| `mean-window-6h` | 0.660 | 0.645 | −0.04 | +0.14 |
| `mean-window-24h` | 0.449 | 0.590 | +0.20 | +0.29 |
| `mean-window-72h` | 0.620 | 0.556 | +0.12 | +0.12 |

| `max-bins-6h` | Farm A | Farm B | Farm C | Farms B and C | Every hour | Peak | Last week | Unreadable lowest | With excerpt 87 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Today's rule | 0.714 | 0.625 | 0.676 | 0.672 | 0.677 | 0.536 | 0.606 | 0.569 | 0.685 |
| Steps | 0.571 | 0.625 | 0.773 | 0.760 | 0.614 | 0.502 | 0.596 | 0.603 | 0.731 |

| Benchmark's score, best of the family | 0.5 % | 1 % | 2 % | 5 % | 10 % |
| --- | --- | --- | --- | --- | --- |
| Today's rule | 0.441 | 0.467 | 0.484 | 0.541 | 0.550 |
| Steps | 0.457 | 0.479 | 0.490 | 0.523 | 0.540 |
| Normal behaviour, the farm's model | 0.539 | 0.558 | 0.575 | 0.597 | 0.584 |

Each area recomputed from `excerpts.csv` reproduces the reading. The unread-share correlations
match to within the four decimals that file rounds the share to.

**Conclusions.**

- Steps is taken. It ranks the faults no worse overall. The named pair cannot tell the two
  rules apart (chance 0.469 over every swap), and the declaration rules out a large loss only.
- The overall gain is farm C's, where value summaries lack spread (12 arms' mean +0.059). Farm A
  falls on 10 arms of 12 (mean −0.075) and farm B stays (−0.005). Farm A's grid frequency rests
  at 50.0 Hz in 98.4 to 98.6 % of its readings and moves in steps of 0.1 Hz. Under the rule
  before each step departed about 80 floors and carried the hour's largest departure in 8 to 9 %
  of hours, none of the top 1 %; steps floors it at the step. Fault events hold such a step in 12 % of their hours, quiet ones in 10 %.
- Steps reads higher on the 6- and 24-hour arms and lower on the 72-hour arms (7 of 12 up, mean
  +0.031). Beside the farms it reads lower by every hour (−0.064), by peak (−0.034) and by last
  week (−0.009); no view moves by more than 0.10. The benchmark's score does not separate the
  rules, and both stay below normal behaviour at every alarm.
- Under steps every arm follows the share of an event's rows not read more closely (12 of 12).
  With the unreadable events ranked lowest steps still reads 0.603 against 0.569.
- No channel of one reading over the fitted year moves later, so this reading cannot see how
  such a channel should depart. Fitted on a turbine's first 7, 30 or 90 days, 180 of 279, 116 of
  217 and 70 of 171 such channels take another reading later. Under steps their values depart
  nothing in the families fitted on those days.

**Limitations.** These labels were read before, so the numbers are validation numbers. Steps was
shaped on the fitted hours of 15 of these excerpts, without labels. The families fitted on a
turbine's first days were not scored again. On 48 excerpts a difference smaller than about 0.18
cannot be seen.

## 2026-12-22 — declared before the run: a published forecaster's residuals as a detector, piloted on the read half

**Question.** Used as a model of normal behaviour, does a published forecaster (Chronos-2,
zero-shot) give residuals that rank the read half's faults as the farm's trees do, and if not,
is its forecast error the reason? The answer decides whether the reading on the turbines held
unread needs the forecaster fine-tuned on these farms. Which of the turbine's own hours it reads
is chosen first, on rises laid into fitted years that hold no fault. The pilot carries no claim.

**Conditions.**

| | |
| --- | --- |
| Instrument | `scripts/care_detection_reading.py read`, unchanged since `36134d852` |
| Forecaster | Chronos-2 2.3.2 (`amazon/chronos-2`), zero-shot, its median, fp32 on the Mac's accelerator (`scripts/care_chronos2_answers.py`). Each hour is a call whose horizon ends at the hour: the model reads a horizon's known conditions both ways in time |
| What it reads | Every row's hourly means, whatever the status; the operating conditions as covariates over the context and, known, through the hour. Scored are the whole hours of normal operation, as for the trees. A temperature needs 24 of its 47 hours known; farm C's 74 go in three chunks with every condition |
| Variants | `hour`: hours h−47 to h−1 (the fleet's form); `day`, `week`: h−71 to h−25 and h−215 to h−169, the conditions known from then on |
| Stops | A forecaster handed a stop answers the hours after it worse: on three excerpts' fitted hours `day` scores 1.6 to 2.3 times its later level 25 to 71 hours after a stop in farm B and 1.1 to 1.4 in farm C, the trees 0.9 to 1.1; after idling as much; in farm A neither. An hour whose input, context and horizon, holds a stop is therefore not scored and enters no scale, history or error. A stop is six hours of the rotor under a tenth of its fitted hours' 99th percentile, or unrecorded: known from the forecaster's own input in every farm |
| Trees | `scripts/care_normal_behaviour_scores.py --answers`: the run read on 2026-11-23, reproduced to the bit on all 52 excerpts |
| Departures | `scripts/care_departure_scores.py` under today's floor: each excerpt's twelve `channel_local` statistics equal those read on 2026-12-20 |
| Data | the 52 excerpts of the 19 read turbines, 51 ranked; the module refuses the 17 held unread |

**The known truth, which chooses the variant.**

| | |
| --- | --- |
| Excerpts | six labelled without a fault, no hour of a sibling's fault in the fitted year, two a farm in the seeded order (A-14, A-25, B-83, B-86, C-58, C-93); the labels only choose them |
| Left in | a variant that reads half the hours of the fitted years the trees read. `hour` reads 0.60, `day` 0.50 and `week` 0.21, so `week` is not answered. The level first set, 0.9, left none in |
| Rise | linear over 7, 15 or 30 days (the benchmark's lead-ups run 2 to 66), in one temperature at a time, two an excerpt, laid into what is read and scored. It ends 30 days or more before the fitted year does, whole weeks back, where `day` reads the most of the 30-day rise (0.26 to 0.81 of its hours), 180 days of reference kept. Sizes a/2, a and 2a robust deviations of the farm's trees' residual, a the smallest of 1 to 32 by doubling that lifts the trees by 0.25: a = 2, medians 1.4, 2.8 and 5.7 °C |
| Statistic | the reading's own on the risen temperature's residual, in the deviations of the hours before the rise, against their blocks; a lift is it less the same span's without the rise |
| Calibrated | on the trees alone: lifts 0.12, 0.44 and 0.51; without a rise they read 0.48. Over every temperature the largest lifts 0.34 and the mean 0.23 only at 16 deviations, one rise fading among 24 to 74, so those forms stand beside |
| Tried first | every variant on B-86, the checks alone printed, among them the share of a rise each kept (0.03, 0.22, 0.73); `hour` and `day` on A-14 and C-58 for the stops; the reading with the farm's trees in the forecaster's place, labels shuffled; the path from plan to choice on a synthetic excerpt, in the tests. Set after them: the stops' hours, the level of hours read, where a rise ends, the choice on common cells, the deciding pair and P7b |

| Checks | If one fails |
| --- | --- |
| P1 the trees keep the whole rise; P3 their spans without a rise read 0.25 to 0.75 on average, at most a fifth at 1.0; P4 their lift rises with the size, the middle size's at least 0.2; P6 at least 95 % of the errors finite | the test is void: the cause is found, the test run again, nothing that chooses written |
| P2 a variant reads half the trees' hours of the spans and gives half the rises a statistic; P3 as the trees'; P5 it keeps −0.2 to 1.2 of a rise on average | the variant leaves the choice, named |

**The rule of choice.** Both variants are set beside one another on the cells, hour by
temperature, that they and the trees all answer off the stops `day`'s input holds, and on the
rises all three give a statistic. `hour` is chosen unless `day`'s mean lift by excerpt leads it by
0.05 or more and leads in five of the six excerpts; an excerpt where either gives none counts
against `day`. Neither left in: the pilot stops. Each variant's lifts on its own hours, the trees' on
the same, the share of a rise kept and a stop's echo left are reported.

**The pilot reading.**

| | |
| --- | --- |
| Families added | `chronos2_<W>/{max,mean}`, as the trees' family, and `trees_fleet_as_read/{max,mean}`, the farm's trees beside it: both scored on the cells, hour by temperature, that both answer off the stops; `chronos2_<W>_departures` and `_daily` (each residual against its own 5, 23 or 71 hours before; each day's mean residual, of 18 hours or more, against the 7, 14 or 28 days before); the same of the farm's trees' residuals (`trees_fleet_*`); `channel_local_temperatures` |
| Deciding pair | `chronos2_<W>/mean` against `trees_fleet_as_read/mean`: the same cells, so they differ in their residuals alone. An area on fewer hours is no area on every hour: a fault's event is longer, the statistic rises with an event's length, and on placebo events of the events' lengths the farm's trees read 0.61 on every hour and 0.76 on the hours `hour` reads (0.56 and 0.60 at one length) |
| Beside | `chronos2_<W>/mean` against `normal_behaviour_fleet/mean` (0.731 [0.561; 0.870] on every hour) and `normal_behaviour/max`; `chronos2_<W>_departures/max-window-6h` against `trees_fleet_departures/max-window-6h` and `channel_local_temperatures/max-window-6h`; the share of the event not read, 0.798; the hours read beside the trees'; an excerpt left out, named with its label |
| Error | per temperature, the mean absolute error about each model's median (a constant offset scores nothing) over the fitted hours read that every model answers, no sibling's fault hours. The forecaster's over the farm's trees': geometric means over temperatures, excerpts and turbines, a 95 % interval over turbines drawn within each farm. Worse: above 1.10, the interval above 1; better: below 0.90, the interval below 1; else comparable |
| Before reading | P7b, on five placebo events of each ranked excerpt's event length in its fitted year, none over a sibling's fault: the statistic of `chronos2_<W>/mean` and `chronos2_<W>_departures/max-window-6h` follows the share of their rows the instrument does not read at no more than 0.2 by rank (the trees and the departures: 0.07 or less), and the deciding pair differs by no more than chance (0.05, the turbines' detectors swapped). A failure stops the reading until its cause is found |

**What it changes.** "Below" and "above" are the deciding pair's difference beyond 0.10 with
chance under 0.05; "stops" is `chronos2_<W>/mean` following the share not read by 0.1 more than
`trees_fleet_as_read/mean` does.

| Deciding pair | Error over the trees' | Then |
| --- | --- | --- |
| below | worse | the forecaster is fine-tuned before the held-out reading: first the fleet's adapters on these farms, inference only; adapters fitted on the 19 read turbines only if those do not close the error |
| below | comparable or better | the error is not the cause: no fine-tuning; the held-out reading goes without the forecaster or in another form |
| neither, or above with stops | worse | the held-out reading declares the zero-shot forecaster, fine-tuning beside it if its cost is taken |
| neither, or above with stops | comparable or better | the held-out reading declares the zero-shot forecaster, no fine-tuning |
| above, no stops | any | the zero-shot forecaster is declared, no fine-tuning |

The residuals' departures join the held-out reading unless below `channel_local_temperatures`.

**Prediction.** On the hours read of 336 fitted hours of one excerpt `hour` misses 0.34 of what
the farm's trees miss and `day` 1.20: better if `hour` is chosen, worse if `day`. The deciding
pair: neither below nor above. Which variant is chosen is not predicted.

**Power.** On 48 excerpts an area reads within about ±0.18; below or above needs a large gap. No
least gain is registered, so nothing read closes a direction.

**Limitations.** These labels were read before: every number is a validation number. The rises
are linear, in one temperature; the choice reads one temperature, the pair the mean over all. The
stop's echo was measured on three excerpts and its level, a tenth, set from them. A turbine out
of normal operation with its rotor turning is no stop. Whether the forecaster's pretraining held
this benchmark is not known.

## 2026-12-23 — measured: the known-truth test chooses `hour`, but neither variant detects a slow rise

**Question.** The declaration of 2026-12-22 adds slow temperature rises to fitted years without
a fault. Which variant of the forecaster detects them?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `bda21860b`, clean tree; M1 Pro, MPS, fp32. All numbers are validation numbers |
| Forecaster | Chronos-2 2.3.2 (`amazon/chronos-2`), zero-shot, batch 32 |
| Variants | `hour` receives the temperature up to the previous hour, `day` up to 25 hours earlier. The declaration excluded `week`, which would score 0.21 of the hours |
| Tree model | Trees fitted on the farm's other turbines (`normal_behaviour_fleet`). They never receive a temperature |
| Rises | As declared: six excerpts, two temperatures each, 108 rises of 7, 15 or 30 days and of 1, 2 or 4 robust deviations of the tree model's residual |
| Commands, at that commit | `scripts/care_chronos2_answers.py ramps --variant hour` (30 minutes), the same with `--variant day` (34 minutes), then `scripts/care_known_truth.py read --commit bda21860b` |

**Results.** All checks passed. The declared rule chose `hour`: `day` leads it in five of the
six excerpts, but by 0.036 on average, below the declared margin of 0.05.

The detection statistic is the reading's: one minus the share of the year's blocks, each as
long as the rise, whose level is at least as high as the level of the rise's hours. Chance is
0.5, and 1.0 means above every block. The lift is the statistic with a rise minus the statistic
of the same hours without it. The common cells are the hour-by-temperature cells that all three
detectors answer.

| | Tree model | `hour` | `day` |
| --- | --- | --- | --- |
| Statistic without a rise, common cells | 0.452 | 0.395 | 0.477 |
| Lift, common cells, all 108 rises | 0.346 | 0.007 | 0.043 |
| Lift by rise length: 7, 15, 30 days | 0.284, 0.370, 0.384 | −0.027, 0.032, 0.017 | 0.078, 0.069, −0.017 |
| Lift by rise size: 1, 2, 4 deviations | 0.214, 0.359, 0.465 | 0.005, 0.005, 0.012 | 0.005, 0.038, 0.086 |
| Share of the rise left in the residual: 7, 15, 30 days | 1, 1, 1 | 0.029, 0.016, 0.008 | 0.46, 0.21, 0.11 |
| Error relative to the tree model, 244 temperature channels (farms A, B, C) | 1 | 0.366 (0.58, 0.40, 0.31) | 1.436 (1.48, 1.62, 1.37) |
| Share of the tree model's hours that are scored, six excerpts | 1 | 0.60 | 0.51 |
| Score ratio after a stop (to later hours), minus the tree model's ratio | — | 0.02 | 0.09 |

The share of the rise left in the residual is the summed change of the residual over the
summed height of the rise, on the rise's hours.

**Conclusions.**

1. Neither variant detects the rise. The forecast of `hour` follows the rise, so its residual
   keeps 1 to 3 % of it. A forecast that copies the previous hour would keep 2/L of a rise
   that lasts L hours: 1.2 % of the 7-day rise. `day` keeps 11 to 46 % and lifts the statistic
   by 0.04.
2. A low error does not mean good detection. `hour` has a third of the tree model's error
   because it follows the temperature, and the fault with it. The declared decision table used
   the error ratio to decide on fine-tuning. The ratio cannot decide this. (The declaration
   predicted ratios of 0.34 and 1.20 for the pilot's error measure; on these hours they are
   0.37 and 1.44.)
3. The declared rule had a defect. It ranked the two variants and set no minimum lift. It
   chose a variant with a lift of 0.007 where the tree model reaches 0.346.
4. The pilot reading with `hour` is not run. Its most likely outcome was no difference from
   the tree model and a lower error. The declared table would then have admitted this
   forecaster to the reading on the held-out turbines. The next section declares an input
   without the temperature's recent hours and a minimum that it must pass.

**Limitations.**

- The rises are linear and affect one temperature. Step faults and faults in several
  temperatures are not tested.
- Whether an hour is scored depends on the rotor speed up to five hours later, because a stop
  counts only once it has lasted six hours. This is the same for every detector. It contradicts
  the declaration's statement that a stop is known from the forecaster's own input.
- The answer files record the hours file, the variant, the commit and the rises they answer.
  They do not record the model, the library version or the batch size; the command sets these.

## 2026-12-23 — declared before the run: a forecaster input without the temperature's recent hours

**Question.** If the forecaster does not receive the temperature's recent hours, does it detect
a slow rise? It must pass the lift thresholds that the test sets for the tree model, and beat a
ridge regression fitted on the same hours. The answer decides whether the pilot reads the
faults with this input or closes.

**Terms.** The detection statistic, the lift, the common cells and the tree model are those of
the section above.

| Term | Meaning |
| --- | --- |
| Form | What the forecaster receives. `hour` and `day` include the temperature's recent hours; `reference-<K>`, declared here, does not |
| Stretch | The K hours of a temperature that the forecaster receives as history |
| Year | In this test, the hours before an excerpt's longest rise begins. The hours of the rises stand for the hours after a fitted year |

**Conditions.** M1 Pro, MPS, fp32; Chronos-2 2.3.2 (`amazon/chronos-2`), zero-shot, batch 32;
the commit of this section, clean tree; validation numbers. Stage 0 runs `scripts/care_known_truth.py plan --skip 2
--per-farm 1 --reference-days 90`, then `scripts/care_chronos2_answers.py ramps` for each form
and `scripts/care_known_truth.py read --screen`. Stage 1 runs `ramps` and `read` on the rises of
2026-12-22.

**The form** `reference-<K>` (`scripts/care_chronos2_answers.py`).

| | |
| --- | --- |
| Call | One call per hour h, with a forecast horizon of one step |
| Temperatures | The scored temperatures over a stretch of K hours, then the 24 hours before h marked as missing; the library masks them and takes level and scale from the stretch. The hours between are not given |
| Conditions | Hourly means of all rows over the stretch and the 24 hours, and the known value in hour h |
| Segments | Hours that share one stretch. The hours after the year form one segment, 30 days here; the year is cut backwards from its end into segments of the same length |
| Position of the stretch | It ends one week before its segment starts, moved back by up to 23 hours to the hour of day at which the 24 missing hours start. This puts an hour inside the year and an hour after it at the same distance from their stretches |
| Answer rule | A temperature is answered if at least 84 hours of its stretch are scored, that is, whole hours of normal operation |
| Stops | An hour is not scored if its last 24 hours contain a stop. On the 52 excerpts this keeps 0.78 of the fitted hours that the tree model scores (`hour`: 0.67) |

A rise that starts where the year ends is in none of the inputs, so the residual keeps all of
it, as the tree model's does. A fault that grew before the stretch ended is treated as normal;
the early-rise report measures this.

**Controls**, scored on the common cells for comparison; a control cannot be chosen. The ridge
is also a candidate for the classical detector of the reading on the held-out turbines: its
lift and its early-rise share are reported next to the tree model's and decide nothing here.

| Control | Model |
| --- | --- |
| `ridge_<K>` | A ridge regression on the tree model's inputs, fitted on each segment's stretch: the cheapest model of what the form receives |
| `median_<K>` | The median of the stretch. It uses no conditions |
| `copy_1h` | The temperature of the previous hour. It follows a rise |

**Stage 0 chooses the stretch.**

| | |
| --- | --- |
| Excerpts | Three excerpts labelled without a fault, the next of each farm in the seeded order after the six: A-92, B-74, C-64. The labels only choose them |
| Rises | 90 days of year and 54 rises: 3 excerpts × 2 temperatures × 3 lengths × 3 sizes, the middle size calibrated on these excerpts at 2 deviations in a trial of `plan` |
| Forms | `reference-168`, `reference-720`, and `reference-168-unaligned`, whose stretch ends exactly one week before the segment |
| Reading | As in stage 1, with `read --screen`: layout checks are reported and do not stop the run, three excerpts being too few to judge a layout. The rule below is applied to `screen.csv` |
| Forms that advance | `reference-168` advances to stage 1. If the unaligned form leads it by 0.05 in mean lift per excerpt, every form advances unaligned instead. `reference-720` advances as well if it leads `reference-168` by 0.05 |

**Stage 1 reads the six excerpts.**

| Kind | Check | Rule |
| --- | --- | --- |
| Test, on the tree model | P1, P3, P4, P6 | As on 2026-12-22 |
| Layout | P2 | The form scores at least half the tree model's hours and yields a statistic for at least half the rises |
| Layout | P3 | Its statistic without a rise averages 0.25 to 0.75, and at most a fifth of the rises' spans reach 1.0 |
| Layout | P8 | On the common cells that average is within 0.5/√excerpts of the tree model's, 0.20 for six |
| Floor | F1 | The lift does not fall as the rise grows, the largest size is lifted more than the smallest, and the middle size by at least 0.2. These are the thresholds of P4, on the common cells, with equal lifts allowed |
| Floor | F2 | The form's mean lift per excerpt exceeds its ridge's by at least 0.05 on average, and in at least five of the six excerpts |

A failed test check voids the test. A failed layout check points to the layout, not the
forecaster: we fix the cause and rerun, and the script writes nothing that could influence the
choice. A form that fails the floor is not chosen. P5 of 2026-12-22, the share of a rise left in
the residual, is dropped: for this form it is 1 by construction.

Among the forms that pass the floor, the shorter stretch is chosen unless the longer leads it
by 0.05 on average and in at least five of the six excerpts. If no form passes, none is chosen.

The early rise is reported and is not part of the floor. Each temperature's 30-day rise of the
middle size is moved back so that it is half grown where the year ends. The reading reports,
for the tree model, each form and its ridge and median (refitted on the stretch that holds the
rise), the share of it left in the residual over the next 15 days and the statistic of those
days with and without it.

**What each outcome changes.**

| Outcome | Next step |
| --- | --- |
| Stage 0: no form's mean lift exceeds both its ridge's and its median's | Stage 1 is not run. We decide the next step before any further run; closing the pilot is the likely one |
| A layout check fails | Fix and rerun. No result |
| A form passes the floor | We propose a pilot reading with this form under a new declaration, with the deciding pair of 2026-12-22. The error is reported next to `copy_1h` and decides nothing |
| F1 passes, F2 fails | The forecaster adds nothing to a ridge on the same hours. The pilot closes; the reading on the held-out turbines has no zero-shot forecaster |
| F1 fails | The pilot closes: in the forms tested, the zero-shot forecaster is not a usable model of normal behaviour for slow faults. The reading on the held-out turbines uses the tree model. A forecaster is added only if it is fine-tuned on an input without the temperature's recent hours |

**Trials before this declaration.**

- Tests on a synthetic excerpt run the whole path to the choice: a stand-in model that follows
  a non-linear dependence on a condition is chosen, one that ignores the conditions is not.
  Another test moves every input value in turn; an hour's input changes only where the form
  allows.
- The bound of P8 was simulated on synthetic excerpts, six per draw. A stand-in that answers
  all hours alike exceeded 0.20 in 1 of 24 draws (0.10 in 8); one that answers the hours after
  the year half a deviation too low, in 23 of 24.
- With the forecaster on one excerpt, the answers were written and the checks read in trial
  mode: 0.10 to 0.11 ms per variate token, answers within 3e-5 °C between batch sizes.
- On 96 fitted hours of A-92 the mean absolute error over 24 temperatures was 12.0 °C for
  `reference-168`, 12.5 for the stretch median, 2.7 for the ridge, 4.4 for the tree model and
  2.2 for `hour`. A stretch of 2,048 hours gave 8.1 at nine times the cost and is not tested
  further. A stretch of 720 hours gave no answer while the rule required half the stretch to be
  scored, the turbine being in normal operation for 43 % of it: the rule became 84 hours.

**Prediction.** From those 96 hours: in stage 0 no form's mean lift exceeds its ridge's, so
stage 1 is not run. The form's error is 1.5 to 3.5 times the tree model's, and the ridge's is
below the form's in every excerpt. `copy_1h` has 0.4 to 0.6 of the tree model's error (0.49
measured on the six excerpts) and a lift below 0.05 (`hour`: 0.007).

**Limitations.**

- Stage 0 uses three excerpts and 90 days, so a 30-day rise is compared with three blocks. It
  selects forms or stops and supports no other claim.
- Six excerpts do not test the floor's margins for significance: the test screens a form and
  does not estimate how well it detects.
- A stretch of a week or a month covers part of one season. Longer stretches and a fine-tuned
  forecaster are not tested. The ridge and the median use the unaligned stretch.
- The rises are linear and affect one temperature. The early rise has one shape.

## 2026-12-25 — measured: without the temperature's recent hours the forecaster does not lead a ridge

**Question.** The declaration of 2026-12-23 gives the forecaster a stretch of a temperature's
earlier hours and withholds its recent ones. Does this form pass the floor: the lift thresholds
set for the tree model, and a lead over a ridge regression fitted on the same stretch?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `31c5c1849`, clean tree; M1 Pro, MPS, fp32. All numbers are validation numbers |
| Forecaster | Chronos-2 2.3.2 (`amazon/chronos-2`), zero-shot, batch 32 |
| Stage 0 | Excerpts A-92, B-74 and C-64, 54 rises. `scripts/care_chronos2_answers.py ramps` with `--variant reference-168` (7 minutes), `reference-720` (26 minutes) and `reference-168-unaligned` (9 minutes), then `scripts/care_known_truth.py read --screen --commit 31c5c1849` |
| Stage 1 | The six excerpts and 108 rises of 2026-12-22. `ramps --variant reference-168` (23 minutes) and `reference-720` (71 minutes), then `read --commit 31c5c1849` |

**Stage 0.** Mean lift per excerpt, from `screen.csv`:

| Form | Its lift | Its ridge | Its median | Tree model |
| --- | --- | --- | --- | --- |
| `reference-168` | 0.068 | 0.262 | −0.122 | 0.469 |
| `reference-720` | 0.226 | 0.137 | 0.033 | 0.469 |
| `reference-168-unaligned` | −0.141 | 0.262 | −0.122 | 0.469 |

`reference-720` exceeded its ridge and its median, so the stop rule did not apply.
`reference-168` and `reference-720` advanced; the unaligned form did not lead. The prediction
of a stop was wrong. The lift of `reference-720` came from one excerpt: 0.707 on C-64, 0.074 on
A-92 and −0.103 on B-74, where the statistic without a rise was already 1.0. Two layout checks
failed and, as declared, did not stop the run. Of the spans without a rise, 0.25 to 0.31 read
1.0 (at most 0.2). The statistic without a rise was 0.33 from the tree model's for
`reference-720` and 0.50 for the unaligned form (at most 0.29).

**Stage 1.** All test checks and all layout checks passed. No form passed the floor, and none
was chosen.

| | Tree model | `reference-168` | its ridge | its median | `reference-720` | its ridge | its median | `copy_1h` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lift, common cells, 90 rises | 0.354 | 0.150 | 0.166 | 0.156 | 0.214 | 0.264 | 0.200 | 0.007 |
| Lift at 1 deviation | 0.222 | 0.063 | 0.107 | 0.077 | 0.118 | 0.075 | 0.089 | 0.001 |
| Lift at 2 deviations | 0.384 | 0.149 | 0.156 | 0.153 | 0.218 | 0.263 | 0.166 | 0.011 |
| Lift at 4 deviations | 0.457 | 0.237 | 0.235 | 0.240 | 0.307 | 0.454 | 0.345 | 0.010 |
| Lift of the 7-day rises | 0.385 | 0.190 | 0.200 | 0.167 | 0.227 | 0.279 | 0.232 | 0.005 |
| Lift of the 15-day rises | 0.343 | 0.166 | 0.159 | 0.196 | 0.226 | 0.284 | 0.231 | 0.009 |
| Lift of the 30-day rises | 0.335 | 0.094 | 0.139 | 0.107 | 0.190 | 0.229 | 0.137 | 0.008 |
| Statistic without a rise, common cells | 0.525 | 0.701 | 0.552 | 0.606 | 0.563 | 0.386 | 0.437 | 0.497 |
| Error relative to the tree model, 145 temperatures | 1 | 1.89 | 1.05 | 2.46 | 1.46 | 0.88 | 2.30 | 0.52 |
| Early rise: share left in the residual | 1.00 | 0.74 | 0.83 | 0.80 | 0.82 | 0.99 | 0.98 | — |
| Early rise: lift of the next 15 days | 0.418 | 0.105 | 0.075 | 0.080 | 0.160 | 0.317 | 0.250 | — |

The error is the summed absolute error over the six excerpts' temperatures, divided by the
tree model's, both from `errors.csv`. The early rise is read on ten temperatures of five
excerpts. Of the other predictions, the errors of 1.89 and 1.46 lie in or just under the
predicted 1.5 to 3.5, the ridge's error is below the form's in every excerpt, and `copy_1h`
has 0.52 of the tree model's error and a lift of 0.007, as predicted.

| Floor | Rule | `reference-168` | `reference-720` |
| --- | --- | --- | --- |
| F1 | Largest size lifted more than the smallest, no fall between sizes | 0.174, passed | 0.188, passed |
| F1 | Middle size lifted by at least 0.2 | 0.149, failed | 0.218, passed |
| F2 | Mean lift per excerpt exceeds the ridge's by at least 0.05 | −0.016, failed | −0.050, failed |
| F2 | Excerpts in which it leads its ridge; five of the six are required, and five have a lift | 2, failed | 1, failed |

| Layout | `reference-168` | `reference-720` |
| --- | --- | --- |
| Share of the tree model's hours that are scored | 0.64 | 0.61 |
| Rises given a statistic | 90 of 108 | 108 of 108 |
| Statistic without a rise, own cells (0.25 to 0.75) | 0.70 | 0.57 |
| Spans without a rise that read 1.0 (at most 0.2) | 0.17 | 0.14 |
| Distance from the tree model's statistic without a rise (at most 0.20) | 0.18 | 0.04 |

**Conclusions.**

1. No form passes the floor. `reference-720` passes the lift thresholds and trails its ridge by
   0.050. `reference-168` misses the middle-size threshold and trails its ridge by 0.016.
2. Withholding the recent hours makes the forecaster respond to a rise: the lift is 0.15 to
   0.21, against 0.007 for `hour` and 0.354 for the tree model.
3. The forecaster's lift is close to that of its stretch's median: 0.150 against 0.156, and
   0.214 against 0.200. The conditions lower its error (1.89 against 2.46, 1.46 against 2.30)
   and add no lift that the test can show. A ridge on the same stretch has a lower error, and
   the forecaster shows no lead over it.
4. By the declared table the pilot closes, and the reading on the held-out turbines has no
   zero-shot forecaster and uses the tree model. This outcome is not carried out. The test
   does not resolve the form against its ridge (see the limitations), and the held-out
   turbines can be read once. The test is repaired first. The reference form and other models
   that receive no recent temperature are then read on it, before the detector of the
   held-out reading is set.
5. The ridge on a month of the turbine's own hours lifts the statistic by 0.264, three quarters
   of the tree model's lift, at 0.88 of its error. It keeps 0.99 of an early rise, and its lift
   there is 0.317 against 0.418. This is reported for the classical detector and decides
   nothing here.
6. Stage 0 misled on the longer stretch: a lead of 0.089 over the ridge on three excerpts
   became −0.050 on five of the six. Its declared limitation held.

**Limitations.**

- `reference-168` answers no rise of excerpt A-14: its stretch there has fewer than 84 scored
  hours. The common cells therefore cover five excerpts and 90 rises, and F2 counts five. On
  its own cells `reference-720` lifts A-14 by 0.119 and the tree model by 0.291.
- The test does not resolve gaps of this size. Over the ten temperatures the form's lift
  minus its ridge's is −0.016 [−0.25; +0.19] and −0.050 [−0.22; +0.14], and the tree model's
  minus that of `reference-720` is 0.14 [−0.01; +0.27]. These intervals were computed after
  the reading, outside the reading's script: each temperature's mean lift on the common
  cells of `known-truth.csv`, the temperatures drawn again 20,000 times, 95 %. The floor asks
  for a lead over the ridge, and none is shown.
- A lift cannot exceed one minus the statistic without a rise. Of the 90 rises, 18 lie in
  spans that `reference-168` reads at 1.0 without a rise (tree model: 9), so a detector whose
  spans happen to read high is lifted less.
- The limitations declared on 2026-12-23 hold, and so does that of the section measured
  that day: scoring an hour reads the rotor speed up to five hours later.

## 2026-12-26 — declared before the run: every month in its turn, and a tabular model in the tree model's seat

**Question.** Does a tabular foundation model, given the farm's other turbines as the tree model
is, detect an added slow rise at least half as well as the tree model, and better than a ridge
on the same rows? The answer decides whether it is read on the faults of the read half.

**Why the test changed.** The test of 2026-12-22 read one block after the year on six excerpts
and could not tell the forecaster's form from its ridge. Here every 30-day segment of every
fault-free year takes the rise in turn. No candidate was read with this test before this
section was committed. The forecaster without a temperature's recent hours is not read: its
lift was close to its stretch's median's, which a ridge leads below. It returns if the tabular
model passes, or as the baseline of a fine-tuning.

**Conditions.** The commit of this section, clean tree; M1 Pro, MPS, fp32; validation numbers.
`scripts/care_known_truth_turns.py plan`, `tables` and `read`; `scripts/care_tabular_answers.py
answer`. Built with PriorLabs-TabPFN. The reading is one command, which takes only answers that
say this commit, a clean tree and the input files read here.

**The test.**

| | |
| --- | --- |
| Excerpts | The 27 labelled without a fault, on the 18 read turbines (farms A, B, C: 3, 4, 11) |
| Calendar | One per farm, found by aligning the excerpts' wind speed (agreement of 0.8 or more over 1,000 shared hours or more). Farm C has two, which no lag aligns; 87 months in all |
| Segments | 30 days, cut on the farm's calendar, none earlier than 911 hours into the excerpt: 9 or 10 per excerpt, 267 in all |
| Rises | Linear, of 7, 15 and 30 days and of 1, 2 and 4 robust deviations of the tree model's residual, laid at each place they fit end to end inside the segment: four, two and one |
| Statistic | The reading's, of the rise's hours against the blocks of the year without the segment, every 12 hours |
| Lift | The statistic with the rise minus without it: the mean over places and sizes of each length, then over lengths |
| Temperatures | The 24 or 25 of the forecaster's first call that the tree model answers in 0.9 of the scored hours |
| Hours | None with a stop in the last 24 hours or with a fault in another excerpt of the turbine. A model, its control and the tree model are read on the hours all three answer |
| Lead | The mean over turbines of each turbine's mean over its occasions. Its interval draws the occasions again 10,000 times and adds the spread between turbines ([ADR-0087](../adr/0087-a-lead-on-a-few-units-is-held-to-their-spread-as-well-as-the-occasions.md)) |
| Occasions | The calendar's 30-day months; and, read a second time, half-years of up to six of them (20, of which 11 are whole) |

**Candidate and control.**

| | What it receives |
| --- | --- |
| `tabpfn-v2` | TabPFN v2's regressor (`tabpfn` 10.5.0), one estimator, its mean. As context, at most 10,000 fitted hours of the farm's other turbines, drawn by seed: the tree model's inputs and the temperature |
| `ridge_table` | A ridge on the same rows, written by the same command |

**Checks before a model is judged.**

| Check | Rule |
| --- | --- |
| Units | At least two turbines and two months |
| Coverage | On each farm, at least half the segments the tree model is read on alone |
| Statistic without a rise | On each farm and at each length, within 0.1 of its control's and of the tree model's |
| Share at the ceiling | The share of places that read 0.95 or more without a rise: the same rule |

A length that under half a farm's turns read stops nothing.

**Floor.**

| | Rule |
| --- | --- |
| F1 | The lift exceeds half the tree model's: lower edge above zero |
| F2 | The lift exceeds the control's: lower edge above zero |
| Level | One-sided 2.5 %, on the larger of the two p-values. The candidate is the only pair in the command, so the level is not divided |
| By months | Decides whether the candidate passes |
| By half-years | The same two claims. Decides how a pass is worded |
| Beside the tree model | A later claim of a lead over the tree model needs an interval beside it, by months, that does not lie wholly below zero |

**Why two readings.** Months drawn one by one are taken to be independent. They probably are
not: the tree model's lead over `ridge_table` has an error of 0.0142 by months and 0.0199 by
half-years. A pass costs one more reading on the read half, so the more powerful reading
decides it; the stricter one decides what is claimed.

**What the test resolves**, on models that are not candidates, read at `d25bdca97`:

| Lead | By months | By half-years |
| --- | --- | --- |
| `ridge_720` over the median of its stretch | 0.132 [0.103; 0.160] | 0.121 [0.084; 0.158] |
| `ridge_168` over the median of its stretch | 0.109 [0.083; 0.134] | 0.108 [0.080; 0.136] |
| The tree model over `ridge_table` | 0.061 [0.032; 0.091] | 0.067 [0.025; 0.109] |
| The tree model from its level over a 720-hour stretch, over `ridge_720` | 0.026 [−0.003; 0.055] | 0.024 [−0.017; 0.065] |
| `ridge_720` beside the tree model | −0.027 [−0.062; +0.008] | |

All 246 checks passed. The largest distance of a statistic without a rise was 0.052; on farm C
at 30 days, read in under 40 % of the turns and so exempt, 0.114. A simulation on this layout,
with the spreads of the tree model's lead over `ridge_table` (turbine 0.017, month 0.076, cell
0.097; 400 readings each), confirms a lead in:

| Lead planted | By months | By half-years |
| --- | --- | --- |
| None | 1.0 % | 1.0 % |
| None, a month's level carrying 0.6 into the next | 7.0 % | 3.0 % |
| None, carrying 0.8 | 10.8 % | 6.0 % |
| 0.03 | 48 % | 43 % |
| 0.05 | 93 % | 92 % |
| 0.10 | 100 % | 100 % |

**What each outcome changes.**

| Outcome | Next step |
| --- | --- |
| A check fails | A cause in the layout or the scripts is fixed and the reading repeated. With a cause in the candidate's answers, it does not pass |
| The candidate passes by months and by half-years | It leads its ridge. It is read on the faults of the read half under its own declaration, then on the held-out turbines |
| It passes by months only | The same next step, worded as a pass whose lead does not hold if months depend on each other; the next declaration predicts from the interval by half-years |
| It does not pass by months, whatever the half-years say | No foundation model has passed the floor. The held-out reading waits for a decision on fine-tuning the forecaster without those hours |

**Trials before this declaration.**

- Tests run the path from plan to floor on synthetic excerpts; 145 deliberate breakages of the
  three scripts were each caught.
- The candidate's command and the reading were run on one excerpt per farm with `--trial`:
  200 to 264 seconds an excerpt, all 41 checks passed. The candidate's error is 0.91 to 0.99
  of the tree model's, the ridge's 1.13 to 1.52.

**Prediction.** The candidate's error is the tree model's or a little under, so its lead over
`ridge_table` is near the tree model's: 0.03 to 0.09 by months and 0.03 to 0.11 by half-years,
the intervals above. It passes F1, which `ridge_table` itself clears (0.066 [0.040; 0.092]).
At a lead of 0.05 F2 is confirmed in 93 % of simulations by months, at 0.03 in under half.

**Limitations.**

- The rises are linear and affect one temperature. The reading of faults reduces every
  temperature to one score, which dilutes them; hence that reading comes next.
- Whether a month's level persists or follows the season cannot be told from 18 to 28 months
  a calendar. If it carries 0.8 into the next, the reading by half-years still confirms a lead
  that is not there in 6 %.
- The simulation takes its spreads from a pair that is not the candidate's.
- Eighteen turbines, eleven on one farm: the result holds for turbines and farms like these.
- A half-year is counted from the calendar's origin: another origin would cut it elsewhere.

## 2026-12-26 — measured: the tabular model leads its ridge and is level with the tree model

**Question.** The declaration of 2026-12-26 above: does a tabular foundation model, given the
farm's other turbines, detect an added slow rise at least half as well as the tree model, and
better than a ridge on the same rows?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `a5874d6a5`, clean tree; M1 Pro, MPS, fp32. All numbers are validation numbers |
| Candidate | TabPFN v2's regressor (`tabpfn` 10.5.0, torch 2.15.0), one estimator, its mean; 10,000 context rows an excerpt, drawn by seed 1. Built with PriorLabs-TabPFN |
| Answers | `scripts/care_known_truth_turns.py plan` and `tables`, then `scripts/care_tabular_answers.py answer` for `ridge_table` (seconds) and for `tabpfn-v2`: 27 excerpts, 200 to 278 seconds each, 109 minutes |
| Reading | `scripts/care_known_truth_turns.py read --commit a5874d6a5… --tables … --compare tabpfn-v2:ridge_table --answers tabpfn-v2=… ridge_table=… --power 400`, once, 8 minutes |

**Checks.** All 41 passed: 18 turbines, 87 months, every segment the tree model reads. Of the
267 planned segments 262 were read; five gave no model a statistic, the tree model included.
The largest distance of a statistic without a rise from the control's or the tree model's
was 0.008, and of a share at the ceiling 0.010 (at most 0.1). Farm C's 30-day rises were read
in 37 % of the turns and so stop nothing; their distance was 0.058.

**Floor.**

| Claim | By months | By half-years |
| --- | --- | --- |
| F1: lift minus half the tree model's | 0.133 [0.116; 0.151] | 0.131 [0.113; 0.150] |
| F2: lift minus `ridge_table`'s | 0.064 [0.031; 0.097], p 0.0004 | 0.072 [0.026; 0.119], p 0.002 |
| Passes | yes | holds |
| Beside the tree model | +0.003 [−0.007; +0.013] | |

Intervals are 95 %, those of this table on 17 degrees of freedom; the error of F2 is 0.016
by months and 0.022 by half-years. The candidate may later claim a lead over the tree model:
its interval beside it does not lie wholly below zero.

**Lift and error.** Mean over turbines; the error is the summed absolute error on the fitted
hours all three answer, divided by the tree model's. Without the hours within 24 hours of a
stop, which the reading does not score, it is 0.97 for the candidate and 1.10 for the ridge.

| | `tabpfn-v2` | `ridge_table` | Tree model |
| --- | --- | --- | --- |
| Lift, 18 turbines | 0.264 | 0.200 | 0.261 |
| Lift, farm A (3 turbines) | 0.300 | 0.216 | 0.302 |
| Lift, farm B (4) | 0.297 | 0.214 | 0.291 |
| Lift, farm C (11) | 0.242 | 0.190 | 0.239 |
| Error, 27 excerpts | 0.93 | 1.09 | 1 |
| Error, farms A, B, C | 0.98, 0.96, 0.89 | 1.14, 1.07, 1.06 | 1 |

| F2 without a farm | Lead | Turbines, months, degrees of freedom |
| --- | --- | --- |
| Without A | 0.060 [0.021; 0.100] | 15, 69, 14 |
| Without B | 0.059 [0.017; 0.101] | 14, 59, 13 |
| Without C | 0.083 [0.060; 0.106] | 7, 46, 6 |

The candidate's lift exceeds its ridge's on 15 of the 18 turbines and in 70 of the 87 months.
On the other three turbines, all of farm C with one excerpt each, the tree model leads the
ridge on one:

| Turbine | Candidate over ridge | Tree model over ridge | Ridge's error |
| --- | --- | --- | --- |
| C-2 | −0.034 | −0.023 | 1.02 |
| C-12 | −0.011 | +0.024 | 0.61 |
| C-14 | −0.007 | −0.016 | 1.08 |

**Two defects found after the reading**, by a review of its inputs. Neither changes the
outcome.

- Farms B and C share their weather: their winds agree by 0.93 to 0.98 at a fixed lag, so 18
  of their months are the same months. The layout draws them as separate occasions.
- One temperature of farm C (`sensor_153_avg`) reads −3,276.7 in 100 fitted hours of excerpt
  C-89 and below −100 in 21 more. Those hours reach 7 to 14 rows of every other farm-C table
  and the tree model's fit. The ridge's lift on that temperature is 0.018 against 0.197 on
  the farm's others; the tree model answers below −100 in 7 to 270 hours of an excerpt; the
  candidate's lowest answer is −52.

| F2, computed outside the reading's script from `turns.csv` | By months | By half-years |
| --- | --- | --- |
| Farms B and C on one clock (69 months; 14 half-years, 13 degrees of freedom) | 0.064 [0.031; 0.097] | 0.068 [0.018; 0.118] |
| Without that temperature of farm C | 0.059 [0.026; 0.093] | 0.068 [0.021; 0.114] |
| Both | 0.059 [0.026; 0.093] | 0.063 [0.013; 0.114], p 0.009 |

The interval beside the tree model moves by less than 0.001 in each row.

**Power on the candidate's own spreads.** The simulation of the declaration, with the spreads
of the candidate's lead over `ridge_table` (turbine 0.029, month 0.080, cell 0.100; 400
readings each), confirms a lead in:

| Lead planted | By months | By half-years |
| --- | --- | --- |
| None | 1.0 % | 1.5 % |
| None, a month's level carrying 0.6 into the next | 6.8 % | 3.5 % |
| None, carrying 0.8 | 10.3 % | 6.0 % |
| 0.03 | 38 % | 35 % |
| 0.05 | 85 % | 82 % |
| 0.10 | 100 % | 100 % |

**Conclusions.**

1. The candidate passes the floor by months and by half-years. It leads a ridge on the same
   rows by 0.064 [0.031; 0.097], and by 0.072 [0.026; 0.119] by half-years. By the declared
   table it is read next on the faults of the read half, under its own declaration, and
   then on the held-out turbines.
2. It is level with the tree model: +0.003 [−0.007; +0.013]. On this test the interval
   leaves no room for a lead over the tree model above 0.013. A model that is not fitted
   detects an added rise as the trees fitted on the farm's other turbines do, at 0.93 to
   0.97 of their error.
3. The prediction held: 0.03 to 0.09 by months and 0.03 to 0.11 by half-years.
4. The lead does not rest on one farm, nor on farm C's faulty values: without farm C it is
   0.083 [0.060; 0.106], and 0.079 [0.051; 0.107] by half-years. It is smallest on farm C,
   where three turbines show none; there the tree model leads the ridge on one.
5. Dependence between months does not carry the result: the lead holds by half-years, also
   with farms B and C on one clock. The error grows by 1.4 from months to half-years, as
   for the pair of the declaration.
6. The next declaration puts farms B and C on one calendar and reads the benchmark's
   impossible values as missing before any model is fitted.

**Limitations.**

- The rises are linear and affect one temperature. The reading of faults reduces every
  temperature to one score; a lead here does not predict one there.
- One estimator and one draw of the context rows were read. Excerpt A-25 answered again on
  the CPU (17 minutes) differs by 0.04 °C on average, against a median residual of 1.6 °C.
- The control is linear, so F2 says the candidate does what the tree model does (0.061
  over the same ridge), not more. A ridge on the turbine's own last 720 hours lifts more
  than `ridge_table` (by 0.036 [0.002; 0.069] at `d25bdca97`), and the tree model's lead over
  it is not resolved (0.027 [−0.008; 0.062]). The candidate was not read against it.
- One input of farm C (`sensor_177_avg`) reads far above its range, 850 in most hours, in
  about 5 % of the rows of 15 farm-C tables, all of excerpt C-78. They were not removed.
  Every model read the same rows; the lead without farm C does not rest on them.
- The errors, the counts of turbines and months with a lead and the rows of the two defects
  were computed after the reading, outside its script, from `turns.csv` and the answers; the
  stops by a reconstruction of the reading's rule. On one clock a segment of farm C counts
  in the 720-hour month of farm B's calendar that its start falls in. Over 72 other origins
  of the months and half-years the half-year lead runs from 0.055 to 0.077, its lower edge
  from 0.007 to 0.026.
- The limitations declared above hold, and so does that of 2026-12-23: scoring an hour reads
  the rotor speed up to five hours later.

## 2026-12-27 — declared before the run: a failed sensor's readings removed, and the bars read again

**Question.** The benchmark's files hold readings a failed sensor wrote, and nothing removed
them. With those readings missing, where do the three bars of the read turbines stand, and
does a claim on the held-out turbines that a detector ranks faults above chance still have
power?

**What an audit found**, on the 52 excerpts of the 19 read turbines, ten-minute readings,
without the events' labels (`scripts/care_value_audit.py` at `13685b699`; a turbine's excerpts hold
the same rows, counted once):

| Sensors in degrees | Farm A | Farm B | Farm C |
| --- | --- | --- | --- |
| Sensors; those with a failed sensor's readings | 25; 2 | 25; 1 | 77; 30 |
| Readings taken for a failed sensor's | 827 | 1 | 126,575 |
| Below −50 | 0 | 0 | 5,958 |
| Above 200 | 827 | 0 | 117,102 |
| Inside the range, by their own least or largest reading | 0 | 1 | 3,515 |
| Standing at one value | 827 at 205.0 | | 92,768 within half a degree of 850 |

- Farm C holds a failed sensor's codes (850.0, −3,276.7, about 2,090, −125) and averages
  between a code and the temperature. Farm A's two generator bearings stand at exactly 205.0,
  with five readings between 100 and 200. Farm B's transformer cell reads up to 190.9 in
  readings that vary, and none is removed.
- Six excerpts hold more than two hundred such readings in their event's rows: C-11 (6,314),
  C-12 (4,989), C-33 (2,881), C-36 (2,558), A-40 (588) and C-66 (261).
- One condition failed inside any range: in excerpt C-78 the outside temperature stands at 850
  through most of the year and reads 59 to 200 through the rest; the farm's other turbines
  read 0 to 38.
- The benchmark's authors remove no such value.

**The rules** ([ADR-0090](../adr/0090-the-fault-benchmarks-reader-removes-a-failed-sensors-readings.md)).
A reading in degrees outside −50 to 200 is missing, with an average whose own least or largest
reading lies outside it. An hour whose condition lies beyond the span the farm's other read
turbines keep to (the median of their least and of their largest hourly means), widened by
half its width on either side, is answered by no model and fitted on by none. The share of an
hour's readings removed is read beside the detectors (`range_alarm/share`), with the share of
an event's rows not read and the event's length.

**What the rules change**, from a trial of the hours with a ridge in the trees' place, no
label read:

| | |
| --- | --- |
| Excerpts whose hours are unchanged | 16 of 52; 28 more differ only in hours no detector reads |
| Excerpts that lose every hour to a failed condition | 1 (C-78); no other loses an hour |
| Temperature-hours removed from a scored window | A-40 120, C-11 604, C-12 800, C-33 303, C-36 760 |
| Other variants of the condition's rule | The span of every other turbine takes hours from 34 excerpts; a margin of a quarter, 16 hours from four that work |

**Conditions.** The commit of this section, clean tree; M1 Pro, CPU; validation numbers: these
labels were read before. `scripts/care_normal_behaviour_scores.py --form trees --answers`,
`scripts/care_departure_scores.py`, then `scripts/care_detection_reading.py read --commit`,
which takes only score files that say this commit. The statistic, the verdicts and their
levels are those registered on 2026-11-23.

**Prediction**, by counting pairs on the statistics of the readings of 2026-11-23 and
2026-12-20, which read 48 excerpts (C-66 was not among them). Of the excerpts with such
readings in their event, three with a fault read 1.0 by both models and 0.90 to 0.99 by the
departures (C-11, C-12, C-33; 48 of the 234 pairs); C-36, without a fault, reads 0.99 and
0.92 by the models; A-40, a fault, reads 0.87 and 1.0.

| Bar | Read | The three at chance | And C-78 out | And A-40 at chance | Or C-36 lowest |
| --- | --- | --- | --- | --- | --- |
| Farm's model, mean | 0.731 | 0.628 | 0.665 | 0.654 | 0.686 |
| Normal behaviour, largest | 0.727 | 0.630 | 0.663 | 0.649 | 0.683 |
| Departures, best of twelve | 0.727 | 0.628 | stays in | | |

The farm's model is predicted at 0.65 to 0.69 on 47 excerpts. The departures read other
units too, so they may keep more.

**What each outcome changes.** The held-out turbines are read once (43 excerpts, 21 with a
fault). On their layout a family of two detectors must reach 0.72 at 2.5 %
(`care_detection_reading.py power --held`; the bar from 20,000 draws, a power from 2,000,
from a fault one detector carries to one both do):

| Farm's model after the rules | Power of "above chance" on the held-out layout | Then |
| --- | --- | --- |
| About 0.75 or more | 0.66 to 0.81 or more | The claim stands as registered |
| About 0.70 | 0.40 to 0.59 | The shape of the held-out claim is decided before a candidate is read on these faults |
| About 0.65 (predicted) | 0.23 to 0.36 | The claim as registered has no power; its shape is decided first |

At the strictest level of a family of three verdicts, 0.83 %, the powers are 0.45 to 0.64,
0.26 to 0.38 and 0.12 to 0.19. A bar that falls is not a detector closed: the earlier readings
stand as made, and this reading says what they rested on.

**Beside, without labels.** Two farms share their weather: the winds of farms B and C agree
by 0.93 to 0.98 at a fixed lag, so the known-truth test of 2026-12-26 now cuts their months on
one clock (70 months and 14 half-years for 87 and 20; farms A and B keep their segments; the
69 months of 2026-12-26 were counted with another cut). The models that are no candidates are
read on it again and the test's power is simulated with the month shared; no candidate is
read.

**Trials before this declaration.**

- The audit, the rules and the clock ran on the read turbines' files. The path from hours to
  a reading of checks ran with a ridge in the trees' place: 44 of 44 checks.
- 52 deliberate breakages of the rules, the clock, the reading's hold and the audit were each
  caught by a test, one of them after a test was added.
- The reading of faults ran whole on six excerpts with labels shuffled inside each farm.

**Limitations.**

- The bounds were set after the audit, on the read turbines. A failed sensor on a held-out
  turbine may write a value inside them.
- Averages inside the range over a sensor failing part-way stay where the file holds no
  least and largest reading, as for most sensors of farm A.
- A sensor at its ceiling during a fault of its own component is removed with the codes. The
  alarm beside the detectors shows it; the models no longer do.
- The limitations of 2026-11-22 and 2026-11-23 hold: the label shuffle takes excerpts for
  independent, and the statistic and the third verdict were chosen after the labels.

## 2026-12-27 — measured: the two models fall as predicted, the departures keep their rank

**Question.** The declaration of 2026-12-27 above: with a failed sensor's readings missing,
where do the three bars of the read turbines stand, and does a claim on the held-out turbines
that a detector ranks faults above chance still have power?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `3c55a035d`, clean tree; M1 Pro, CPU. Validation numbers: these labels were read before |
| Scores | as declared: the trees 24 minutes; the departures, six processes, 3 h 34 min |
| Reading | `scripts/care_detection_reading.py read --commit 3c55a035…`, the farm's model paired with normal behaviour, the departures and the range alarm; once, 91 seconds |
| Known truth | `scripts/care_known_truth_turns.py siblings`, `plan`, `tables`, `scripts/care_tabular_answers.py answer --model ridge_table`, five `read --commit`; 28 minutes |

**Checks.**

- Each of the 104 files the reading takes says the commit. Separate code recounted each
  excerpt's statistic and the 42 areas: none differs.
- The departures of 44 of the 52 excerpts equal, hour by hour, those read on 2026-12-20; the
  others are A-40, C-11, C-12, C-33, C-36, C-78, C-85 and C-89. Normal behaviour is equal on
  the same 44. The farm's model is equal in farms A and B
  but for A-40 and changed in every excerpt of farm C: on the 23 without such readings the
  largest hourly score of a temperature fell from 590 to 3,250 deviations to 16 to 30.
- No hourly temperature lies outside the range (−1.2 to 181.6 °C). In C-78 the outside
  temperature is a failed reading or beyond the span in each of its 7,493 whole hours, so no
  model answers it. The models rank 47 of the 51 excerpts: C-78 leaves, beside the three
  faults of farm C left out before. The departures read 48.

**The declared reading.** Chance is the family's, labels shuffled; no bar is confirmed.

| Bar | Read before | Read now | Chance before, now | Predicted |
| --- | --- | --- | --- | --- |
| Farm's model, mean | 0.731 on 48 | 0.688 [0.524; 0.828] on 47 | 0.008, 0.036 | 0.65 to 0.69 |
| Normal behaviour, largest | 0.727 on 48 | 0.658 [0.422; 0.821] on 47 | 0.010, 0.067 | 0.65 to 0.68 |
| Departures, best of twelve | 0.727 on 48 | 0.731 [0.532; 0.892] on 48 | 0.052, 0.046 | 0.628, or more |

| Farm's model less | Difference on 47 | Chance |
| --- | --- | --- |
| Normal behaviour | +0.030 | 0.72 |
| Departures | −0.078 | 0.56 |
| Range alarm | +0.094 | 0.46 |

| Without a model | Area on 51 |
| --- | --- |
| Range alarm, the share of an hour's readings removed | 0.566 [0.500; 0.687], chance 0.085 |
| Share of an hour's rows out of normal operation | 0.647 [0.578; 0.712] |
| Share of an event's rows not read | 0.800; 0.759 on the departures' 48; 0.741 on the models' 47, where the departures read 0.766 |

With an event no detector can read ranked lowest, the three read 0.532, 0.509 and 0.606
(before 0.606, 0.603 and 0.603).

| Per farm, before and now | A | B | C |
| --- | --- | --- | --- |
| Farm's model | 0.62, 0.62 | 0.63, 0.63 | 0.77, 0.71 |
| Normal behaviour | 0.44, 0.44 | 0.69, 0.69 | 0.80, 0.71 |
| Departures | 0.57, 0.57 | 0.63, 0.63 | 0.77, 0.78 |

**Where the models fell**, by counting pairs on the two readings' statistics:

| | Farm's model | Normal behaviour |
| --- | --- | --- |
| As read before, 48 excerpts | 0.731 | 0.727 |
| C-78 out, 47 | 0.775 | 0.766 |
| Those 47, the four excerpts below at today's statistics | 0.688 | 0.658 |
| Those 47, the others at today's and the four as before | 0.766 | 0.766 |

| Excerpt, before and now | Label | Farm's model | Normal behaviour | Departures | Range alarm |
| --- | --- | --- | --- | --- | --- |
| C-12, turbine 2 | fault | 1.00, 0.24 | 1.00, 0.62 | 0.90, 0.94 | 0.99 |
| C-36, turbine 2 | quiet | 0.99, 0.47 | 0.92, 0.81 | 0.53, 0.55 | 0.85 |
| C-11, turbine 43 | fault | 1.00, 0.89 | 1.00, 0.94 | 0.99, 0.99 | 1.00 |
| C-33, turbine 43 | fault | 1.00, 0.63 | 1.00, 0.72 | 0.99, 0.99 | 1.00 |

The range alarm reads zero on the other 48 excerpts. A-40 keeps its statistics without its
120 temperature-hours at the ceiling.

**The known truth on one clock.** 269 segments planned and 263 read by the tree model (261
by the 720-hour forms; 245 in 68 months by `ridge_168`), 18 turbines, 70 months, 14
half-years. Each of the five readings passed its 44 checks; the largest gated distance was
0.052 (at most 0.1). Farm C's 30-day rises were read in 24 to 35 % of the turns and stop
nothing; two of their distances, −0.17 and −0.12 from a median's, pass the bound.

| Lift of | Over | By months | By half-years | Beside the tree model |
| --- | --- | --- | --- | --- |
| `ridge_720` | `median_720` | 0.137 [0.102; 0.173] | 0.127 [0.082; 0.172] | −0.024 [−0.061; +0.013] |
| `ridge_168` | `median_168` | 0.111 [0.076; 0.145] | 0.104 [0.068; 0.139] | −0.063 [−0.101; −0.025] |
| Tree model | `ridge_table` | 0.048 [0.018; 0.077] | 0.055 [0.011; 0.099] | |
| Trees centred on the turbine's 720 hours | `ridge_720` | 0.019 [−0.014; +0.053] | 0.020 [−0.017; +0.057] | −0.005 [−0.018; +0.009] |
| `ridge_table` | `ridge_720` | −0.029 [−0.062; +0.004] | −0.035 [−0.064; −0.006] | −0.053 [−0.082; −0.025] |

The power of a lead, simulated with the spreads of the tree model's lead over `ridge_table`
(400 readings each):

| Lead planted | By months | By half-years |
| --- | --- | --- |
| None | 1.0 % | 1.3 % |
| None, a month's level carrying 0.6 into the next | 7.8 % | 4.0 % |
| None, carrying 0.8 | 12.8 % | 6.5 % |
| 0.03 | 46 % | 40 % |
| 0.05 | 92 % | 83 % |
| 0.10 | 100 % | 100 % |

**Conclusions.**

1. The prediction held for both models. They read three faults at 1.00 by a failed
   sensor's codes, and the farm's model a quiet excerpt of one of those turbines at 0.99.
   Without the codes the farm's model reads the four at 0.24 to 0.89. The departures kept
   more than the 0.628 of three faults at chance, as the declaration allowed: they keep the
   three at 0.94 to 0.99 on other channels and stand where they stood.
2. The reading orders the farm's model neither against normal behaviour nor against the
   departures (chances 0.72 and 0.56), nor against the range alarm (0.46). In farms A and B
   no bar moved.
3. The range alarm alone reads 0.57: it marks the three faults and the quiet excerpt and
   nothing else. The share of an event's rows not read stands above both models.
4. At 0.69 the farm's model stands between the declared rows of about 0.65 and about 0.70,
   below the 0.72 a family of two must reach on the held-out layout: a claim above chance
   has a power of 0.23 to 0.59 at 2.5 % and 0.12 to 0.38 at 0.83 %. By either row the shape
   of the held-out claim is decided before a candidate is read on these faults.
5. The known-truth test has the power the fault ranking lacks: a lead of 0.05 is confirmed
   in 83 to 92 % of readings on one clock, one of 0.03 in 40 to 46 %. Its size holds by
   half-years (at most 6.5 % with no lead, were a month's level to carry 0.8 into the next)
   better than by months (12.8 %).
6. On the repaired data the tree model leads `ridge_table` by 0.048 [0.018; 0.077]. A ridge
   on the turbine's own last 720 hours is not resolved from the tree model, and
   `ridge_table` lies below that ridge by half-years: `ridge_720` is the stronger linear bar
   for a candidate.

**Limitations.**

- At least one sensor fails inside the range. The stator winding temperature of farm C's
  turbine 2 drifts between its level and its code: 855 of 8,473 hourly means stay in excerpt
  C-12 and 822 of 7,937 in C-36, with a median of 93 and 91 °C against 59 to 70 on the
  farm's other excerpts, and 222 and 162 hours above 120 °C, where no other excerpt has one.
  Both excerpts' statistics read those hours.
- The steps of the fall, the areas of the share of rows not read and the comparison with the
  earlier score files were computed after the reading, outside its script.
- The limitations declared above hold.

## 2026-12-28 — declared before the run: a sensor that failed for good keeps no reading, and the bars read a third time

**Question.** The reading of 2026-12-27 found a sensor that fails inside the range, so part
of what it wrote stayed. With no reading of such a sensor kept, where do the three bars
stand?

**What the audit shows**, without the events' labels (`scripts/care_value_audit.py` at
`6ece7d4a7`, the 52 excerpts of the read turbines): the share of a sensor's ten-minute readings of
the fitted year that the reader takes for a failed sensor's.

| Sensor and excerpt | Share |
| --- | --- |
| Outside temperature, C-78 | 0.87 |
| Stator winding, C-12 and C-36 (turbine 2) | 0.83 and 0.83 |
| Every other pair of a sensor and an excerpt with such readings (149) | 0.16 at most |

**The rule** ([ADR-0091](../adr/0091-a-sensor-that-failed-for-good-keeps-no-reading.md)). A
sensor in degrees keeps no reading in an excerpt where a failed sensor wrote more than half
of the readings it holds in the fitted year. The rest is as declared on 2026-12-27.

**What the rule changes**, from a trial with a ridge in the trees' place and the departures
of the three excerpts, no label read:

| | |
| --- | --- |
| Hours' files unchanged | 49 of 52 |
| C-12 and C-36 | lose the stator winding's 855 and 822 hours, 62 and 69 of them in the scored window; their departures change in 61 and 69 hours of it, the bar's detector in one |
| C-78 | as before no model answers an hour; its outside temperature leaves the departures, which change in 78 of its scored hours, the bar's detector in none |
| The farm's model elsewhere in farm C | answers that one temperature anew in 27 excerpts; in the trial the mean over temperatures moves by 0.007 of a deviation at most and the largest by 0.20 |
| Farms A and B | no score moves |
| Range alarm | counts the sensor's every reading; hours change in the three excerpts |
| The known-truth test | lays no rise into that temperature and no answer it reads changes, so its five readings are expected equal to those of 2026-12-27 to the last digit |

**Conditions.** As declared on 2026-12-27, at the commit of this section, clean tree; M1
Pro, CPU; validation numbers. The reading takes only score files that say this commit, so
every excerpt is scored again.

**Prediction**, by counting pairs on the statistics read on 2026-12-27, with the excerpts
the rule changes (C-12 and C-36; C-78 too for the departures) moved by at most 0.2 either
way and the others held (in brackets, moved anywhere):

| Bar | Read on 2026-12-27 | Predicted |
| --- | --- | --- |
| Farm's model, mean | 0.688 | 0.67 to 0.71 (0.64 to 0.76) |
| Normal behaviour, largest | 0.658 | 0.64 to 0.70 (0.62 to 0.72) |
| Departures, best of twelve | 0.731 | 0.73, its detector all but unchanged; 0.69 to 0.75 (0.62 to 0.79) should another of the twelve overtake it |

**What each outcome changes.** The rule stays whatever the bars read: its threshold comes
from the shares above, not from a label. The
table of 2026-12-27 holds for the farm's model: at about 0.75 or more the held-out claim
stands as registered; below it, as predicted, its shape is decided before a candidate is
read on these faults. Every later reading takes this input.

**Trials before this declaration.**

- The audit and the hours ran on the read turbines' files under the rule.
- Two excerpts of a turbine can now differ in a sensor, so rows two excerpts share are
  matched without a sensor either keeps none of. On the read turbines, under the rule, the
  hours marked for a sibling's fault and the 27 tables of the known-truth test are the same
  to the bit with the earlier match and with this one.
- 34 deliberate breakages of the rule and of those matches were each caught by a test, ten
  of them after tests were added.

**Limitations.**

- The threshold was set after the reading of 2026-12-27 showed the sensor, on the read
  turbines; the gap it lies in (0.16 to 0.83) is theirs.
- A sensor that fails through less than half of the fitted year keeps its readings inside
  the range. In five pairs of a sensor and an excerpt (in C-11, C-12, C-33 and C-36) a failed
  sensor wrote 71 to 100 % of the scored window's readings and at most 0.16 of the fitted
  year's; what those windows hold inside the range stays.
- The prediction holds 27 excerpts of farm C where they were, and the trial used a ridge.
- These labels are read a third time; the limitations of 2026-12-27 hold.

## 2026-12-28 — measured: no bar moves without the readings of a sensor that failed for good

**Question.** The declaration of 2026-12-28 above: with no reading kept of a sensor that
failed through most of the fitted year, where do the three bars stand?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `cbccc5384`, clean tree; M1 Pro, CPU. Validation numbers: these labels were read before |
| Scores | as declared on 2026-12-27: the trees 24 minutes; the departures, six processes, 3 h 27 min |
| Reading | `scripts/care_detection_reading.py read --commit cbccc538…`, the pairs of 2026-12-27; once, six minutes |
| Known truth | the commands of 2026-12-27, 33 minutes beside the departures |

**Checks.**

- Each of the 104 files the reading takes says the commit. Separate code recounted each
  excerpt's statistic and the 42 areas: none differs.
- Against the files of 2026-12-27, hour by hour: the hours' files are equal in 49 of the 52
  excerpts and the departures in 49 (the others are C-12, C-36 and C-78; the bar's detector
  differs in one hour of C-12). Normal behaviour is equal in 50 (not C-12 and C-36). The
  farm's model is equal in farms A and B and changed in 29 excerpts of farm C: in 27 its
  answers differ in that one temperature alone, and C-12 and C-36 hold no reading of it.
  C-78 has no model's score, as before.
- The known-truth test's five readings, their checks, its plan and the hours marked for a
  sibling's fault equal those of 2026-12-27 to the byte, as declared. Fifteen of its 27
  tables differ in that temperature, which the test does not read.

**The declared reading.** Chance is the family's, labels shuffled; no bar is confirmed.

| Bar | Read on 2026-12-27 | Read now | Chance then, now | Predicted |
| --- | --- | --- | --- | --- |
| Farm's model, mean | 0.688 | 0.688 [0.524; 0.828] on 47 | 0.036, 0.035 | 0.67 to 0.71 |
| Normal behaviour, largest | 0.658 | 0.658 [0.422; 0.821] on 47 | 0.067, 0.067 | 0.64 to 0.70 |
| Departures, best of twelve | 0.731 | 0.731 [0.532; 0.892] on 48 | 0.046, 0.046 | 0.73 |

The farm's model less normal behaviour, the departures and the range alarm reads +0.030,
−0.078 and +0.094 (chances 0.72, 0.56 and 0.46), as before. The range alarm reads 0.566
[0.500; 0.687] on 51 (chance 0.085). Each bar's area in each farm, and with an event no
detector can read ranked lowest, is that of 2026-12-27. Of the farm's model's other views,
every hour reads 0.677 (then 0.681) and the event's last week 0.693 (0.688).

**What moved**, counted on the two readings' statistics:

| Bar | Statistics that moved | Largest move | Pairs of a fault and a quiet excerpt of one farm that changed order |
| --- | --- | --- | --- |
| Farm's model | 23 of farm C's 26 | C-44, 0.468 to 0.428 | 0 of 218 |
| Normal behaviour | 1 | C-36, 0.814 to 0.815 | 0 of 218 |
| Departures | 0 | | 0 of 234 |
| Range alarm | 0 | | 0 of 282 |

| Excerpt, on 2026-12-27 and now | Label | Farm's model | Normal behaviour | Departures | Range alarm |
| --- | --- | --- | --- | --- | --- |
| C-12, turbine 2 | fault | 0.24, 0.24 | 0.62, 0.62 | 0.94, 0.94 | 0.99, 0.99 |
| C-36, turbine 2 | quiet | 0.47, 0.47 | 0.81, 0.81 | 0.55, 0.55 | 0.85, 0.85 |
| C-78 | fault | none | none | 0.10, 0.10 | 0.00, 0.00 |

In C-12 the farm's model's score, as the statistic reads it, changes in 335 hours of the
fitted year and 23 of the event's 544. The statistic sets the median of the event's
twelve-hour medians beside those of the year's blocks: the event's stays at 0.691, 388 of
the 1,437 blocks move by 0.009 at most, and none crosses it. The range alarm now counts the
sensor in each hour it wrote, one sensor in 81; most hours of the events of C-12 and C-36
already read two in 81, and most of their years' one.

**Conclusions.**

1. The prediction held. Each bar's area is what it was on 2026-12-27, and no fault changed
   order with a quiet excerpt of its farm under any bar or under the range alarm.
2. The hours the stator winding's sensor read inside the range did not set the two excerpts'
   statistics: without them the farm's model reads C-12 at 0.24 and C-36 at 0.47, as with
   them. The limitation of 2026-12-27 on those hours is closed.
3. The trees moved more than the trial's ridge. Their answers on that temperature change by
   up to 33 °C and the mean over temperatures by up to 0.18 of a deviation in an hour
   (0.007 in the trial); 22 of the statistics the prediction held still moved, by 0.04 at
   most.
4. The table of 2026-12-27 stands: the farm's model reads 0.69, below 0.75, so the shape of
   the held-out claim is decided before a candidate is read on these faults. The power
   quoted there holds, the areas being the same.
5. The known-truth test is unchanged, so `ridge_720` stays the stronger linear bar. Every
   later reading takes this input.

**Limitations.**

- These labels were read again; a chance is that of one reading.
- In five pairs of a sensor and an excerpt (in C-11, C-12, C-33 and C-36) a failed sensor
  wrote 71 to 100 % of the scored window's readings and at most 0.16 of the fitted year's;
  what those windows hold inside the range stays.
- The comparison with the earlier files, the count of pairs and the account of C-12 were
  computed after the reading, outside its script.
- The limitations declared above hold.

## 2026-12-28 — declared before the run: a tabular model on a turbine's own first days

**Question.** Given three days of a turbine's own history and nothing else, does a tabular
foundation model detect an added slow rise better than a ridge and small trees fitted on the
same hours, and no worse than a ridge given a week? A week and a month are read beside it.

**Why this form.** Given the farm's other turbines the tabular model was level with the tree
model (2026-12-26). A new farm has no such history; the cheapest answer there is to wait and
fit a classical model. The classical models were read first, below: on a week small trees lie
within 0.012 of the month's ridge, which the test cannot resolve; on three days they trail the
week's ridge by 0.048. The claim is made at three days, a length chosen from the classical
models alone: no reading of the candidate's detection exists.

**Conditions.** The commit of this section, clean tree; M1 Pro, MPS, fp32; validation numbers.
`scripts/care_normal_behaviour_scores.py`; `scripts/care_known_truth_turns.py siblings`,
`plan`, `stretches` and `read`; `scripts/care_tabular_answers.py answer`. Built with
PriorLabs-TabPFN. Every file is written again at this commit, and each pair is read by its own
command.

**The test** is that of 2026-12-26 on the data and clocks of 2026-12-28: 27 fault-free years on
18 turbines (farms A, B, C: 3, 4, 11), two clocks, 269 segments of 30 days of which 233 are
read at 72 hours and 245 at 168, rises of 7, 15 and 30 days, a lead read over turbines and
months and again over half-years.

**What a model is handed.**

| | |
| --- | --- |
| Stretch | The turbine's own hours that end a week before the segment: 72, 168 or 720 |
| Rows | The stretch's hours with the temperature known, no stop in the last 24 hours, no fault in another excerpt of the turbine and every condition whole |
| Fewest rows | A temperature known in half the stretch's hours and in at most 84 (36, 84 and 84), and 16 or 20 rows, twice the inputs; otherwise no model answers it |
| Same rows | Written once by `stretches` for every model, and worked out again by the reading |
| Fits | 5,831 at 72 hours on a median of 65 rows (least 16); 6,152 at 168 on 130; 6,568 at 720 on 530 |

**Models.**

| | |
| --- | --- |
| `tabpfn-v2_<hours>` | TabPFN v2's regressor (`tabpfn` 10.5.0), one estimator, its mean, the rows as context, the tree model's inputs |
| `ridge_<hours>` | The reading's ridge of the stretch |
| `trees-small_<hours>` | XGBoost, 100 rounds at a rate of 0.05, depth 3, 0.8 of the rows a round, 32 bins |

**What the classical models read** before this section, by months, with this commit's scripts
(at `ac91731ba`, before the branch was moved onto the main one; they are read again in the run):

| Lead | At 72 hours | At 168 hours |
| --- | --- | --- |
| Small trees over the ridge of the same hours | 0.006 [−0.014; 0.025] | 0.024 [0.001; 0.048] |
| The week's ridge over small trees | 0.048 [0.014; 0.083] | |
| The month's ridge over small trees | 0.086 [0.051; 0.121] | 0.012 [−0.008; 0.033] |
| The tree model over small trees | 0.107 [0.070; 0.145] | 0.039 [0.0005; 0.077] |
| The tree model from its level over the stretch, beside the tree model | −0.037 [−0.059; −0.015] | −0.011 [−0.033; 0.012] |

All 704 checks of the 16 readings passed, and `ridge-outside_168` read the figures of
`ridge_168`.

**Claims.**

| | Rule |
| --- | --- |
| A | At 72 hours the candidate leads `ridge_72` and leads `trees-small_72`: each lower edge above zero by months and by half-years, one-sided 2.5 %. All four must hold, so the level is not divided |
| B | Read only if A holds: beside `ridge_168`, by months, the lower edge lies above −0.03 |
| Read beside | At 168 and 720 hours the candidate's lead over the ridge and over small trees of the same hours, at 168 also beside `ridge_720`, and every model beside the tree model: intervals. One wording rule, no claim: at 168 hours an upper edge of the lead over `trees-small_168` below 0.03, by months, is reported as no lead on a week, anything else as not resolved |

**Checks before a model is judged**: those of 2026-12-26; the candidate's error beside the tree
model's held to a band (1.0 to 2.8 at 72 hours, 0.7 to 2.0 at 168, 0.5 to 1.55 at 720: the
trial's least and most widened by half); and the reading's ridge answered by the candidate's
path, `ridge-outside_<hours>`, reading as `ridge_<hours>` does. Checks come first: if one fails
in either pair of A, A is neither confirmed nor closed until its cause is known, and no other
length stands in.

**Power.** A simulation of claim A on this layout (400 readings each). The candidate's lead over
small trees is drawn with the spreads of the week's ridge over `trees-small_72` (turbine 0.002,
month 0.053, cell 0.105); its lead over the ridge adds, cell by cell, what small trees lead
the ridge by. A is confirmed in:

| Lead over small trees | Months independent | A month carrying 0.6 into the next | Carrying 0.8 |
| --- | --- | --- | --- |
| None | 0.0 % | 1.5 % | 4.3 % |
| 0.03 | 26 % | 27 % | 30 % |
| 0.048, the week's ridge | 70 % | 60 % | 58 % |
| 0.086, the month's ridge | 99.5 % | 96.5 % | 94 % |

With independent months a single pair confirms a lead of 0.048 by months in about nine readings
in ten (three in four carrying 0.8); the half-years cost the rest. B is not simulated. By the
same single-pair rows, a candidate equal to the week's ridge would pass it in about half of
readings, and a lead of nought over both controls closes the claim in about half.

**What each outcome changes.**

| Outcome at 72 hours | Next step |
| --- | --- |
| A and B hold | From three days the model leads the classical models and lies within 0.03 of a ridge given a week. The reading on the held-out turbines is planned on this form |
| A holds, B does not | It leads the classical models on the same three days; its distance to the week's ridge is reported |
| A fails and both its leads have upper edges below 0.03 by months | Closed: on a turbine's own first days the model does not lead a classical one by 0.03. No foundation model is read on the faults or on the held-out turbines |
| A fails otherwise | Not resolved: no claim and no closure, the intervals reported. No foundation model is read on the faults or on the held-out turbines either |
| A check fails in a pair of A | A cause in the scripts or the layout is fixed and the reading repeated; a cause in the candidate's answers leaves A unconfirmed |

Whatever the outcome, the work then returns to the forecast on the held-out turbines and years.

**Trials before this declaration.**

- Tests run the path from the table to the reading on synthetic excerpts; 27 deliberate
  breakages of the new rules were each caught. On the 27 years the ridge through the table is
  identical to the reading's own.
- The candidate's command and the reading were run with `--trial` on two excerpts per farm at
  the three lengths: 26 to 34, 34 to 42 and 46 to 61 seconds an excerpt; all 572 checks passed,
  the bands among them.
  Its error beside the tree model's, by farm: 1.50 to 1.84 at 72 hours, where the ridge's is
  1.55 to 1.90; 1.07 to 1.32 at 168; 0.74 to 1.02 at 720.
- On one excerpt the answers on MPS and on the processor lie a median of 0.02 °C apart, with the
  same mean error.

**Prediction.** No interval of this candidate on a stretch exists. The nearest is a non-linear
model's lead over the ridge on the same three days, small trees' 0.006 [−0.014; 0.025], and in
the trial the candidate's error is the ridge's within 4 %. Predicted: at 72 hours its lead over
each control lies between −0.02 and 0.03 and A is not confirmed. At 168 hours its lead over
small trees lies within 0.03 of zero.

**Limitations.**

- The rises are linear and affect one temperature.
- A month's level may carry into the next: carrying 0.8, a lead that is not there is confirmed
  in 4.3 % of simulated readings. The simulation's spreads are not the candidate's.
- The stretch ends a week before the segment: a model read at once after its first hours is
  not measured.
- Eighteen turbines, eleven on one farm; the first days are cut from running turbines, not
  from newly commissioned ones.
- One estimator; eight changed the fit error by under 3 % on three excerpts.

## 2026-12-29 — measured: on three days the tabular model leads both classical models by months, and the claim is not resolved

**Question.** The declaration of 2026-12-28 above: from three days of a turbine's own hours,
does the tabular model detect an added slow rise better than a ridge and small trees fitted on
the same hours?

**Conditions.**

| | |
| --- | --- |
| Commit and machine | `a5b9d59d5`, clean tree; M1 Pro; the tabular model on MPS, fp32, the rest on the processor. Validation numbers |
| Steps | as declared: the trees 24 minutes; the tables and the classical answers three minutes; the tabular model 14, 19 and 24 minutes at 72, 168 and 720 hours; the 21 readings four to six minutes a length |
| Order | mains power went as the tabular model began its answers at 72 hours (2026-12-28): those were written on the battery, every later step was refused, and the run went on the next day at the same commit; no reading existed before then |
| Read | 233, 245 and 261 of the 269 segments at 72, 168 and 720 hours; 5,733, 6,030 and 6,421 turns of the 5,831, 6,152 and 6,568 fits, a turn left out where the hours its models share give no statistic |

**Checks.**

- All 924 checks of the 21 readings passed; 24 of them are of farm C's 30-day rises, read
  on under half its turns, which stop nothing by the rule of 2026-12-26. The candidate's
  error beside the tree model's, by farm: 1.38, 1.67 and 1.55 at 72 hours, 0.96, 1.21 and 1.07 at 168, 0.72, 0.98 and 0.81 at
  720, inside the declared bands.
- `ridge-outside_<hours>` reads as `ridge_<hours>` at the three lengths: the readings and the
  turns are equal to the byte.
- Every file of answers and every reading says the commit. The trees' files, the planned
  years and the hours marked for a sibling's fault equal those of the reading of 2026-12-28,
  and the seven pairs read before the declaration read the same to the byte.
- Separate code recounted every lead from the turns: none differs by more than 0.00005.

**Claim A, at 72 hours.**

| Lead of `tabpfn-v2_72` over | By months | By half-years | Predicted |
| --- | --- | --- | --- |
| `ridge_72` | 0.029 [0.008; 0.050] | 0.024 [−0.006; 0.055] | −0.02 to 0.03 |
| `trees-small_72` | 0.024 [0.006; 0.041] | 0.023 [0.008; 0.039] | −0.02 to 0.03 |

Three of the four lower edges lie above zero; the lead over the ridge by half-years does not.
A is not confirmed. Both upper edges by months lie above 0.03, so it is not closed: by the
declared table the claim is not resolved. B is not judged; its pair, beside `ridge_168`,
reads −0.024 [−0.060; 0.012]. With one farm left out the lead over small trees reads 0.025,
0.025 and 0.017 by months (without A, B, C), and over the ridge 0.028, 0.034 and 0.024;
without farm C both intervals reach below zero (from −0.001 and −0.004).

**Read beside, no claim.** By months, then by half-years.

| Lead of the candidate over | At 168 hours | At 720 hours |
| --- | --- | --- |
| The ridge of the same hours | 0.047 [0.021; 0.074], 0.043 [0.005; 0.081] | 0.063 [0.039; 0.086], 0.064 [0.040; 0.087] |
| Small trees of the same hours | 0.023 [0.006; 0.041], 0.012 [−0.015; 0.038] | 0.018 [0.002; 0.033], 0.017 [−0.0005; 0.035] |
| `ridge_720` | 0.011 [−0.012; 0.034], 0.008 [−0.022; 0.038] | |

At 168 hours the upper edge of the lead over `trees-small_168` is 0.041: by the wording rule,
not resolved. The lead lies within 0.03 of zero, as predicted.

Each model beside the tree model fitted on the farm's history, by months, on the segments its
stretch reads:

| The turbine's own hours | Ridge | Small trees | Tabular model |
| --- | --- | --- | --- |
| 72 | −0.113 [−0.147; −0.079] | −0.107 [−0.145; −0.070] | −0.084 [−0.123; −0.045] |
| 168 | −0.063 [−0.101; −0.025] | −0.039 [−0.077; −0.0005] | −0.016 [−0.055; 0.024] |
| 720 | −0.024 [−0.061; 0.013] | 0.021 [−0.020; 0.061] | 0.038 [−0.0001; 0.077] |

**After the reading**, outside its script: the simulation of the declaration run again with
the spreads of the candidate's own pair with small trees (turbine 0.000, month 0.020, cell
0.070; 400 readings each, a month independent of the next or carrying 0.6 or 0.8 into it).
A is confirmed in:

| Lead over small trees | Readings that confirm A |
| --- | --- |
| None | 0 % |
| 0.0235, as measured | 27 to 31 % |
| 0.03 | 52 to 56 % |
| 0.04 | 80 to 89 % |

**Conclusions.**

1. The claim is not resolved. The leads lie at the top of the predicted range, and three of
   the four edges hold; the fourth is −0.006. As declared, no foundation model is read on the
   faults or on the held-out turbines, and the work returns to the forecast.
2. A second reading of this size would not settle it: were the lead what was measured, it
   would confirm A in about three readings in ten.
3. Beside the claim, the candidate's lead over small trees is about 0.02 at each length, and
   its lead over the ridge grows from 0.03 to 0.06. From a week of hours it is not resolved
   from the month's ridge (0.011 [−0.012; 0.034]).
4. From three days every model trails the tree model fitted on the farm's history, by 0.08
   to 0.11. From a week the ridge and small trees trail it by 0.06 and 0.04, and the
   candidate is not resolved from it. With a month of the turbine's own hours none of the
   three is resolved from it: small trees read 0.021 [−0.020; 0.061] beside it and the
   candidate 0.038 [−0.0001; 0.077].
5. The alarms' model stays classical: where the tabular model leads, it leads small trees by
   about 0.02.

**Limitations.**

- The rows read beside are many pairs at three lengths, each at its own level; none is a
  claim.
- The simulation after the reading takes its spreads from this reading's one pair.
- Each length reads its own segments, so a column of the last table compares lengths on
  different segments.
- Two of the sixteen readings made before the declaration are in no table: at 168 hours a
  ridge answering beyond the stretch's span unclipped and a ridge on the power and the
  outside temperature alone read −0.010 [−0.024; 0.005] and −0.025 [−0.045; −0.005] beside
  `ridge_168`. Their models stand at `f40207638` and are no longer in the scripts.
- The limitations declared above hold.
