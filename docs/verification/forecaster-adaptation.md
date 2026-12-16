# The published forecaster fine-tuned for a turbine or a farm it never read

On a turbine read as new, Chronos-2 zero-shot with the hour's operating conditions misses about
twice what the farm's boosted trees miss (`wind-fleet-cold-start.md`). This note fine-tunes it on
turbines it may read and asks how much of that gap closes: for a new turbine of a known farm, and
for a farm none of whose turbines it read. It is a pilot on validation years. The rules of its
first two sections were written before each run in a file beside the run's files
(`data/report/l60a/RULE.md`), not committed, so those sections set the shape of the next reading
and claim nothing. After them, each run's rule is declared in this note, in a section committed
before the run.

## 2026-11-24 — measured: how wide and how long to fine-tune, on a year before the reading's

**Question.** How much does fine-tuning lower Chronos-2's error on a new turbine, and does the
gain still grow with the adapters' rank, the learning rate and the steps, or with every weight
tuned?

**Conditions.**

| | |
|---|---|
| Instrument | `e2f3202e` on Colab's card. The Mac's grid ran the same scripts on the working tree before they were committed; the card repeats its best point. |
| Cells | Penmanshiel, turbines 01 and 08 read as new from 10 starts in 2019, days 2, 7 and 14 pooled: 1,439 windows. The form is `chronos2_nbm`: 17 temperatures, six operating signals known in the forecast hour. |
| Fit | The farm's other eight unheld turbines, hours before 2019. A series is 30 days of a turbine and the hour after; a draw reads the 47 to 720 hours from its start. A step reads 128 rows, six such series. Low-rank adapters on the library's own modules, a constant rate, so the adapters kept on the way are the fits of fewer steps. Seed 1. |
| Machines | Mac (M1 Pro, MPS, fp32): three fits to 2,000 steps. Colab (RTX PRO 6000 Blackwell): six fits to 8,000 steps, three at once on the card, 16 to 19 minutes each. `chronos-forecasting` 2.3.2, `peft` 0.18.1; answers in fp32. Validation numbers. |
| Measure | As in `wind-fleet-cold-start.md`: the geometric mean over windows of the answer's squared error over the bar's, 95 % interval over whole starts. The zero-shot answers are the Mac's. |
| Rule | The lowest ratio against zero-shot on 47 hours; within 2 % the cheaper point. The chosen point goes on even if the curve still falls. |

**The ratio against zero-shot on 47 hours**, by steps:

| Fit | 500 | 1,000 | 2,000 | 4,000 | 8,000 |
|---|---|---|---|---|---|
| Mac, rank 8, rate 10⁻⁵ | 0.942 | 0.887 | 0.848 | | |
| Mac, rank 64, rate 10⁻⁵ | 0.870 | 0.824 | 0.771 | | |
| Mac, rank 8, rate 10⁻⁴ | 0.843 | 0.798 | 0.734 | | |
| Card, rank 8, rate 10⁻⁴ | | 0.782 | 0.722 | 0.673 | **0.634** |
| Card, rank 64, rate 10⁻⁴ | | 0.782 | 0.713 | 0.695 | 0.671 |
| Card, rank 8, rate 3·10⁻⁴ | | 0.772 | 0.725 | 0.746 | 0.674 |
| Card, rank 64, rate 3·10⁻⁴ | | 0.986 | 1.015 | 0.878 | 0.926 |
| Card, every weight, rate 10⁻⁶ | | 0.805 | 0.761 | 0.708 | 0.664 |
| Card, every weight, rate 10⁻⁵ | | 0.761 | 0.710 | 0.663 | 0.676 |

The chosen point, rank 8 at 10⁻⁴ and 8,000 steps:

| | Ratio [95 %] |
|---|---|
| Against zero-shot, 47 hours | **0.634 [0.605; 0.663]** |
| Against zero-shot, every hour since the start | 0.521 [0.491; 0.550] |
| Against the farm's trees fitted on the same turbines and years | 0.897 [0.754; 1.045] |
| Zero-shot against those trees | 1.415 [1.168; 1.675] |

**Conclusions.**

- Fine-tuning removes about a third of the zero-shot error on these cells.
- The curve still falls at 8,000 steps (0.673 to 0.634), so the steps are not saturated.
- Tuning every weight is level with the adapters, not better (0.663 and 0.664 at best). At a rate
  of 10⁻⁴ rank 64 adds nothing to rank 8 (0.671 against 0.634); at 10⁻⁵ it read 9 % lower at 2,000
  steps, no more than the higher rate gives rank 8. At 3·10⁻⁴ it is unstable.
- The two machines agree: 0.722 on the card against 0.734 on the Mac at the same point.

**Limitations.** One fold of one farm (the turbines left out together), two turbines, ten starts. The point is the best of 33, and
its interval overlaps the next ones'. A plausibility threshold on the trainer's loss failed as
first written (one log line against another reads different series) and was restated as the mean
of five lines.

## 2026-11-25 — measured: fine-tuning closes most of the gap to the farm's trees on a new turbine, carries to another farm, and gains nothing from satellite series

**Question.** On the first month of 2020 to 2022, does the fine-tuned forecaster reach the farm's
trees on a new turbine? Fine-tuned on the other farm alone, does it lead the best answer a farm
has with no history of its own? Does satellite telemetry beside the turbines add to that?

**Conditions.**

| | |
|---|---|
| Instrument | `e2f3202e`; Colab (RTX PRO 6000 Blackwell), 17 fits and 48 answers in 2.6 hours, three at once on the card; versions as above. Validation numbers. |
| Cells | Those of `wind-fleet-cold-start.md`, rebuilt: Kelmarsh 2,907 windows over 31 starts, Penmanshiel 7,078 over 30; days 2, 7 and 14 pooled. |
| Fits | The chosen setting; every series ends before 2020. New turbine: the farm in folds, Kelmarsh four of one turbine, Penmanshiel five of two; a fold's fit reads the other turbines and answers only its own. New farm: every unheld turbine of the other farm, seeds 1 and 2. With satellites: as many 30-day series of the two ESA missions as of turbines, their channels in groups of at most 17 with no covariate. |
| Steps | 8,000 per 246 series, as in the section above: Kelmarsh fold 4,400, Penmanshiel fold 11,200, Kelmarsh from Penmanshiel 14,000, Penmanshiel from Kelmarsh 5,900. The fits with satellites run 1.70 times as long, so they draw the turbines as often. The seed-1 fits also keep their adapters at 8,000 steps, or run on to them, read beside; seed 2 has only the main steps. |
| Bars | The farm's trees fitted before 2020 with the turbine's fold left out, 1.06 and 1.07 against the trees of `wind-fleet-cold-start.md`. For a new farm: the best answer from the turbine's own data, the other farm's trees added; the cell's own regression leads it. |
| Rules | New turbine: an upper edge of at most 1.0 on both farms is parity; a point under 1.3 leaves a gap that more data or steps may close; above, fine-tuning does not reach a fleet. New farm: an upper edge of at most 0.80 against the bar and under 1.0 against zero-shot, in both seeds on both farms, makes a candidate claim; a point under 1.0 a descriptive gain. Satellites: an upper edge under 0.95 everywhere would justify a corpus of several domains. |

A first draft with 8,000 steps for every fit, one seed and equal steps for the fits with
satellites was corrected before anything ran.

**A new turbine**, on 47 hours unless said:

| | Kelmarsh | Penmanshiel |
|---|---|---|
| Zero-shot against the trees | 1.746 [1.608; 1.881] | 1.965 [1.848; 2.094] |
| Fine-tuned against zero-shot | 0.666 [0.645; 0.688] | 0.633 [0.614; 0.652] |
| **Fine-tuned against the trees** | **1.163 [1.082; 1.246]** | **1.244 [1.183; 1.311]** |
| The fit of 8,000 steps against the trees | 1.055 [0.981; 1.129] | 1.274 [1.210; 1.346] |
| Fine-tuned against the trees of `wind-fleet-cold-start.md` | 1.230 [1.152; 1.312] | 1.333 [1.267; 1.407] |
| Every hour since the start, against the trees | 0.807 [0.762; 0.851] | 0.883 [0.847; 0.920] |
| The same against the best of the classical bar with the farm, on day 2 | 0.951 [0.872; 1.038] | 1.066 [0.999; 1.135] |
| on day 7 | 0.822 [0.737; 0.913] | 0.926 [0.852; 1.011] |
| on day 14 | 0.794 [0.741; 0.854] | 0.862 [0.808; 0.920] |

The rule reads a gap that remains. The trees of `wind-fleet-cold-start.md` are fitted on the hours
before 1 January of each start's year, so for later starts they read 2020 and 2021, which the
forecaster does not; against them Penmanshiel's point passes 1.3. The rows by day were read
after the run. The best of their bar is those trees; they read 47 hours of the turbine, and the
forecaster up to 30 days.

Per temperature, on the cells: the forecaster misses 1.8 to 2.4 times what the trees miss on the
stator, the three pitch motors and the transformer on both farms, and 1.9 times on Kelmarsh's
front bearing. It misses 0.5 to 0.8 times as much on the processor, the top box and the
transformer cell on both. On Penmanshiel its error is even across nine of ten turbines; of the
four where the trees' error is largest it leads on two (0.63 and 0.79), is level on one (0.97)
and trails on one (1.76).

**A new farm**, fine-tuned on the other farm alone:

| | Kelmarsh, seed 1 | seed 2 | Penmanshiel, seed 1 | seed 2 |
|---|---|---|---|---|
| Against the bar without the farm | 0.651 [0.622; 0.681] | 0.639 [0.608; 0.669] | 0.761 [0.739; 0.784] | 0.790 [0.762; **0.817**] |
| Against zero-shot | 0.658 [0.635; 0.680] | 0.646 [0.623; 0.668] | 0.717 [0.697; 0.738] | 0.744 [0.722; 0.767] |

One upper edge passes 0.80, so the rule reads a descriptive gain. Seed 2 against seed 1 reads
0.982 [0.961; 1.001] and 1.038 [1.019; 1.057]: the noise of a fit, which the intervals over starts
do not hold. The fit on the farm's own turbines reads 1.012 [0.986; 1.039] against the other
farm's on Kelmarsh (135 series against 430) and 0.882 [0.865; 0.899] on Penmanshiel (344 against
180).

**The satellites beside the turbines**, against the same fit without them:

| | Kelmarsh | Penmanshiel |
|---|---|---|
| Seed 1 | 1.046 [1.024; 1.068] | 1.040 [1.023; 1.060] |
| Seed 2 | 1.063 [1.040; 1.088] | 0.984 [0.963; 1.006] |
| Across seeds | 1.065 and 1.044 | 1.003 and 1.021 |
| At equal steps, seed 1 | 1.059 [1.041; 1.077] | 1.103 [1.080; 1.126] |

No upper edge is under 0.95: the corpus is the fleet alone.

**The steps were not saturated.** The longer fit leads the shorter by 0.907 [0.895; 0.918] on
Kelmarsh's folds, 0.924 on Kelmarsh from Penmanshiel and 0.966 [0.955; 0.978] on Penmanshiel
from Kelmarsh; on Penmanshiel's folds by 0.976, within a fit's noise.

**Checked.** Every fit reached its steps with a falling loss; no fit read a turbine it answers;
the ratios recomputed from the answers' files without the reading script agree to three digits;
a simulation of the library's batching gives 1.703 for the satellites' steps.

**Conclusions.**

- On 47 hours the fine-tuned forecaster misses 16 and 24 % more than the farm's trees fitted on
  the same years, where zero-shot missed 75 and 97 % more. Parity is not reached.
- The gap is largest on the stator, the pitch motors and the transformer, where the hour's load
  plausibly matters most. Longer fits read lower in three of four comparisons.
- From day 7 on Kelmarsh and day 14 on Penmanshiel, handed every hour since the start, it leads
  the classical bar. No classical answer there reads both the farm and more than 47 hours of the
  turbine, so this is a hypothesis for a declared reading, not a result.
- Most of the gain carries to a farm never read (0.64 to 0.79 against the best answer without
  it). Whether the amount of data or the farm matters more is not separated here.
- Satellite series beside the turbines add nothing, and on Kelmarsh cost about 5 %.

**Limitations.** Two farms of one maker; one cut at 2020 for every start. Rules written before
the runs but not committed. Scaling the steps down with the series cost the smaller fits: about
9 % on Kelmarsh's folds, and likely the 0.80 edge on Penmanshiel, where both seeds were read at
5,900 steps (seed 1 at 8,000 reads 0.736 [0.711; 0.761] against the bar). The fits draw contexts of 47 to 720
hours and the main reading hands 47. One seed for the folds. Turbines and years held unread are
untouched.

## 2026-11-25 — declared before the run: classical answers that read a new turbine's own hours, and trees tuned as the forecaster's recipe will be

**Question.** Handed every hour since a turbine's start, the pilot's forecaster led the farm's
trees, which read 47 hours. Does it still lead once classical answers read the farm and those
hours too, on a new turbine and on a new farm? And what do the trees gain from tuning of the
kind the forecaster's recipe is about to get? This section declares one reading of the pilot's
own answers against new bars. No fit is run for it, and it claims nothing: it decides what the
next fits are for.

**Found since the pilot.** Penmanshiel's blade angle is unread in 2016 and 2017. Of its target
hours before 2020, 52 % lack one of the six operating signals; Kelmarsh's lack under 1 %. The
cells and the trees take only hours with all six, while the pilot's fits read every hour: of
its 430 series of Penmanshiel about 208 are in the cells' form. Its comparison of a farm's own
fit with the other farm's therefore mixes form with amount.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section |
| Cells | the pilot's, the first month of 2020 to 2022: Kelmarsh 2,907 windows over 31 starts, Penmanshiel 7,078 over 30. Every tree ends before 2020. The measure and its interval are the pilot's. |
| Machine | Mac (M1 Pro), processor only. Validation numbers. |
| Tried first | Every command below on the 2019 cells of Penmanshiel already read: the plain trees equal the pilot's, each correction answers the same cells. Twenty-four deliberate breakages of the new code, each caught by a test. |

**The classical answers.** Each is fitted on the farm's other turbines before 2020, the new
turbine's fold left out. Their settings were fixed before any was read on these cells.

| Answer | What it is |
|---|---|
| trees | the pilot's: 300 rounds at a rate of 0.1, at most 100,000 rows, each with all six signals |
| slow | 1,000 rounds at 0.03 |
| gaps | every row, with those that lack a signal, the gap left missing |
| both | every row with all six signals, of the farm's other turbines and of the other farm's |
| offset | the trees, plus the mean of their residuals on the new turbine's own hours so far, shrunk as if a day of hours with no residual had come first |
| ridge | the trees, plus a ridge of that residual on the trees' answer, the residual of the hour before and the six signals, every coefficient shrunk towards no correction. Of eleven penalties it takes, hour by hour, the one that answered the hours before best |
| boosted | the trees, plus small trees (100 rounds, depth 3) fitted once a day to the residuals on the trees' rows, once the trees have answered two days of the turbine's hours |

A residual is a reading less the trees' answer for an own hour that could have been a cell. A
correction reads only hours before its cell's; the small trees those before its cell's day.

**The bars.** A bar is read at the member that reads lowest on the table's cells, per farm,
which favours the bar.

- *Tuned*, against answers from 47 hours: trees, slow, gaps, both.
- *With the turbine's history*, against answers from every hour since the start: those four and
  the three corrections.
- *For a new farm*, against answers from every hour since the start: the pilot's bar without
  the farm, the other farm's trees (every unheld turbine of it before 2020, the pilot's
  settings) and the same three corrections of them.

If slow, gaps or both reads more than 2 % under the trees on a farm (the pooled point), the
three corrections are also computed on it for that farm and join the second bar; with more
than one such member, on the lowest.

**The reading.** Each farm apart, days 2, 7 and 14 pooled; the tables by day are read beside
and decide nothing. The pilot fitted each arm more than once: for a new turbine at its main
steps and at 8,000, for a new farm in two seeds and at 8,000 steps. A row is read on the fit
that reads lowest against the bar on that farm, which favours the forecaster.

| The forecaster's answer from every hour since the start, against the bar that reads those hours | What follows |
|---|---|
| New turbine: upper edge under 1.0 on both farms | it stays a candidate for the held-out reading |
| New turbine: point under 1.0 on both farms, an upper edge at 1.0 or above | open; the final recipe's reading decides |
| New turbine: point at 1.0 or above on either farm | the pilot's lead was the bar's handicap |
| New farm: the same three outcomes | the same, for the new farm |

*Plausibility, or stop and find the cause:* the plain trees of this run equal the pilot's on
every cell; each correction answers every cell the trees answer; against the plain trees and
the pilot's own bars, the pilot's answers read what the pilot's tables hold.

The answers from 47 hours against the tuned bar are read beside: the pilot already read a gap
there. The next fits, a screen of the recipe's steps, draws and corpus, are declared in a
section of their own after this reading. If neither row group leaves a candidate or an open
question, that section first says what a fit is still for.

**Predictions.** The sources are the cells tried: one fold of Penmanshiel in 2019, where the
trees are fitted on years in which 73 % of hours lack a signal, so they are weaker than here.

| | Prediction | From |
|---|---|---|
| The best correction against the trees, new turbine | 0.65 to 0.85 on both farms | the ridge on the cells tried: 0.656 [0.588; 0.720]; stronger trees should leave less to correct |
| The forecaster against the bar with the turbine's history | Kelmarsh 0.95 to 1.24, Penmanshiel 1.04 to 1.36: the third row | the pilot's 0.807 [0.762; 0.851] and 0.883 [0.847; 0.920] against the trees, divided by the row above; on the cells tried a shorter fit read 1.169 [1.012; 1.300] |
| The best correction against the other farm's trees | 0.40 to 0.60 | the cells tried: 0.424 [0.403; 0.441] |
| The forecaster against the new farm's bar | 0.67 to 0.85: a candidate | on the cells tried the zero-shot model read 1.033 [0.990; 1.112] against that bar; the pilot's new-farm fits read 0.646 to 0.744 against the zero-shot model on 47 hours, at most 0.767 at an upper edge |
| Slow, gaps and both against the trees | 0.95 to 1.04 each | the cells tried: 0.994, 0.963 and 1.034 |

**Limitations.** The corrections' settings are fixed, not tuned. The forecaster is not given
the same correction of its own residuals: that needs its answer for every own hour, which the
pilot's files do not hold. The bar's member is chosen on the cells read, and so is the pilot's
fit; the first favours the bar, the second the forecaster. Before this section was committed,
a reviewer of the code ran the trees and the ridge on four starts of two Kelmarsh turbines in
these years, to compare a ridge clipped to its fitted range with the one declared. One number
came of it, the difference between the two (1 to 2 % of the squared error); the ridge stays as
declared, and no answer of the forecaster was read.

## 2026-11-27 — measured: the forecaster against trees that read a turbine's own hours

**Question.** As declared above (2026-11-25): does the pilot's forecaster, handed every hour
since a turbine's start, still lead once the trees read those hours too, on a new turbine and on
a new farm?

**Conditions.** Declared at `35a22c6f7`. The pilot's answers, the cells of the first month of
2020 to 2022, every tree fitted before 2020, on the Mac's processor (M1 Pro). Validation numbers.
The plausibility rows held: the plain trees equal the pilot's on every cell, each correction
answers the cells the trees answer, and the pilot's rows against its own bars repeat its tables.
Both on Kelmarsh and gaps on Penmanshiel read more than 2 % under the trees, so their
corrections joined the bar with history, as declared.

**The declared rows.** Each farm's lowest fit, days 2, 7 and 14 pooled.

| | Kelmarsh | Penmanshiel | Row |
|---|---|---|---|
| New turbine, from the start, against the bar with history | 0.927 [0.891; 0.965] | 1.148 [1.111; 1.183] | the pilot's lead was the bar's handicap |
| New farm, from the start, against the new farm's bar | 0.532 [0.516; 0.558] | 0.577 [0.555; 0.604] | stays a candidate |

**The classical answers** against the trees (the other farm's trees for the last row).

| | Kelmarsh | Penmanshiel |
|---|---|---|
| slow / gaps / both | 0.982 / 0.991 / 0.964 | 0.989 / 0.970 / 1.024 |
| offset / ridge / boosted | 0.883 / 0.803 / 0.902 | 0.886 / 0.791 / 0.887 |
| the other farm's trees, ridge | 0.666 [0.615; 0.714] | 0.416 [0.396; 0.437] |

On a new turbine the forecaster's ratio of mean squared errors is 1.075 on Kelmarsh and 1.126
on Penmanshiel. By day it falls with the turbine's hours: 1.021, 0.903, 0.866 on Kelmarsh and
1.272, 1.121, 1.064 on Penmanshiel (days 2, 7, 14). Penmanshiel's turbines read 0.94 to 1.33.

**Found after the reading, and fixed.**

| Defect | Effect | Fix |
|---|---|---|
| Kelmarsh's blade angle, an operating condition every answer reads, cut at 3.7° by the robust score's bound: 11 % of its hours at the bound | pitching above rated wind read as blades at rest | both farms published again with the robust deviation floored (ADR-0086); the other signals keep their hourly means to the bit |
| The other farm's trees read the answered farm's hours in their own farm's units | the new farm's bar weaker than it is | the hours scored as the trees' farm scores them |

Read again on the fixed data, the classical side changes only where these reach. On Kelmarsh
the ridge reads 0.805 and both 0.938. The other farm's trees with the ridge read 0.390
[0.359; 0.427] on Kelmarsh and 0.253 [0.232; 0.275] on Penmanshiel against those trees alone.
The zero-shot model from the start reads 1.179 and 1.199 against the new farm's bar, where it
read 0.945 and 1.028: that bar is now 17–25 % stronger. Every row of Penmanshiel that reads
nothing of Kelmarsh repeats to the digit, and its new-turbine row stands at 1.148. The pilot's
fits that read Kelmarsh cannot be answered again: the card kept no adapters. So the new-farm
row and Kelmarsh's new-turbine row are read again on new fits (the next section).

**Where the forecaster trails, read after the reading (post hoc).** On a new turbine against the
bar with history, each cell's error by the size of the hour's change in its target:

| Fifth of the hour's change | 1 (calmest) | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Kelmarsh | 0.84 | 0.90 | 1.03 | 0.96 | 1.18 |
| Penmanshiel | 0.95 | 0.99 | 1.09 | 1.12 | 1.17 |

The largest fifth holds 52 % and 57 % of the bar's loss. Neither side misses a level: the mean
signed error is near nought on every day. Per temperature the forecaster trails on the six that
follow load and pitch: stator (1.43, 1.52), transformer (1.92, 1.50), three pitch motors
(1.26–1.33, 1.63–1.66) and hub (1.49, 1.40). It leads on the controller's and the top box's
(0.62–0.80). The pilot's lead from the start came from knowing the turbine's level, which the
ridge gives the trees within a day; what remains is the response to the hour's load.

**Predictions against outcomes.**

| Prediction | Outcome | Why missed |
|---|---|---|
| best correction 0.65–0.85 | 0.803, 0.791 | — |
| new turbine: Kelmarsh 0.95–1.24, Penmanshiel 1.04–1.36 | 0.927, 1.148 | Kelmarsh: derived from the main fit, while the row reads the lowest (0.745 / 0.803 = 0.928) |
| the other farm's correction 0.40–0.60 | 0.666, 0.416 | Kelmarsh: carried over from a trial on Penmanshiel alone, and the units' defect |
| new farm 0.67–0.85 | 0.532, 0.577 | a gain on 47 hours carried over to the rung from the start; the bar's defect |
| tuned members 0.95–1.04 | 0.964–1.024 | — |

**Conclusions.**

1. On a new turbine of a known farm, the pilot's forecaster no longer leads once the trees are
   corrected by the turbine's own hours: it trails on Penmanshiel, and on Kelmarsh leads by the
   declared measure but trails in the mean squared error. Its lead from the start was the bar's
   handicap.
2. The gap lies in the hours of largest change and the temperatures that follow load, not in
   level.
3. The new farm's lead does not stand as read: its bar was weakened by the units' defect, and its
   answers read the cut blade angle.
4. Two data defects reached every reading of the farms' conditions; both are fixed at the
   publication and in the trees.

**Limitations.** The bar's member and the forecaster's fit were each chosen on these cells. The
forecaster was not given the corrections the bar was. The post hoc split was read on the first
reading's answers, before the fixes. Before this reading was declared, a reviewer of the code
ran the trees and the ridge on four starts of Kelmarsh (disclosed above).

## 2026-11-27 — declared before the run: a screen of the forecaster's recipe on the fixed publications

**Question.** On a new turbine of a known farm the forecaster trails the trees corrected by the
turbine's own hours (the section above). This screen fits one change of the recipe at a time:
more steps, complete hours, a larger adapter, draws of 47 hours, the other farm beside. On fold
0 it chooses the recipe, its steps and its switches, and reads where the forecaster still
trails. It also fits the new farm's answers again on the fixed publications. Whether the gap is
the recipe's is decided on every fold, in a run declared later. This section claims nothing.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; publications Kelmarsh `f147f8b1…`, Penmanshiel `f12c42c9…`. The rules below are applied by reading scripts kept with the run's files. |
| Cells | the first month of 2020 to 2022 rebuilt on those publications (Kelmarsh 2,907 windows over 31 starts, Penmanshiel 7,078 over 30). A new turbine is read on fold 0 (Kelmarsh 1; Penmanshiel 01 and 08), a new farm on every turbine. Every fit and tree ends before 2020. The measure and its interval are the pilot's. |
| Machines | tier M: two sessions on a Colab card (RTX PRO 6000), four compiled fits at once (1.7 times as fast as uncompiled, timed on this card); the reading on the Mac (M1 Pro). Validation numbers. |
| Tried first | a fit of 20 steps of each new arm on the Mac, every cell answered from a kept adapter; the reading run whole on stand-in answers of known ratios, which it returns |

**The fits.** Seeds 1 and 2; adapters of rank 8 at a constant rate of 10⁻⁴; batch 128; draws of
47 to 720 hours; 64,000 steps, the adapters kept every 8,000 and each answered.

| Arm | Read on | What it changes |
|---|---|---|
| s | a new turbine | nothing: the pilot's recipe, longer |
| sf | a new turbine (Penmanshiel) | spans cut from hours with all six signals (Kelmarsh lacks under 1 %) |
| r64 | a new turbine | adapters of rank 64 |
| c47 | a new turbine | every draw exactly 47 hours |
| b | a new turbine | every unheld turbine of the other farm beside |
| o | a new farm | the other farm's unheld turbines alone |
| of | a new farm (Kelmarsh) | o from hours with all six signals |

**Rules.** An arm's value on a farm and rung is the mean over its seeds of the log ratio against
the zero-shot model on the same cells.

- *Plausibility, or stop and find the cause.* On Penmanshiel, whose data did not change, s in
  seed 1 at 8,000 steps reads within 0.03 of the pilot's fit of 8,000 steps against the trees on
  fold 0, from every hour since the start: the same recipe, compiled. Every fit reaches its
  steps with its adapters kept, finite losses, and its last five logged losses under its first
  five (checked on the records the card returns). Every cell is answered, or the reading
  refuses.
- *Plateau.* On each farm and rung, the fewest steps within 2 % of the arm's best kept adapter.
  Under a constant rate a curve can rise 2–3 % between kept adapters (the pilot's dose of rank 8
  at 3·10⁻⁴: 0.725, then 0.746), so a plateau is read against the best, not the previous one.
  The longest fit reading more than 2 % above the best is named as harm.
- *A switch* is adopted where it leads its base by 3 % or more with both seeds on the same side
  in a test, and trails by 3 % or more, both seeds on the same side, in none. Seed 2 against
  seed 1 read 0.982 [0.961; 1.001] and 1.038 [1.019; 1.057] in the pilot, so 3 % with both
  seeds agreeing is above one seed's noise. Each arm is read at its own plateau, which can lie
  up to 2 % above its best: the cheaper point is chosen on purpose.
- *Tests*, both rungs unless named: sf against s on Penmanshiel; r64 against s and b against s
  on both farms; c47 against s on both farms, on 47 hours alone; of against o on Kelmarsh.
- *The recipe.* For a new turbine, s with each adopted switch among sf, r64 and b; its steps are
  the largest plateau of those arms over both farms and rungs. If c47 is adopted, the rung from
  47 hours is answered by c47, at its largest plateau over both farms. Switches adopted together
  are first fitted together in the final recipe's run; here each is read apart. For a new farm,
  of on Kelmarsh if adopted, else o; its steps are the largest plateau over both farms and
  rungs. An answer is the mean of the two seeds.

**Readings,** each farm apart, days 2, 7 and 14 pooled, all descriptive.

- The curves, the switches and the recipe, by the rules.
- Each arm at its plateau: from every hour since the start against the bar with history; from
  47 hours against the tuned trees; a new farm's arms against the new farm's bar.
- Where the gap lies, for the recipe's arms: the ratio of mean squared errors per temperature,
  for the six that follow load and pitch against the rest, and per fifth of the hour's change,
  as in the section above.

The forecaster's answers on its own hours, corrected as the trees' are, and the new farm's
verdict on them, are declared in a section of their own before that run.

**Predictions.** Where an interval was read before, the range comes from it; other rows name
what they rest on.

| | Prediction | From |
|---|---|---|
| s's plateau, each farm and rung | 16,000 to 48,000 steps | the pilot's losses still falling at 8,000 steps; 4,400 to 8,000 steps took 7.8 % off on Kelmarsh, 8,000 to 11,200 1.6 % on Penmanshiel |
| sf against s, each rung | 0.90 to 1.00: adopted or level | judgement: the pitch motors trail by 1.63–1.66 on Penmanshiel, whose fits read half their hours without the blade angle, and by 1.26–1.33 on Kelmarsh |
| r64 against s | 0.97 to 1.03: not adopted | rank 64 against 8 at 10⁻⁴ in the pilot's dose, one seed: 1.00, 0.99, 1.03, 1.06 from 1,000 to 8,000 steps |
| b against s | 0.95 to 1.03: not adopted | a farm's fit against the other farm's in the pilot: 1.012 [0.986; 1.039] and 0.882 [0.865; 0.899]; the trees with the other farm beside: 0.938 and 0.992 |
| c47 against s, 47 hours | 0.90 to 1.02 | no earlier reading |
| A new turbine, s at its plateau against the bar with history | Kelmarsh 0.82 to 0.97, Penmanshiel 1.02 to 1.18 | each farm's lowest pilot fit on every fold, 0.927 [0.891; 0.965] and 1.148 [1.111; 1.183], less up to 8 % from steps; Kelmarsh's read on the cut blade angle; fold 0 alone may lie outside (Penmanshiel's turbines 0.94–1.33) |
| A new farm, o at its plateau against the new farm's bar | 0.64 to 0.71 | the lowest of the pilot's new-farm fits, 0.516–0.558 and 0.555–0.604, times the bar's strengthening read on the zero-shot model (1.25, 1.17) |

**Limitations.** Fold 0 holds one turbine of Kelmarsh and two of Penmanshiel, so the switches are
read with the width of those cells. The plateaus, the switches and the new farm's arm are chosen
on the cells these readings read, which favours the forecaster as the bar's best member favours
the bar. Compiled fits are not bit-identical to the pilot's; the plausibility row bounds the
difference. The new farm's cells were read before. Both farms are of one maker.

## 2026-11-28 — measured: fitted eight times longer, the forecaster leads the trees with a turbine's history on fold 0

**Question.** As declared above (2026-11-27): which change of the recipe helps on fold 0, where
do the steps saturate, and where does the forecaster still trail?

**Conditions.** Declared at `cd2785b9d`. Two sessions on one Colab card each (RTX PRO 6000),
four compiled fits at once: 5.7 and 4.6 hours, the card 98–99 % busy. Results archives
`0383b7e0…` and `1a6be9cf…`, each fit's adapters kept. The reading on the Mac. Validation
numbers, tier M.

*Plausibility.* Every fit reached 64,000 steps with eight adapters kept, finite losses and a
falling loss (per fit, the first five logs' mean 0.071–0.127, the last five's 0.060–0.104). Every cell was answered. On
Penmanshiel, s in seed 1 at 8,000 steps reads 0.799 against the trees on fold 0, against the
pilot's 0.784: within the declared 0.03.

**The curves**, each arm against the zero-shot model on the same cells, the mean of two seeds.

| | Rung | 8,000 | 16,000 | 32,000 | 48,000 | 64,000 | Plateau, its value |
|---|---|---|---|---|---|---|---|
| s, Kelmarsh | from the start | 0.520 | 0.473 | 0.429 | 0.409 | 0.389 | 64,000, 0.389 |
| s, Kelmarsh | 47 hours | 0.583 | 0.530 | 0.504 | 0.501 | 0.476 | 40,000, 0.485 |
| s, Penmanshiel | from the start | 0.517 | 0.477 | 0.444 | 0.402 | 0.406 | 48,000, 0.402 |
| s, Penmanshiel | 47 hours | 0.645 | 0.599 | 0.558 | 0.533 | 0.526 | 40,000, 0.529 |
| c47, Kelmarsh | 47 hours | 0.524 | 0.471 | 0.418 | 0.408 | 0.385 | 64,000, 0.385 |
| c47, Penmanshiel | 47 hours | 0.570 | 0.546 | 0.485 | 0.456 | 0.458 | 56,000, 0.443 |
| o, Kelmarsh | from the start | 0.609 | 0.558 | 0.532 | 0.505 | 0.482 | 56,000, 0.484 |
| o, Penmanshiel | from the start | 0.554 | 0.547 | 0.528 | 0.511 | 0.497 | 56,000, 0.503 |

From 8,000 steps to the plateau s loses 17–25 % of its ratio, and Kelmarsh's curve from the
start still falls at 64,000. c47 on Penmanshiel rises 3 % past its best by 64,000 steps, which
the rules name as harm; so does c47 read from the start, a rung it is not fitted for.

**The switches**, each arm at its plateau against its base at its own, the mean of two seeds
(each seed).

| Switch | Kelmarsh | Penmanshiel | Read |
|---|---|---|---|
| complete hours (sf), 47 hours / from the start | | 1.058 (1.076, 1.039) / 1.026 | not adopted: trails on 47 hours |
| rank 64 (r64), 47 hours / from the start | 1.035 / 1.030 | 0.999 / 1.053 (1.045, 1.062) | not adopted: trails |
| draws of 47 hours (c47), 47 hours | 0.794 (0.805, 0.784) | 0.837 (0.849, 0.825) | **adopted** |
| the other farm beside (b), 47 hours / from the start | 1.027 / 1.065 (1.034, 1.096) | 0.967 (0.994, 0.940) / 0.979 | not adopted: trails on Kelmarsh |
| complete hours for a new farm (of), 47 hours / from the start | 1.049 (1.063, 1.035) / 1.035 | | not adopted: trails |

The recipe: s at 64,000 steps, and c47 at 64,000 for the 47-hour rung. For a new farm: o at
56,000.

**The recipe against the bars**, fold 0 (descriptive: fold 0 chose the recipe).

| | Kelmarsh | Penmanshiel |
|---|---|---|
| s from the start, against the bar with history | 0.686 [0.652; 0.728] | 0.839 [0.799; 0.883] |
| the same, the ratio of mean squared errors | 0.670 | 0.736 |
| the same, each seed alone | 0.748, 0.741 | 0.895, 0.901 |
| c47 from 47 hours, against the tuned trees | 0.742 [0.700; 0.790] | 0.848 [0.801; 0.896] |
| o from the start, against the new farm's bar | 0.531 [0.506; 0.559] | 0.564 [0.535; 0.592] |

The other arms at their own plateaus, the mean of two seeds (descriptive):

| | Kelmarsh | Penmanshiel |
|---|---|---|
| s from 47 hours, against the tuned trees | 0.947 | 0.991 |
| r64 / b / sf from the start, against the bar with history | 0.673 / 0.720 / — | 0.825 / 0.813 / 0.846 |
| r64 / b / sf from 47 hours, against the tuned trees | 0.923 / 0.972 / — | 0.940 / 0.945 / 1.039 |
| of from the start, against the new farm's bar | 0.554 | — |

**Where the gap lies**, s at 64,000 from the start against the bar with history:

| | Kelmarsh | Penmanshiel |
|---|---|---|
| the six temperatures that follow load and pitch | 0.96 | 1.17 |
| the other eleven | 0.55 | 0.56 |
| fifths of the hour's change, calmest to largest | 0.29, 0.54, 0.72, 0.73, 0.74 | 0.78, 0.73, 0.81, 0.77, 0.71 |

The forecaster now leads in the hours of largest change on both farms, where the pilot trailed
(1.18 and 1.17). On Penmanshiel it still trails on the pitch motors (1.20–1.29), the transformer
(1.44), the hub (1.18) and the stator (1.07); on Kelmarsh on the hub (1.24), one pitch motor
(1.14) and the transformer (1.11).

**Predictions against outcomes.**

| Prediction | Outcome | Why missed |
|---|---|---|
| s's plateau 16,000 to 48,000 | 40,000 to 64,000; Kelmarsh still falling | the pilot's gain from 4,400 to 8,000 steps, carried over, understated a curve this long |
| sf 0.90 to 1.00 | 1.058, 1.026 | the hours without the blade angle did not hold the fits back |
| r64 not adopted | not adopted | — |
| b not adopted | not adopted | — |
| c47 0.90 to 1.02 | 0.794, 0.837 | no earlier reading; a 47-hour adapter gains more than judged |
| s against the bar with history: Kelmarsh 0.82–0.97, Penmanshiel 1.02–1.18 | 0.686, 0.839 at the recipe's 64,000 (0.830 at Penmanshiel's plateau) | the steps' gain assumed at most 8 %, it is 21–25 %; the mean of two seeds takes 7–8 % more |
| o against the new farm's bar 0.64–0.71 | 0.531, 0.564 | the steps, and the seeds' mean, as above |

**Conclusions.**

1. The forecaster trailed the trees with a turbine's history because it was fitted too short:
   at 64,000 steps, the mean of two seeds leads that bar on fold 0 by 16–31 %, and a single seed
   leads too.
2. Draws of exactly 47 hours make the 47-hour rung's adapter: it leads the tuned trees by 15–26 %.
3. A larger adapter, complete hours and the other farm beside do not help on both farms: the
   other farm beside leads Penmanshiel's 47-hour rung (0.967) but trails Kelmarsh's from the
   start (1.065).
4. The lead is smallest on the temperatures that follow load and pitch (0.96 on Kelmarsh), and
   on Penmanshiel the forecaster trails there (1.17); in the hours of change it now leads.
5. On a new farm, fitted longer, the forecaster leads the corrected bar by 44–47 %.

**Limitations.** Fold 0 holds one turbine of Kelmarsh and two of Penmanshiel, and chose the
plateaus and switches it is read on. The recipe's answer is the mean of two seeds, the bar a
single fit. Kelmarsh's curve had not saturated. The predictions of s's plateau and of s and o against
their bars missed on the forecaster's side, by the steps and, for s and o, the mean of the
seeds; c47 beat its judged range; sf missed the other way; r64 and b held.

## 2026-11-28 — declared before the run: the recipe on every fold, and the forecaster corrected by a turbine's own hours

**Question.** On fold 0 the recipe the screen chose led the trees with a turbine's history (the
section above). Does it lead on the folds that did not choose it, from every hour since the
start and from 47 hours? On a new farm, does it lead the new farm's bar once it is given the
same correction by the turbine's own hours as the trees? And do the steps saturate on fold 0
within twice as many?

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications and cells of the screen. The rules below are applied by reading scripts kept with the run's files. |
| Fits | the recipe, s (draws of 47 to 720 hours) for answers from the start and c47 (draws of exactly 47 hours) for the 47-hour rung: rank 8, a constant rate of 10⁻⁴, 64,000 steps, seeds 1 and 2, on Kelmarsh's folds 1 to 3 and Penmanshiel's 1 to 4; fold 0's and the new farm's fits are the screen's. s128: fold 0, seed 1, 128,000 steps kept every 16,000. |
| Answers | every cell of every turbine by its fold's fit, at each kept adapter; the answer is the mean of the two seeds. Every own hour before each start's last cell (Kelmarsh 78,019 windows, Penmanshiel 192,004) by s at 64,000 and by o at 56,000. |
| Machines | tier M: two sessions on a Colab card (RTX PRO 6000), four compiled fits at once; the reading and the corrections on the Mac. Validation numbers. |
| Tried first | a fit of 20 steps of each of Kelmarsh's four folds on the Mac, every turbine's cells and own hours answered by the fits together; the reading, with the corrections, run whole on stand-in answers |

**The correction.** Each seed's answer for a cell is corrected by its own residuals on the
turbine's hours before the cell, exactly as the trees' are: an offset, a ridge and small trees.
The corrected answer is the mean of the two seeds' corrections. One correction is fixed before
the run: the ridge, the trees' best on both farms. The other two are read beside it, for s and
for o.

**The declared rows**, each farm apart, days 2, 7 and 14 pooled.

| Row | Answer | Against | Cells |
|---|---|---|---|
| 1. A new turbine, from the start | s at 64,000 | the bar with history | folds 1 to 3 and 1 to 4 |
| 2. A new turbine, 47 hours | c47 at 64,000 | the tuned trees | the same |
| 3. A new farm, from the start | o at 56,000 with the ridge | the new farm's bar | every turbine |

| Each row on both farms | What follows |
|---|---|
| upper edge under 1.0 on both | a candidate for the held-out reading |
| point under 1.0 on both, an upper edge at 1.0 or above | open: the held-out reading's declaration names it as uncertain |
| point at 1.0 or above on either | no lead: the rung is no candidate |

*Plausibility, or stop and find the cause;* the reading checks each and stops on a breach.
Fold 0's answers, from the screen's adapters, agree with the screen's within 0.001 on every cell
at every kept adapter. Every fit reaches the steps its record names with its adapters kept,
finite losses, and its last five logged losses under its first five. Every cell and every own
hour is answered (the card refuses otherwise). Each correction answers every cell its answer
answers.

**Read beside** (descriptive): rows 1 and 2 on every fold; s with each of its corrections against
the bar with history, and each against s plain; o plain against the new farm's bar, and o's
ridge against o; s from 47 hours against the tuned trees; the curves of s on every fold, and of
s128 on fold 0, against the zero-shot model; where the gap lies, per temperature and per fifth
of the hour's change, on every fold and on the folds other than 0.

**Predictions.**

| | Prediction | From |
|---|---|---|
| Row 1 | Kelmarsh 0.55 to 0.84, Penmanshiel 0.68 to 1.02: a candidate, open or no lead, as Penmanshiel decides | fold 0's 0.652–0.728 and 0.799–0.883, each edge moved out by 15 %: the pilot's turbines spread from 0.94 to 1.33 around 1.15 on Penmanshiel, and pooling three or eight turbines narrows that (judgement) |
| Row 2 | Kelmarsh 0.60 to 0.91, Penmanshiel 0.68 to 1.03: a candidate, open or no lead, as Penmanshiel decides | fold 0's 0.700–0.790 and 0.801–0.896, widened alike |
| Row 3 | 0.46 to 0.59: a candidate | o plain, 0.506–0.559 and 0.535–0.592, times the ridge's take below |
| The ridge against s plain, and against o plain | 0.90 to 1.00 | judgement: the forecaster already reads the turbine's level, which is what the corrections mostly gave the trees (the trees' ridge 0.79–0.81) |
| s128 at 128,000 against 64,000, fold 0 from the start | 0.91 to 1.03 on each farm | the screen's doublings from 8,000 to 64,000 took 9.0, 9.3 and 9.3 % off on Kelmarsh and 7.7, 6.9 and 8.6 % on Penmanshiel; one more takes at most the last's (judgement), and a curve can rise 2–3 % between kept adapters |

**Limitations.** Kelmarsh's folds 1 to 3 are three turbines and Penmanshiel's 1 to 4 eight. The
new farm's steps and arm were chosen on the cells row 3 reads. Each bar is read at its member
that reads lowest on the cells of its table, which favours the bar. The recipe's answer is the
mean of two seeds, the bar a single fit. The screen's predictions of the steps' gain missed on
the forecaster's side, so rows 1 to 3 may be pessimistic too. A rehearsal of the held-out
reading on a cut at 2022 is declared after this run.

## 2026-11-28 — measured: the recipe leads the trees on the folds that did not choose it; the turbine's own hours add nothing to it

**Question.** As declared above: does the recipe lead on the folds that did not choose it, from
the start and from 47 hours; does a new farm's answer lead its bar once corrected by the
turbine's own hours; do the steps saturate on fold 0 within 128,000?

**Conditions.** Declared at `654cad415`. Two sessions on one Colab card each (RTX PRO 6000), four
compiled fits at once: 5.7 and 6.5 hours, the card 97–98 % busy. Results archives `5054bc6f…`
and `b3e2ef5a…`, each fit's adapters kept. The corrections and the reading on the Mac, 22
minutes. Validation numbers, tier M.

*Plausibility.* All 30 fits reached their steps with every adapter kept, finite losses and a
falling loss (the first five logs' mean 0.069–0.127, the last five's 0.057–0.104). Each record
names the declared arm, rank, rate, steps and seed, and none was fitted on a turbine it answers.
Every cell and every own hour was answered. Fold 0's answers equal the screen's on every cell at
every kept adapter (largest difference 0). Each correction answers every cell its answer
answers. A script that shares no reading code computed rows 1 and 2 again from the cells: equal
to the third decimal. The new farm's bar leaves out three answers fitted on the turbine's own
hours, which cover a third to two thirds of the cells; there each reads 2.3–4.8 times the loss
of the member kept.

**The declared rows**, the mean of two seeds, days 2, 7 and 14 pooled, an interval over starts.

| Row | Kelmarsh (3 turbines) | Penmanshiel (8 turbines) | Outcome |
|---|---|---|---|
| 1. s from the start, against the bar with history | 0.721 [0.686; 0.763] | 0.837 [0.806; 0.866] | candidate |
| 2. c47 from 47 hours, against the tuned trees | 0.728 [0.672; 0.782] | 0.875 [0.837; 0.917] | candidate |
| 3. o with the ridge, from the start, against the new farm's bar | 0.543 [0.518; 0.571] | 0.561 [0.534; 0.588] | candidate |

Read beside (descriptive), geometric means of window ratios as the rows:

| | Kelmarsh | Penmanshiel |
|---|---|---|
| rows 1 / 2 on every fold | 0.712 / 0.731 | 0.837 / 0.858 |
| row 1, each seed alone | 0.764, 0.786 | 0.897, 0.923 |
| row 1 per turbine | 0.67–0.80 | 0.69–0.93 |
| row 2 per turbine | 0.65–0.81 | 0.46 and 0.54 (turbines 02, 14); 1.01–1.12 (the other six) |
| rows 1 / 2, each turbine weighted alike, an interval over turbines | 0.722 / 0.728 (three turbines) | 0.837 [0.779; 0.889] / 0.874 [0.671; 1.064] |
| row 1 on days 2 / 7 / 14 | 0.790 / 0.690 / 0.691 | 0.966 / 0.805 / 0.757 |
| s from 47 hours, against the tuned trees | 0.894 | 1.019 |
| o plain, against the new farm's bar | 0.531 [0.506; 0.559] | 0.564 [0.535; 0.592] |

On Penmanshiel's turbines 02 and 14 the trees with history read 0.58–0.59 of the tuned trees' mean
squared error, on the other six 0.90–0.97: the two likely depart from what the trees learnt on the
fleet, which the forecaster reads from its 47 hours.

**The corrections by the turbine's own hours**, folds other than 0 (o on every turbine).

| Kelmarsh / Penmanshiel | Offset | Ridge | Small trees |
|---|---|---|---|
| on the trees, against the trees plain | 0.897 / 0.900 | 0.815 / 0.808 | 0.914 / 0.912 |
| on s, against s plain | 0.998 / 1.004 | 1.002 / 1.018 [1.006; 1.030] | 1.184 / 1.179 |
| on s, against the bar with history | 0.720 / 0.840 | 0.723 / 0.852 | 0.854 / 0.986 [0.943; 1.028] |
| on o, against o plain | — | 1.023 [1.011; 1.035] / 0.995 | — |

**The steps.** Pooled over every fold, s's curves against the zero-shot model fall to
56,000–64,000 steps: from the start, each seed 0.52 → 0.41–0.42 on Kelmarsh, 0.54–0.55 → 0.41–0.42
on Penmanshiel; from 47 hours 0.60 → 0.50 on Kelmarsh and 0.65 → 0.53–0.54 on Penmanshiel. s128 on
fold 0, one seed, each kept adapter against its own at 64,000:

| | 32,000 | 48,000 | 80,000 | 96,000 | 112,000 | 128,000 |
|---|---|---|---|---|---|---|
| Kelmarsh, s from the start | 1.078 | 1.049 | 1.071 | 0.975 | 1.037 | 0.975 |
| Kelmarsh, s from 47 hours | 1.073 | 1.073 | 1.018 | 1.016 | 1.018 | 1.006 |
| Penmanshiel, s from the start | 1.034 | 0.957 | 0.932 | 0.890 | 0.895 | 0.898 |
| Penmanshiel, s from 47 hours | 1.024 | 0.994 | 0.940 | 0.923 | 0.946 | 0.922 |

At 128,000, from the start, s128 reads 0.379 and 0.371 of the zero-shot model.

**Where the gap lies**, s from the start against the bar with history, the ratio of mean squared
errors, folds other than 0 (every fold in brackets):

| | Kelmarsh | Penmanshiel |
|---|---|---|
| the six temperatures that follow load and pitch | 1.09 (1.06) | 1.08 (1.10) |
| the other eleven | 0.63 (0.61) | 0.69 (0.66) |
| the pitch motors / the hub / the transformer | 1.19–1.25 / 1.17 / 1.21 | 1.32–1.34 / 1.10 / 0.80 |
| fifths of the hour's change, calmest to largest | 0.72, 0.75, 0.67, 0.77, 0.84 | 0.75, 0.79, 0.88, 0.86, 0.79 |

From 47 hours the gap is wider: on the folds other than 0, c47 reads 1.35 and 1.47 of the tuned
trees' mean squared error on the six, and per turbine 1.00–1.75 on the six and 0.39–1.18 on the
rest. The trees read nothing the forecaster is not handed: the channel's 47 hours, the power's
last day and the six operating conditions of the forecast hour all lie within its context and
covariates.

After the reading, the forecaster was blended with the bar's lowest member, the weights chosen on
fold 0: for the forecaster 0.6 on Kelmarsh's six, 0.4 on Penmanshiel's, 0.8 on the rest of both.
On the other folds the blend reads 0.650 [0.624; 0.680] and 0.723 [0.704; 0.738] against the bar
with history; an even blend 0.697 and 0.756. This was not declared; it is a lead for a
declaration.

**Predictions against outcomes.**

| Prediction | Outcome | Why missed |
|---|---|---|
| Row 1: Kelmarsh 0.55–0.84, Penmanshiel 0.68–1.02 | 0.721, 0.837 | — |
| Row 2: Kelmarsh 0.60–0.91, Penmanshiel 0.68–1.03 | 0.728, 0.875 | — |
| Row 3: 0.46–0.59 | 0.543, 0.561 | — |
| The ridge against s and o plain: 0.90–1.00 | s 1.002, 1.018; o 1.023, 0.995 | the forecaster keeps no offset from the turbine's level (0.998, 1.004), half the ridge's take on the trees; its other terms add nothing, or harm |
| s128, 128,000 against 64,000 from the start: 0.91–1.03 | Kelmarsh 0.975, Penmanshiel 0.898 | one more doubling was judged to take at most the screen's last (8.6 %); Penmanshiel's 64,000 lies above its 48,000 (0.957), and its curve fell to 96,000 |

**Conclusions.**

1. The recipe carries to the turbines that did not choose it: from the start it leads the trees
   with a turbine's history by 28 % and 16 %, on every turbine of both farms.
2. From 47 hours it leads the tuned trees by 27 % and 13 %, a candidate by the declared rule; on
   Penmanshiel the lead is carried by two turbines of eight, the trees lead or tie on the other
   six, and an interval over turbines reaches 1.064.
3. The turbine's own hours add nothing to the forecaster, or harm it by up to 2 %; it already reads
   the turbine's level from its context, and small trees on its residuals cost 18 %. The recipe
   takes no correction, and a new farm's answer is o plain.
4. The forecaster still trails the trees on the six temperatures that follow load and pitch,
   without missing an input the trees read; blended with them after the reading, it gains a
   further 10–14 %.
5. On fold 0 Penmanshiel's steps level by 96,000: 128,000 reads 0.90 of 64,000 and 0.94 of 48,000
   (one seed). Kelmarsh's gain, 2.5 % from the start and none from 47 hours, lies within the 3–9 %
   its curve moves between kept adapters.

**Limitations.** The intervals are over starts; Kelmarsh's folds 1 to 3 are three turbines and
Penmanshiel's eight, and the turbines differ more than the starts. The recipe's answer is the mean
of two seeds, the bar a single fit read at its member that reads lowest. The new farm's steps and
arm were chosen on the cells row 3 reads, and its answer became o plain after this reading. s128
is one seed on fold 0. The blend's form was chosen after the reading, its weights on fold 0 (one
turbine on Kelmarsh), and its partner is the bar's member chosen on every fold. Two of five
predictions missed: the ridge took less than judged, and Penmanshiel's steps paid more.

## 2026-11-28 — declared before the run: does the forecaster follow the forecast hour's conditions?

**Question.** Read after the run above, the forecaster's loss to the trees on the six temperatures
that follow load and pitch grows with the change of power from the last hour to the forecast hour
(descriptive: from 0.98 to 1.21 on Kelmarsh and from 0.92 to 1.34–1.49 on Penmanshiel, from the
calmest fifth to the largest). Does it make less of the forecast hour's conditions than the trees
do, or as much, but map them less well?

**Conditions.** The adapters kept by the run above: s seed 1 from the start and c47 seed 1 from 47
hours, at 64,000 steps, each fold's own. The farm's trees as fitted for the bars
(`_folds_until2020`). Each answers the cells of the run above twice: as before, and with the last
hour's six conditions handed for the forecast hour's (`--held`), nothing else changed and the
trees not fitted again. On the Mac. Validation numbers.

**The measure.** On the folds other than 0, on the six and on the other eleven: each answer's mean
squared error held over plain, on the cells both answer; the share log(the forecaster's) /
log(the trees'), on every hour and on the two fifths of the largest change of power.

| Share on the six, both farms and both answers | What follows |
|---|---|
| under 0.5 | the forecaster makes less of the hour's conditions: the next arm forecasts what the trees leave (their residual) |
| 0.8 or over | it reads them as the trees do and maps them less well: the next arm is handed the trees' answer as a known covariate |
| between, or the farms or answers disagree | both arms go to the rehearsal |

**Prediction.** A share of 0.3 to 0.7 on the six, by judgement: the loss to the trees is near
nought in the calmest fifth, where the conditions hardly move, and grows with their change, which
neither cause alone rules out.

**Limitations.** One seed; the trees are the farm's base trees, not the bars' members; the share
compares two answers whose plain losses differ.

## 2026-11-29 — measured: the forecaster gains from the forecast hour's conditions what the trees gain; the gap on the six lies there on Kelmarsh and elsewhere on Penmanshiel

**Question.** As declared above: does the forecaster make less of the forecast hour's conditions
than the trees, or as much, but map them less well?

**Conditions.** Declared at `9814e188c`, run at that commit on the Mac (M1 Pro, MPS, fp32; the
trees on the CPU): 34 minutes. Validation numbers. The plain answers are the run's above. The
held trees were fitted again, which the declaration did not say; fitted again plain, they equal
the cells' trees (`_folds_until2020`) on every cell of both farms, so only the hour handed
differs.

**The declared share**, folds other than 0, each answer's mean squared error held over plain on
the cells all four answer, and log(the forecaster's) / log(the trees'):

| | Forecaster | Trees | Share | In the largest two fifths of power's change |
|---|---|---|---|---|
| Kelmarsh, s from the start, the six | 2.84 | 3.36 | **0.86** | 0.86 |
| Kelmarsh, c47 from 47 hours, the six | 2.42 | 3.36 | **0.73** | 0.69 |
| Penmanshiel, s from the start, the six | 3.79 | 4.41 | **0.90** | 0.86 |
| Penmanshiel, c47 from 47 hours, the six | 3.04 | 4.41 | **0.75** | 0.73 |
| Kelmarsh, s / c47, the other eleven | 3.58 / 2.96 | 2.54 | 1.37 / 1.16 | 1.24 / 1.01 |
| Penmanshiel, s / c47, the other eleven | 3.34 / 2.62 | 2.20 | 1.53 / 1.22 | 1.51 / 1.17 |

By the geometric mean of window ratios, the shares on the six are 0.81 and 0.79 for s and 0.66
and 0.67 for c47; per turbine 0.73–0.84 for s and 0.61–0.73 for c47.

**Outcome.** s reads 0.8 or over on both farms, c47 between 0.5 and 0.8: the answers disagree,
so by the rule both arms go to the rehearsal — the forecaster forecasting what the trees leave,
and the forecaster handed the trees' answer as a known covariate.

**Read after the run: what the share measures.** With the hour held, the two answers are nearly
level on the six, so the share is set mostly by the gap between their plain losses, not by how
much each reads the conditions. Read instead by each answer's gain from the hour's conditions
(held less plain mean squared error), and by the gap with the hour held (descriptive):

| The six | Plain, forecaster / trees | Held, forecaster / trees | Gain, forecaster / trees |
|---|---|---|---|
| Kelmarsh, s / c47 | 1.13 / 1.41 | 0.95 / 1.02 | 0.88 / 0.85 |
| Penmanshiel, s / c47 | 1.21 / 1.61 | 1.04 / 1.11 | 0.99 / 0.96 |
| Penmanshiel, s / c47, the largest two fifths of change | 1.41 / 1.94 | 1.06 / 1.11 | 1.00 / 0.99 |

On the other eleven the forecaster gains 0.92–1.06 of the trees' gain and leads them held or not
(plain 0.54–0.76, held 0.81–0.90). c47 gains what s gains; its smaller share comes from its larger
plain loss.

**Where Penmanshiel's gap lies, read after the run** (s seed 1 against the farm's base trees,
the hour held, folds other than 0; descriptive). It is spread over every turbine (1.00–1.09) and
lies on the pitch motors (1.05–1.06), the stator (1.03) and the transformer (1.02); on the hub the
forecaster leads (0.84). It is no matter of level: a turbine's, start's and temperature's mean
error carries 6–7 % of either answer's squared error, and the offset by own hours takes 1.5 % off
the forecaster's. It is no matter of the data's form: on fold 0, complete hours read 1.09 of the
trees on the six, the recipe 1.02. It grows with power's change in the hour before (0.93 to 1.10
by fifths) and sits where the six heat: in the fifth of the largest rise into the forecast hour
it reads 1.17 and both answers fall short, the forecaster more (mean error −0.45 against −0.40;
plain, −0.14 against −0.10); in the largest fall it reads 0.92. Those fifths are cut on the
outcome itself, so they place the gap, not explain it.

**Prediction against outcome.** Predicted a share of 0.3 to 0.7; read 0.73 to 0.90. The share was
a poor gauge of the question: it follows the plain gap.

**Conclusions.**

1. The forecaster reads the forecast hour's conditions: held at the last hour, its error on the
   six grows 2.4 to 3.8 times, and it gains from them 85–99 % of what the trees gain.
2. On Kelmarsh the gap on the six is that missing gain: held, the forecaster is level with the
   trees or ahead (0.95, 1.02).
3. On Penmanshiel the gains are equal and the gap stays when the hour is held (1.04, 1.11), also
   where power changes most: it lies outside the forecast hour's conditions, and what causes it
   is not yet known.
4. Whether either declared arm closes either gap is not known; the rehearsal reads both.

**Limitations.** The declared share follows the plain gap, a flaw of the declaration, and the
rule's outcome rests on it; the gain reading that replaces it was chosen after the run. One seed
of each answer; the trees are the farm's base trees, not the bars' members; held at the last hour
is one way of taking the hour's change away.

## 2026-11-29 — declared before the run: is the forecaster read at the wrong point of its forecast?

**Question.** The measure scores each answer's squared error, which the mean of a forecast makes
least; the trees answer the mean, the forecaster has been read at its median. Where the six heat,
both fall short and the forecaster more (the section above). Read at the mean of its quantiles,
does the forecaster lose less?

**Conditions.** The adapters of the run of 2026-11-28: s and c47, seeds 1 and 2, 64,000 steps,
each fold's own. Every cell answered again with each answer the mean of the forecast's 21
quantiles — trapezoids between the levels, flat beyond 0.01 and 0.99 (`--estimate mean`) —
nothing else changed. On the Mac. Validation numbers. On simulated cells the statistic below
reads 1.000 for a symmetric forecast at two spreads of the loss, 0.98 and 0.94 for a forecast
skewed as its truth, and 1.000 for a skewed truth the forecast cannot skew
(`known_truth.py` with the run's files).

**The statistic.** Per farm and answer, the mean of two seeds, folds other than 0, every
temperature: the mean squared error read at the mean over that read at the median, on the same
cells. Beside: the six and the other eleven; the run's rows 1 and 2 read at the mean against the
same bars.

| s and c47 each, on both farms | What follows |
|---|---|
| 0.98 or under | the recipe reads that answer at the mean from now on: the run's rows are read again at the mean, and the held-out reading declares it |
| over 0.98 on either farm | the median stays for that answer |

**Prediction.** 0.97 to 1.00 on every temperature, 0.93 to 0.99 on the six, by judgement: the
forecaster falls short on the six's largest rises by 0.04–0.05 more than the trees, a part of
which a skewed forecast's mean would give back; elsewhere its errors are near symmetric.

**Limitations.** The mean is taken from 21 levels, flat in the tails, which understates a long
tail; two seeds; the same cells the run read.

## 2026-11-29 — measured: read at the mean of its quantiles, the forecaster gains too little to keep

**Question.** As declared above: read at the mean of its quantiles instead of the median, does the
forecaster lose less?

**Conditions.** Declared at `39f06ca98`, run at that commit on the Mac (M1 Pro, MPS, fp32), the
two farms side by side: 65 minutes. Validation numbers. The median answers are the run of
2026-11-28's; read again from them, the rows' points equal that run's.

**The statistic**, the mean of two seeds, folds other than 0, mean squared error at the mean over
that at the median, on the same cells:

| | Every temperature | The six | The other eleven | Rule |
|---|---|---|---|---|
| s from the start, Kelmarsh / Penmanshiel | 0.990 / 0.995 | 0.985 / 0.993 | 0.996 / 0.997 | the median stays |
| c47 from 47 hours, Kelmarsh / Penmanshiel | 1.000 / 1.060 | 0.994 / 1.110 | 1.005 / 1.026 | the median stays |

Rows 1 and 2 read at the mean: Kelmarsh 0.723 and 0.734, Penmanshiel 0.839 and 0.879 (at the
median 0.721, 0.728, 0.837 and 0.875): each a little worse.

**Read after the run** (descriptive, the six, fifths of the hour's change of temperature cut on
the outcome). Where the six rise most, the mean reads 0.95–1.00 of the median and moves the answer
towards the outcome in 57–61 % of cells, but gives back only 0.005–0.019 of a shortfall of
0.11–0.19. Where they hardly move, it reads 1.04–1.12 and moves the answer away in 62–66 %. c47's
loss on Penmanshiel is seed 2's (seed 1 1.003, seed 2 1.211) and lies in ten cells of three
forecast hours on two turbines, whose answers' quantiles on one side run far: they add 283 to the
summed squared error, which rises by 257 in all; without them c47 reads 0.994.

**Prediction against outcome.** Predicted 0.97 to 1.00 on every temperature, read in range in three
cells of four (c47 on Penmanshiel 1.060 outside); predicted 0.93 to 0.99 on the six, in range in
one of four (s on Kelmarsh 0.985). The forecast's skew points the right way where the six heat,
but moves the answer far too little to close the shortfall.

**Conclusions.**

1. Read at the mean, the forecaster gains at most 1.5 % on the six and 1.0 % on every temperature;
   on Penmanshiel from 47 hours one seed's answers at a few hours lose 11 % on the six.
2. A small part of the median's shortfall where the six heat is the forecast's skew; most is not.
3. The recipe keeps the median.
4. Penmanshiel's gap on the six stays placed — on the pitch motors, stator and transformer, in the
   hours the six heat and after a change of power — and unexplained.

**Limitations.** The mean is taken from 21 levels, flat in the tails, which understates a long
tail (on the side of gain; a fuller tail would have shifted c47's ten cells further); two seeds;
the cells the run of 2026-11-28 read.

## 2026-11-29 — declared before the run: the forecaster handed the farm's trees, a screen on fold 0

**Question.** The probe of the forecast hour's conditions sent two arms to the rehearsal: the
forecaster handed the farm's trees' answer as a known covariate, and the forecaster forecasting
what the trees leave, their answer added back. Penmanshiel's gap on the six is still unexplained.
Does either arm lead the recipe? They are screened here first, on the cut of 2020: fold 0 of 2022
holds one turbine of Kelmarsh and about ten starts, too few to judge new arms. This adds a step the
probe's declaration did not name; an arm adopted here goes to the rehearsal.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications and cells of the screen |
| Trees' hours | for fold 0 of each farm, the farm's normal-behaviour trees before 2020, fitted as the tuned bar's `gaps` member (every row, conditions missing allowed): each turbine read, every hour before the cut, by trees fitted without it and the fold; each start of the fold, its first span, by the trees its cells were answered by (`fleet_tree_hours.py --gaps --most-rows 0`); a fit's record keeps the file's publication, form, fold and cut, and its answers are refused another |
| Arms | the recipe — rank 8, a constant rate of 10⁻⁴, 64,000 steps kept every 8,000, compiled — with the trees' answers read beside each hour: tc as covariates, tr off the target (`--hybrid covariate` or `residual`), each with s's draws of 47 to 720 hours, and as tc47 and tr47 with c47's draws of exactly 47 hours; seeds 1 and 2; fold 0 of each farm |
| Answers | every cell of fold 0 at every kept adapter, handed the same trees' hours; the answer is the mean of the two seeds. The bases are the screen's s and c47 answers of the same cells |
| Machines | tier M: two sessions on a Colab card (RTX PRO 6000), one per farm, four compiled fits at once; the reading on the Mac. Validation numbers |
| Tried first | the trees' hours equal the cells' `gaps` trees within the six significant figures of the cells' files at every cell of fold 0 those answer (they leave 132 of Kelmarsh's 12,518 and 34 of Penmanshiel's 24,174 blank, where a reading is missing; the trees' hours answer those too); a fit of 20 steps of tc and tr on each farm and of tc47 and tr47 on Kelmarsh on the Mac, each answering 340 real cells (the first fits' errors there were printed); the whole reading on stand-in answers and records; the rules on made-up curves |

**The rules**, the screen's (2026-11-27). Each arm's curve of the mean of two seeds against the
zero-shot model; its plateau the fewest steps within 2 % of its best; an arm leads its base where,
each at its own plateau, it reads 3 % or more lower with both seeds on the same side, and trails
where the same holds the other way. On each rung a hybrid is adopted where it leads its base on a
farm and trails on neither: from the start, tc and tr against s; from 47 hours, tc47 and tr47
against c47 — each against the recipe's answer with the same draws. An adopted arm's steps are its
larger plateau over the two farms. New here: if both are adopted on a rung, the one with the
larger mean lead over the farms is taken.

*Plausibility, or stop and find the cause.* Every fit reaches its steps with every adapter kept,
finite and falling losses, and its record names the form and draws its label says. Each session
runs the screen's versions of torch, transformers, accelerate, peft and the forecaster, and answers
the screen's s adapter of seed 1 at 64,000 on every cell of fold 0 again, within 0.001 of the
screen's answers. Each hybrid's seed and adapter answers at least 0.99 of the cells
its base answers.

**Read beside** (descriptive): tc and tr from 47 hours against s there, the trees' gain with the
same draws; each arm at its plateau against the bar with history (from the start) and the tuned
trees (from 47 hours); each hybrid on the six and the other eleven against its base.

**Predictions.**

| | Prediction | From |
|---|---|---|
| tr from the start against s | 0.84 to 0.97: adopted | blended with the bar's lowest member after the run of 2026-11-28, s read 0.87–0.94 and 0.84–0.88 of itself (the blend's intervals over s's point); likely optimistic, as that member was corrected by the turbine's own hours and the blend's weights were chosen on fold 0 |
| tc from the start against s | 0.90 to 1.02: adopted only on a farm under 0.97, likelier not | judgement: 17 covariates the adapter must learn to read, at s's steps |
| tr47 / tc47 from 47 hours against c47 | 0.84 to 1.00: adopted / 0.90 to 1.03: likelier not | the same sources and judgement, widened: no blend was read from 47 hours; that c47 reads 1.35 and 1.47 of the tuned trees' squared error on the six says the trees hold what it lacks there |

**Limitations.** Fold 0 holds one turbine of Kelmarsh and two of Penmanshiel, and chose the recipe
the hybrids are measured against. The hybrids keep the recipe's settings, untuned. A fit reads
trees fitted on one turbine fewer than those its cells are answered by (two against three on
Kelmarsh, seven against eight on Penmanshiel), answering hours of the years they were fitted on,
where the cells come after the cut: what the hybrids learn of the trees may differ from what they
meet. The trees' hours are of fold 0 alone; another fold needs its own.

## 2026-11-29 — declared before the run: the 47-hour hybrids answered again from their own 47 hours

**Question.** The screen's run handed each hybrid, for every hour of its context, the trees' answer
for that hour, and a tree's answer reads the 47 hours before its hour. On the rung of 47 hours the
answers for the context's earlier hours so read up to 47 more hours of the turbine's temperatures
and power than the rung, c47 and the tuned trees read; 87 % of fold 0's windows had the whole 47
more. The screen's verdicts on that rung are void, and are not reported. The rung
from the start is untouched: there the trees read no hour before the start, as the forecaster.
Do tc47 and tr47 still lead c47 when each window's trees read only its 47 hours?

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section |
| Trees' hours | the screen's files built again (`fleet_tree_hours.py`, the same command): beside the same arrays, for each window of fold 0's cells the trees' answers for its 47 hours and its own, read from none of the turbine's hours before those 47 — its first hour none, the later ones as the trees answer a turbine with fewer hours. A rung of 47 hours is handed these and refuses a hybrid fit without them; the rung from the start is handed the start's as before |
| Answers | every kept adapter of the screen's 16 hybrid fits, unchanged, answers fold 0's cells again on both rungs; the bases are the screen's s and c47 answers |
| Machines | the Mac (M1 Pro, MPS, fp32), two answers at once; validation numbers |
| Tried first | the rebuilt files' arrays equal the screen's, their windows are the cells', each window's own hour equals the start's answer and its first hour is blank; tests in which a reading before a window's 47 hours moves and its answers do not; the whole reading run on the screen's answers, reproducing that reading line for line; one answer on the Mac (tc47, seed 1, 56,000 steps, Kelmarsh; 110 s): on the rung from the start within 2·10⁻⁵ of the card on every cell, and on the rung of 47 hours 1.012 of the same adapter's void answers in the declared measure — read before the predictions were written |

The fits learnt beside trees' answers read from every hour before. Handed answers read from
fewer, a hybrid meets less than it learnt from: a lead read here holds, a loss leaves open whether
the hybrid or the mismatch lost.

**The rules** are the screen's, unchanged, on the new answers. *Plausibility, or stop and find the
cause:* every one of the 16 fits as declared; on the rung from the start, whose trees' answers did
not change, the Mac answers every cell the card answered and within 0.001 of it.

**Read beside** (descriptive): the rules decide, as declared, on the mean of the two seeds' log
ratios (`hybrid.py`); beside, the same rules on the mean of two seeds' answers, the answer the
recipe gives. tc and tr from 47 hours against s, each hybrid against the tuned trees and
on the six and the other eleven, as declared.

**Predictions.**

| | Prediction | From |
|---|---|---|
| tc47 against c47, the rule's statistic | 0.92 to 0.99 on Kelmarsh, 0.84 to 0.92 on Penmanshiel: leads on Penmanshiel, trails on neither, so adopted and chosen | the void reading's 0.918 and 0.841 as the lower edges, since the leak handed more; widened upwards by the trial's 1.012 and the void reading's two-seed intervals' widths (0.925–0.991, 0.818–0.884); the bounded trees answer the window's earlier hours with a squared error of 0.068 against 0.065 and 0.046 against 0.045 |
| tr47 against c47, the rule's statistic | 0.99 to 1.06 on Kelmarsh, 0.82 to 0.90 on Penmanshiel: adopted only if Kelmarsh stays level | the void reading's 0.991 and 0.816 as the lower edges, widened as above |
| beside, the mean of two seeds' answers | tc47 0.96 to 1.02 and 0.85 to 0.92; tr47 1.07 to 1.13 and 0.86 to 0.93 | the void reading's 0.957, 0.851, 1.069, 0.860 as lower edges, widened as above |

**What it changes.** tc47 adopted: the rehearsal hands the rung of 47 hours bounded trees with
tc47's fits. Neither adopted: the rehearsal keeps c47 there, and fits that learn from bounded
trees are named as the open question.

**Limitations.** As the screen's. The fits were not refitted, so the answers meet trees read from
fewer hours than the fits learnt from. The Mac answers the hybrids where the card answered their
bases; the rung from the start measures that difference on the same adapters.

## 2026-11-30 — measured: handed the farm's trees as covariates, the forecaster leads the plain recipe on fold 0 on both rungs

**Question.** As declared in the two sections above: does the forecaster handed the farm's trees'
answers, as covariates (tc, tc47) or off the target (tr, tr47), lead the plain recipe on fold 0?

**Conditions.** Tier M, validation numbers.
- The fits and the first answers ran at `e94f5f25c` on a Colab card (RTX PRO 6000), one session
  per farm: 2.5 and 2.7 hours, as the cells counted them.
- The 47-hour rung was answered again at `38a5b9059` on the Mac (M1 Pro, MPS, fp32), every adapter
  on both rungs, in five hours. One of the Mac's two lanes stopped at 21:51 when loading an adapter
  passed its five-minute guard; it wrote nothing, and was resumed for its remaining 27 answers.
- The card answered the screen's s adapter byte for byte as the screen did; on the rung from the
  start the Mac answered every cell as the card did, within 10⁻⁴. Every fit reached its steps
  with falling losses; every hybrid answered at least 0.99 of its base's cells.
- A recount from the cells, without the reading's code, gave every ratio in the tables.
- The void reading and one trial answer were seen before the correction's predictions were
  written, as that declaration says.

**The defect, and what it cost.** In the first answers, the trees' answers for a 47-hour
context's earlier hours read up to 47 more hours of the turbine than the rung, c47 and the tuned
trees read; that reading is void. Answered again with each window's trees bounded to its 47
hours, the rule's statistic rose by 0.5 to 1.8 %: tc47 from 0.918
and 0.841 to 0.924 and 0.856, tr47 from 0.991 and 0.816 to 1.003 and 0.820. Penmanshiel's tc47 and
Kelmarsh's tr47 changed plateau (48k to 32k, 16k to 8k). On Penmanshiel's six the leak had carried
more: tc47 against the tuned trees went from 0.976 to 1.024. The adopted arm and its steps are
those of the void reading. Only the forecast hour's inputs had been checked. Tests now move a
reading outside a cell's hours and require the trees' answers handed to it to stay put.

**The rules' statistic**, each arm at its plateau against its base at its own: the mean of the two
seeds' log ratios (each seed's in brackets; beside, tc and tr from 47 hours lead s on both farms):

| | Kelmarsh | Penmanshiel | Verdict |
|---|---|---|---|
| tc against s, from the start | 0.959 (0.943, 0.976): leads, 56k | 0.869 (0.880, 0.858): leads, 64k | **adopted**, 64,000 steps |
| tr against s, from the start | 1.112 (1.114, 1.111): trails, 24k | 0.926 (0.918, 0.934): leads, 40k | not adopted |
| tc47 against c47, 47 hours | 0.924 (0.928, 0.920): leads, 56k | 0.856 (0.872, 0.840): leads, 32k | **adopted and chosen**, 56,000 steps |
| tr47 against c47, 47 hours | 1.003 (0.992, 1.013): level, 8k | 0.820 (0.828, 0.812): leads, 8k | adopted, not chosen: the smaller mean lead |

**The recipe's answer**, the mean of two seeds' answers at the same plateaus, with intervals over
starts:

| | Kelmarsh | Penmanshiel |
|---|---|---|
| tc against s | 0.970 [0.927; 1.012] | 0.889 [0.848; 0.930]; turbines 01 0.873, 08 0.905 |
| tr against s | 1.190 [1.131; 1.250] | 0.977 [0.928; 1.027] |
| tc47 against c47 | 0.963 [0.931; 0.996] | 0.873 [0.843; 0.901]; turbines 01 0.818, 08 0.932 |
| tr47 against c47 | 1.085 [1.034; 1.137] | 0.865 [0.828; 0.898] |

The same rules on the mean of two seeds' answers, each arm at its own plateau there (read
beside): tc level on Kelmarsh and leading on Penmanshiel, adopted at 56,000 steps; tc47 leading on
both, adopted and chosen at 64,000; tr and tr47 trailing on Kelmarsh.

The hybrids' seeds agree more: their mean squared difference over their mean's error is 0.30 for
s and 0.27 to 0.33 for c47, against 0.14 to 0.24 for tc and tc47 and 0.02 to 0.05 for tr and tr47.
Averaging the seeds gains the hybrids less than their bases, so the rule's statistic overstates
the hybrids' gain over the answer the recipe gives.

**Against the bars** (mean of two seeds, the bar's lowest member; intervals over starts):

| | Kelmarsh, all | Kelmarsh, the six | Penmanshiel, all | Penmanshiel, the six |
|---|---|---|---|---|
| s, from the start, against the trees with history | 0.686 | 0.944 | 0.830 | 1.185 |
| tc, the same | 0.666 [0.632; 0.700] | 0.875 [0.801; 0.949] | 0.738 [0.714; 0.761] | 0.921 [0.886; 0.958] |
| tr, the same | 0.816 | 0.926 | 0.811 | 0.884 |
| c47, 47 hours, against the tuned trees | 0.742 | 1.140 | 0.826 | 1.385 |
| tc47, the same | 0.714 [0.677; 0.757] | 1.026 [0.955; 1.096] | 0.721 [0.691; 0.753] | 1.024 [0.964; 1.091] |
| tr47, the same | 0.805 | 0.979 | 0.714 | 0.879 [0.820; 0.936] |

**Where the residual form loses** (per temperature, a pooled ratio of squared errors over the
base's; not part of the recount). The residual form puts the trees' answer into
every temperature with weight 1; the covariate form can learn to discount it.

- From the start, tr follows the trees' miss over s's with a slope of 0.45 and 0.44 in logs, tc
  with 0.13 and 0.09. At 47 hours: tr47 0.52 and 0.49, tc47 0.18 and 0.14.
- Where the trees miss 4 to 10 times more than s (Kelmarsh's CPU, rotor bearing and top box), tr
  misses 1.7 to 2.2 times more. tc misses at most 14 % more on a temperature, tc47 up to 30 % (the
  rotor bearing).
- They are also among the temperatures where the trees missed least, relative to the cells, on
  the hours the fits learnt from: 0.16 to 0.63 of their error on the cells (Penmanshiel's CPU
  0.26). Over the 17, this ratio and the trees' miss over s's correlate −0.84 and −0.61 in logs.
- A form that cannot discount the trees and fits that learnt them as better than they are on the
  cells predict the same pattern; this run does not separate the two.
- On the six and the other eleven: tr 0.92 and 0.74, 1.18 and 1.13 of s; tc 0.88 and 0.78, 0.95
  and 0.93; tr47 0.78 and 0.61, 1.11 and 0.98 of c47; tc47 0.87 and 0.75, 0.94 and 1.02.

**Prediction against outcome.**

| Prediction | Outcome |
|---|---|
| tr from the start 0.84–0.97, adopted | 1.112 and 0.926, trails on Kelmarsh: missed |
| tc from the start 0.90–1.02, likelier not | 0.959 and 0.869, adopted: verdict missed, Penmanshiel below the range |
| tr47 0.84–1.00, adopted | 1.003 and 0.820, adopted: verdict met, both points outside the range |
| tc47 0.90–1.03, likelier not | 0.924 and 0.856, adopted: verdict missed, Penmanshiel below the range |
| correction, the rule's statistic: tc47 0.92–0.99 and 0.84–0.92, adopted and chosen; tr47 0.99–1.06 and 0.82–0.90, adopted only if Kelmarsh is level | 0.924, 0.856, 1.003 and 0.820, verdicts as predicted: met, tr47 on Penmanshiel at the edge |
| correction, the mean of two seeds' answers: tc47 0.96–1.02 and 0.85–0.92; tr47 1.07–1.13 and 0.86–0.93 | at the mean's own plateaus 0.937, 0.843, 1.072, 0.851: missed, three below. The ranges came from the rule's plateaus, where all four fall inside (0.963, 0.873, 1.085, 0.865) |

The tr prediction came from a blend that could weigh the trees down. tc was judged slow to learn
17 covariates; it led from 8,000 steps (Kelmarsh, 0.425 of the zero-shot model's error against
s's 0.520).

**Conclusions.**

1. Handed the farm's trees as covariates, the forecaster leads the plain recipe on fold 0 by the
   rules on both rungs and farms. In the answer the recipe gives, at the rules' plateaus, the lead
   is 3 % and 11 % from the start (on Kelmarsh level, its interval reaching 1.012) and 4 % and
   13 % from 47 hours.
2. tc and tc47 go to the rehearsal; tr and tr47 do not. The residual form loses on the temperatures
   where the trees miss most; whether for its form or for trees better on the hours it learnt from
   is open.
3. Handing the forecaster the trees closes Penmanshiel's gap on the six without explaining it. From
   the start tc reads 0.921 of the trees with history, where s read 1.185. From 47 hours tc47 is
   level with the tuned trees (1.024), where c47 read 1.385.
4. Averaging two seeds gains the hybrids less than the recipe, so the rehearsal decides on the
   mean of two seeds' answers.
5. At 47 hours the fits learnt from trees that read every hour before, and were handed bounded
   ones. They lead anyway; fits that learn from bounded trees are untested.

**Limitations.**
- Fold 0 chose the recipe, the steps and now the arms. It holds one turbine of Kelmarsh and two
  of Penmanshiel, and on Penmanshiel the lead differs by turbine (tc47 0.818 and 0.932).
- The hybrids keep the recipe's settings, untuned.
- The 47-hour rung was answered on the Mac and its bases on the card. On the rung from the start
  the two agree within 10⁻⁴ on the same adapters.
- Trees' hours exist for fold 0 alone; the rehearsal needs them for every fold and cut.

## 2026-11-30 — declared before the run: the covariate hybrids on the folds that did not choose them

**Question.** On fold 0, which chose them, tc and tc47 led the plain recipe. Do they lead it on the
folds that did not choose them, on the cells and against the bases of run B's rows? The answer
decides which arms the rehearsal at the cut of 2022, declared after this run, carries.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications, cells and cut (2020) of run B |
| Fits | tc (draws of 47 to 720 hours) and tc47 (draws of exactly 47), the screen's settings unchanged — rank 8, a constant rate of 10⁻⁴, 64,000 steps kept every 8,000, compiled, the trees' answers as covariates — on every fold other than 0 (Kelmarsh 1 to 3, Penmanshiel 1 to 4), seeds 1 and 2: 28 fits. Fold 0's are the screen's |
| Trees' hours | for each fold, as fold 0's: the farm's gaps trees before 2020, every row; each turbine read by trees fitted without it and the fold; each start's span and each cell window's 47 hours by the trees its cells were answered by |
| Answers | every kept adapter answers every cell, each cell by its fold's fit, handed its fold's trees' answers: from the start the start's, from 47 hours the window's bounded ones |
| Bases | run B's s and c47 at 64,000 steps, the mean of two seeds, on the same cells |
| Machines | tier M: two sessions on a Colab card (RTX PRO 6000), one per farm, four fits at once; the reading on the Mac. Validation numbers |
| Tried first | each fold's trees' hours equal the cells' gaps trees within 10⁻⁴ (the cells keep six significant figures) wherever those answer, each window's own hour equals its start's answer and its first hour is blank; a fit of 20 steps on a fold other than 0 of each farm, answering 340 real cells; the whole reading on stand-in answers, whose fold 0 is the Mac's real answers and reads 0.963 for tc47 on Kelmarsh as the reading of 2026-11-30 did; the rule on made-up rows; the plausibility checks on broken stand-ins |

What each answer reads (a tree's answer for an hour reads the 47 hours before it, the power's last
24 and the hour's six conditions):

| | From the start: tc, s, the bar with history | From 47 hours: tc47, c47, the tuned trees |
|---|---|---|
| The turbine's temperatures and power | every hour since the start | the 47 hours before the window |
| The six conditions | those hours and the forecast hour | those hours and the forecast hour |
| The trees' answers (tc, tc47) | for those hours and the forecast hour, from no hour before the start | for those hours and the forecast hour, from no hour before the 47 |
| Other turbines | trees and fits on turbines outside the cell's fold, before 2020 | the same |

Tests move a reading outside a cell's hours and require nothing handed to it to change.

**The rule.** On the folds other than 0, tc at 64,000 steps against s from the start, and tc47 at
56,000 against c47 from 47 hours, as the screen chose the steps; each the mean of two seeds'
answers. The steps are those the screen's statistic chose; the mean of two seeds' answers chose the
reverse on fold 0 (tc 56,000, tc47 64,000), read beside. A hybrid leads a farm where its ratio is 0.97 or lower and the interval's upper edge
under 1; trails where the ratio is 1.03 or higher and the lower edge over 1; and is level
otherwise. It is adopted where it leads on a farm and trails on neither; an adopted hybrid
replaces its base on its rung in the rehearsal.

*Plausibility, or stop and find the cause.* Every fit reaches its steps with every adapter kept
and finite, falling losses, and its record names the arm, form, draws and fold its label says;
each session runs the screen's versions of the packages; its answers for fold 0, from the screen's
adapters, are within 0.001 of the Mac's on both rungs at every kept adapter; each hybrid answers
at least 0.99 of the cells its base answers.

**Read beside** (descriptive): each hybrid's row against its bar, as run B's rows were read, and
its upper edge against the preregistered least gain of the cold start, 0.80; tc at 56,000 and tc47 at 64,000; tc from 47 hours against c47;
each seed against the base's same seed; per turbine; the six and the other eleven; each arm's
curve against the zero-shot model on these folds.

**Predictions.**

| | Prediction | From |
|---|---|---|
| tc against s | 0.92 to 1.02 on Kelmarsh, 0.84 to 0.96 on Penmanshiel: level or leading, and leading; adopted | fold 0 at the same steps, 0.956 [0.917; 0.995] and 0.879 [0.841; 0.917]; widened towards 1, since fold 0 chose the arm and its steps |
| tc47 against c47 | 0.93 to 1.02 and 0.81 to 0.95: level or leading, and leading; adopted | fold 0, 0.963 [0.931; 0.996] and 0.841 [0.808; 0.877], turbines 0.803 and 0.880; widened alike |
| tc's row against the bar with history | 0.66 to 0.74 and 0.70 to 0.80 | run B's row 1, 0.721 and 0.837, times the ranges above |
| tc47's row against the tuned trees | 0.68 to 0.74 and 0.71 to 0.83 | run B's row 2, 0.728 and 0.875, times the ranges above |

**What it changes.** Either hybrid adopted, even on one farm's lead alone: the rehearsal carries it on its rung with the trees'
hours of every fold at the cut of 2022. Neither: the rehearsal carries s and c47, and the hybrids
are a result of fold 0 alone.

**Limitations.** The folds share fold 0's years and cut. Kelmarsh's three folds are three turbines
and Penmanshiel's four are eight; the interval over starts understates the spread over turbines,
read beside per turbine. As in the screen, a fit reads trees fitted on one turbine fewer than
those that answer its cells (two against three on Kelmarsh, seven against eight on Penmanshiel). The bases were answered in run B's sessions, the hybrids in this run's; the
packages and fold 0's answers tie the sessions together. The tc47 fits learn from trees' answers
read from every hour before, and are handed bounded ones.

## 2026-11-30 — measured: on the folds that did not choose them the covariate hybrids lead the plain recipe, and blends of that recipe with the trees match or beat them

**Question.** As declared above: do tc and tc47 lead the plain recipe on the folds that did not
choose them?

**Conditions.** Declared and run at `fa62d1737`, tier M, validation numbers.
- Two Colab sessions on an RTX PRO 6000, one per farm: Penmanshiel's 5.6 hours by the cell's own
  count; Kelmarsh's ended without printing its time, its fits taking 1,700 to 7,200 s.
- Every one of the 28 fits reached its steps with falling losses and is the arm, draws and fold its
  label says. Both sessions ran the screen's packages, and every hybrid answered every cell its
  base answered. The rule's ratios and intervals were recounted from the cells without the
  reading's code.
- *A breach of the declared plausibility.* Fold 0's answers, from the screen's adapters, agree with
  the Mac's within 10⁻⁴ in every window of Kelmarsh and 1,422 of Penmanshiel's 1,423. In one, Penmanshiel's turbine 08, start
  2021-01-17, window 44821, on the 47-hour rung, 13 to 17 of its 17 temperatures differ by up to
  0.042 (1.4 %) in each of the 32 answers. The inputs (fetched by digest), the cells and the code are the same, and the
  Mac answers that window identically on its CPU and on MPS (the adapter with the largest
  difference, kept with the run's files). The card
  differs there through something the whole window shares; what is not shown. The rule reads only
  the folds other than 0, both sides answered on the card, so the reading went on, by the user's
  decision taken before any result was seen.

**The rule**, the mean of two seeds' answers on the folds other than 0, tc at 64,000 steps against
s and tc47 at 56,000 against c47, both bases those of the run of 2026-11-28 at 64,000:

| | Kelmarsh (3 turbines) | Penmanshiel (8 turbines) | Verdict |
|---|---|---|---|
| tc against s, from the start | 0.899 [0.874; 0.923]: leads | 0.918 [0.892; 0.946]: leads | **adopted** |
| tc47 against c47, 47 hours | 0.916 [0.890; 0.945]: leads | 0.881 [0.860; 0.901]: leads | **adopted** |

Every turbine reads below 1 (tc 0.82–0.95, tc47 0.84–1.00; tc47 on Penmanshiel's 14 at 0.997), and so does each seed against the base's same seed (0.84–0.91). On the six the
hybrids read 0.82 and 0.80 (tc) and 0.81 and 0.73 (tc47) of their bases, on the other eleven
0.95–1.00. The curves against the zero-shot model still fall at 64,000 on both farms. Beside: tc
at 56,000 reads 0.923 and 0.933; tc47 at 64,000 0.898 and 0.873; tc from 47 hours against c47
1.016 and 0.930.

**The rows against the bars**, as the rows of 2026-11-28 were read:

| | Kelmarsh | Penmanshiel | The plain recipe, 2026-11-28 |
|---|---|---|---|
| tc, from the start, against the trees with history | 0.648 [0.623; 0.677] | 0.769 [0.751; 0.786] | 0.721 and 0.837 |
| tc47, 47 hours, against the tuned trees | 0.667 [0.625; 0.711] | 0.771 [0.739; 0.804] | 0.728 and 0.875 |

Against the least gain of 0.80, every upper edge is under it but tc47's on Penmanshiel (0.804).

**Prediction against outcome.** Both verdicts as predicted (adopted). On Penmanshiel every ratio
and row fell in its range. On Kelmarsh every one fell below it: tc 0.899 for 0.92–1.02, tc47 0.916
for 0.93–1.02, the rows 0.648 and 0.667 for 0.66–0.74 and 0.68–0.74. The ranges were widened
towards 1 because fold 0 chose the arms. For tc, fold 0's turbine was its weakest on Kelmarsh
(0.956, against 0.82–0.95); tc47's miss came from turbines 3 and 5 (0.920, 0.863).

**Read after the run** (descriptive, not declared; on the Mac): the plain recipe
blended with the very trees' answer the hybrid is handed, one weight for the six and one for the
other eleven, chosen on fold 0 on a grid of 0.05 and scored on the other folds. At the forecast
hour the trees' answer reads only what each rung allows. Hybrid, blend and base are read on the
same windows; intervals over starts.

| | Blend against the base | Hybrid against the blend | Blend's row against the bar |
|---|---|---|---|
| Kelmarsh, from the start | 0.925 | 0.972 [0.946; 0.999] | 0.667 [0.639; 0.700] |
| Kelmarsh, 47 hours | 0.889 | 1.031 [1.000; 1.063] | 0.647 [0.618; 0.681] |
| Penmanshiel, from the start | 0.890 | 1.031 [1.011; 1.054] | 0.745 [0.724; 0.765] |
| Penmanshiel, 47 hours | 0.819 | 1.076 [1.054; 1.097] | 0.717 [0.696; 0.739] |

- By the declared thresholds the blend leads both hybrids on Penmanshiel, on 7 of 8 turbines each,
  and is level with them on Kelmarsh, where the hybrid's edge from the start rests on one turbine
  of three and mostly one seed. Weights chosen on the scored folds gain at most 0.003.
- A single weight for all 17 temperatures makes the blend weaker (0.947, 0.919, 0.933, 0.869); the
  hybrid then leads from the start on Kelmarsh (0.949) and is level elsewhere. The six were named
  earlier in this note, but the split was chosen after the hybrids' gain was seen to lie there.
- The run of 2026-11-28 had blended s with the bar's lowest member, weights on fold 0: 0.650 and
  0.723 against the bar with history on these folds: better than the blend here on both farms and
  than tc on Penmanshiel (0.723 against 0.769), level with tc on Kelmarsh (0.650 against 0.648).
- On the six (pooled squared error against the bar): from the start s reads 1.09 and 1.08, tc 0.88
  and 0.91, the blend 0.88 and 0.85; from 47 hours c47 1.35 and 1.47, tc47 1.08 and 1.14, the blend
  0.96 and 0.92.
- On fold 0, weights chosen there, the hybrid against this blend read 1.030, 1.089, 0.982 and
  1.016: the blend ahead on one of four, level on three. The blend of 2026-11-28 already pointed
  here; a blend declared as the screen's control would likely have shown this on fold 0, and this
  run would have been spared.

**Conclusions.**

1. By the declared rule tc and tc47 are adopted: on the folds that did not choose them they lead
   the plain recipe by 8–12 % on each farm, below 1 on every turbine.
2. Blends of the plain recipe with the trees, two weights fixed on fold 0, match the hybrids on
   Kelmarsh and beat them on Penmanshiel, without fitting the forecaster to the trees. That this
   fitting adds more is not shown; from the start on Kelmarsh it may (0.972 [0.946; 0.999]).
3. The hybrids and the blends contain the trees that form the bar, so their rows do not measure
   the forecaster alone. Its own claim stays the plain recipe's: it leads the trees with history
   by 28 and 16 % on these folds (2026-11-28).
4. The declaration carried an adopted hybrid to the rehearsal. It is not carried, since its
   answer contains the bar's trees (2 and 3): the rehearsal
   reads the forecaster alone, s and c47 at more steps. Fold 0, one seed, at 128,000 against
   64,000: Kelmarsh 0.975 and 1.006, Penmanshiel 0.898 and 0.922 (from the start, from 47 hours).
5. The trees inside the answer narrow the gap on the six on both farms; from 47 hours the hybrid
   still trails there (1.08 and 1.14). Why the forecaster trails on the six stays unexplained.

**Limitations.** The folds share fold 0's years and cut; Kelmarsh's are three turbines. The blends
were designed after the readings, on their cells, with weights fixed out of fold; they are
strawmen here, not declared arms. The tc47 fits learn from unbounded trees' answers and are handed
bounded ones; the blend reads only the forecast hour, where unbounded and bounded answers agree.

## 2026-11-30 — declared before the run: a rehearsal of the held-out reading's steps at the cut of 2022

**Question.** The held-out reading fits the forecaster on every turbine read before 2023, 2.35
times the series the fits of 2026-11-28 read, and must fix its steps before it reads anything. Its
curves still fell at 64,000 steps, and on Penmanshiel's fold 0 128,000 read 0.90 of 64,000. How
many steps does the recipe need on a corpus near the held-out one, and at those steps does it still
lead the classical bars at a later cut? The forecaster alone is read: the trees are the bar, not a
part of the answer.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications and cells of the screen |
| Shape | one fold out, the fewest turbines the folds allow: Kelmarsh's turbine 3 (fold 1 of four), Penmanshiel's 02 and 10 (fold 1 of five). The fits read the farm's other turbines before 2022: 207 and 536 series, 0.64 and 0.68 of the held-out reading's 324 and 793, against 135 and 344 at the cut of 2020 |
| Cells | the fold's starts in 2022, first month, days 2, 7 and 14: Kelmarsh 10 starts and 4,075 cells, Penmanshiel 20 starts (every turbine on each of 10 dates) and 8,144 cells. Read before, with fits cut at 2020, in the reading of 2026-11-28 |
| Fits | s (draws of 47 to 720 hours) and c47 (exactly 47), the recipe — rank 8, a constant rate of 10⁻⁴, compiled — for 128,000 steps kept every 16,000; seeds 1 and 2: 8 fits |
| Bars | those of 2026-11-28, fitted before 2022 without the fold: the farm's trees tuned (as they are, slow, with gaps, with the other farm beside in the farm's scores) and with the turbine's history (offset, ridge, small trees) |
| Machines | tier M: one Colab session (RTX PRO 6000), four fits at once, about 5 hours, about 50 units; the bars and the reading on the Mac. Validation numbers |
| Tried first | a fit of 20 steps at this cut answering 340 real cells on both rungs; the bars at this cut, their plain trees equal in two kinds' files, and in reach of their errors at the cut of 2020; the whole reading on stand-in answers; the rule on made-up rows; the plausibility checks on broken stand-ins |

What each answer reads: s every hour of the turbine since its start in 2022, c47 the 47 hours before
the window, both with the six conditions over those hours and in the forecast hour, from fits on
the other turbines' hours before 2022. The bars read the same hours of the turbine and trees fitted
on the other turbines before 2022. Nothing reads an hour of 2022 of another turbine, or a frozen
turbine. Every channel is scaled as the publication scales it, for the forecaster and the bars
alike.

**The reading.** Each arm's answer is the mean of two seeds' answers. Its curve against the
zero-shot model over the kept adapters gives each farm's plateau, the fewest steps within 2 % of
its best; the arm's steps are the larger plateau over the two farms, named unsaturated if that is
the last kept adapter.

*Plausibility, or stop and find the cause.* Every fit reaches its steps with every adapter kept and
finite, falling losses, and its record names the turbines, cut, seed and draws its label says; the
session runs the screen's packages and answers the screen's s adapter of seed 1 at 64,000 on every
cell of fold 0 again within 0.001; every answer gives at least 0.99 of the cells the zero-shot
model gives.

**Read beside** (descriptive): at the arm's steps and at 128,000, s from the start against the bar
with history and c47 from 47 hours against the tuned trees, the bar's member that reads lowest,
intervals over the starts' dates, each row's outcome as the held-out reading would read it (the
least gain met where the upper edge is under 0.80, a lead short of it where under 1); 128,000
against 64,000 on each curve; after the run, each seed alone and per turbine.

**Predictions.**

| | Prediction | From |
|---|---|---|
| s's plateau | Kelmarsh 64,000 to 128,000, Penmanshiel 96,000 to 128,000; the steps likely 128,000 and unsaturated | s128 on Penmanshiel's fold 0 fell to 96,000 (0.898 of 64,000) on a smaller corpus; Kelmarsh's gained 2.5 % |
| c47's plateau | 64,000 to 128,000 | c47 was never fitted past 64,000; on Penmanshiel's fold 0 its curve rose 3 % after 56,000 (judgement) |
| 128,000 against 64,000 | s: Kelmarsh 0.95 to 1.03, Penmanshiel 0.86 to 1.00; c47 0.90 to 1.05 | s128 on fold 0, one seed (0.975, 0.898), widened for the larger corpus; c47 by judgement |
| s against the bar with history | Kelmarsh 0.62 to 0.82, Penmanshiel 0.66 to 0.90 | the recipe cut at 2020 on these cells, 0.734 [0.669; 0.817] and 0.804 [0.738; 0.878], times the steps' gain; its seed 2 alone read 0.922 on Penmanshiel |
| c47 against the tuned trees | Kelmarsh 0.70 to 0.99, Penmanshiel 0.58 to 0.82 | the same, against the member it leads least: 0.854 [0.740; 0.962] (slow) and 0.705 [0.632; 0.782] (gaps) |

**What it changes.** The held-out reading takes each arm's steps from here; an unsaturated plateau
gives it 128,000, named as possibly short. The rows feed its predictions, not its rule.

**Limitations.** The fits read 0.64 and 0.68 of the held-out corpus: a plateau there may still come
later. One turbine of Kelmarsh and two of Penmanshiel, ten dates of starts: the intervals rest on
ten units and are coarse, a percentile bootstrap over ten clusters covering less than it says.
Kelmarsh's curve moved 3–9 % between kept adapters on fold 0, more than the plateau's 2 %; the
steps take the larger plateau, so its noise can only push them later. The
steps and the rows come from the same cells, which flatters the rows by a little; the rows at
128,000 are read beside for that.

## 2026-11-30 — declared before the run: the steps on a corpus near the held-out one, in place of the rehearsal above

**Why the rehearsal above is not run.** Its likeliest outcome, a plateau at its last kept adapter
of 128,000, is the step count the held-out reading would take without it, and it could not see
whether a larger corpus needs more. Its rows were to be read beside only, on ten dates. In its
place the recipe is fitted twice as long; the lead at a later cut is read beside only.

**Question.** On a corpus near the held-out reading's, does the forecaster gain from steps past
128,000? The held-out reading fixes its steps before it reads anything.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications, the rehearsal's cells and its bars (declared above) |
| Shape | fold 1 left out: Penmanshiel's 02 and 10 (of five folds), the fits reading the other eight turbines before 2022, 536 series, 0.68 of the held-out reading's 793 and 1.56 times those of 2026-11-28; Kelmarsh's 3 (of four), the fits reading 1, 4 and 5, 207 series, 0.64 of 324 |
| Fits | the recipe — rank 8, a constant rate of 10⁻⁴, compiled — for 256,000 steps kept every 16,000, seeds 1 and 2: on Penmanshiel, where 128,000 read 0.90 of 64,000 on fold 0, s (draws of 47 to 720 hours) and c47 (exactly 47); on Kelmarsh, where s gained 2.5 % and c47 was never fitted past 64,000, c47 alone, its fits taking the card's slots as Penmanshiel's shorter c47 fits end; 6 fits, four to a card |
| Cells | the fold's starts in 2022, first month, days 2, 7 and 14: Penmanshiel 20 starts on 10 dates, 8,144 cells; Kelmarsh 10 starts, 4,075 cells |
| Machines | tier M: one Colab session (RTX PRO 6000), four fits at once while there are four, about 6 to 8 hours and 60 to 80 units by the screen's pace, as far as the last two fits fill the card, which no run has timed; progress is checked early. The reading on the Mac. Validation numbers |
| Tried first | fits of 20 steps at this cut and these folds (536 and 207 series) answering 340 real cells on both rungs; the whole reading on stand-in answers of both farms and seeds, one curve still falling and one levelling, each giving the steps the rule says; the rule on made-up curves; the plausibility checks on broken stand-ins |

What each answer reads is as declared for the rehearsal above.

**The rule.** Each arm's answer is the mean of two seeds' answers. A curve still moves a few per
cent between kept adapters, so each arm's curve against the zero-shot model is read in three
bands of three kept adapters: around 64,000 (48,000 to 80,000), 128,000 (112,000 to 144,000) and
256,000 (224,000 to 256,000, centred on 240,000), each the geometric mean of its three ratios. The arm's steps are the fewest of the three whose band reads
within 3 % of the best band, on each farm read; the arm's steps are the larger over the farms
read (s on Penmanshiel, c47 on both). On made-up curves with 2–4 % noise between kept
adapters, one seed, the rule picks the true steps two times in three or more: on a flat curve it
errs towards more steps, which costs compute, not accuracy; on a curve still falling past 128,000
it picks 128,000 between one time in eight and one in four. Two seeds' mean should do better.

*Plausibility, or stop and find the cause.* Every fit reaches 256,000 with every adapter kept and
finite, falling losses, and its record names the turbines, cut, seed and draws its label says; the
session runs the screen's packages and answers the screen's s adapter of seed 1 at 64,000 on
every cell of each farm's fold 0 again within 0.001; every answer gives at least 0.99
of the cells the zero-shot model gives.

**Read beside** (descriptive): the curves; each arm against its bar at 64,000, 128,000 and 256,000
(s from the start against the bar with history, c47 from 47 hours against the tuned trees).

**Predictions.**

| | Prediction | From |
|---|---|---|
| s | the band at 256,000 0.92 to 1.00 of the band at 128,000: steps 128,000 or 256,000 | s128 on fold 0 levelled by 96,000 on 344 series; this corpus is 1.56 times larger (judgement) |
| c47 | 0.95 to 1.03 on each farm: steps 64,000 or 128,000 | c47's curve rose 3 % after 56,000 on Penmanshiel's fold 0 (judgement) |
| s against the bar with history at its steps, Penmanshiel | 0.66 to 0.90 | the recipe cut at 2020 on these cells, 0.804 [0.738; 0.878] (seed 1 alone 0.847), times the steps' gain |
| c47 against the tuned trees at its steps | Penmanshiel 0.58 to 0.82, Kelmarsh 0.70 to 0.99 | the same, 0.705 [0.632; 0.782] and 0.854 [0.740; 0.962] |

**What it changes.** The held-out reading takes each arm's steps from here, for both farms. s is
read on Penmanshiel alone: on Kelmarsh's fold 0 it gained nothing from 64,000 to 128,000 and lost
nothing (0.975 and 1.006).

**Limitations.** s on one farm; c47 on Kelmarsh on one turbine, whose noise can only push the steps
up, the larger over the farms being taken; the fits read 0.68 and 0.64 of the held-out corpus, so its plateau
may still come later. The rows rest on ten dates and are read beside only.

## 2026-12-01 — measured: on a corpus near the held-out one the forecaster still gains up to 256,000 steps, which the held-out reading takes

**Question.** As declared above: on a corpus near the held-out reading's, does the forecaster gain
from steps past 128,000?

**Conditions.** Declared and run at `6098101a7`, tier M, validation numbers.
- One Colab session on an RTX PRO 6000, about 5.9 hours by its files' times, under the declared 6
  to 8. Penmanshiel's c47 fits took 12,274 and 12,980 s, its s fits 16,847 and 16,848 s, and
  Kelmarsh's c47 fits 8,272 and 7,865 s in the slots the first two freed. For the last hour only
  those two ran.
- Every fit reached 256,000 steps with every adapter kept and falling losses (s 0.067 to 0.057;
  c47 0.107 to 0.089 on Penmanshiel, 0.114 to 0.093 on Kelmarsh). Each record names the
  turbines, cut, seed and draws its label says. The session ran the screen's packages and
  answered the screen's s adapter on every cell of each farm's fold 0 as the screen did (largest
  difference 0). Every answer gives the cells the zero-shot model gives: 8,007 of Penmanshiel's
  8,144 in 471 windows, 4,063 of Kelmarsh's 4,075 in 239, ten dates each.
- The curves, the bands and the rows were recounted from the answers and the cells without the
  reading's code, and agree to the third decimal.

**The curves** (read beside), the mean of two seeds' answers against the zero-shot model at
single kept adapters:

| | 16,000 | 64,000 | 128,000 | 192,000 | 256,000 |
|---|---|---|---|---|---|
| s, from the start, Penmanshiel | 0.422 | 0.347 | 0.327 | 0.307 | 0.292 |
| c47, 47 hours, Penmanshiel | 0.513 | 0.421 | 0.367 | 0.361 | 0.348 |
| c47, 47 hours, Kelmarsh | 0.489 | 0.405 | 0.368 | 0.341 | 0.315 |

Single adapters still move: s rises 2.5 % at 80,000, c47 3 % at 144,000 on Penmanshiel and 3 to
3.5 % at 160,000 and 192,000 on Kelmarsh. Each falls again after.

**The rule**, each band the geometric mean of three kept adapters (the last centred on 240,000):

| | Band at 64,000 | At 128,000 | At 256,000 | 256,000 against 128,000 | Steps |
|---|---|---|---|---|---|
| s, from the start, Penmanshiel | 0.358 | 0.330 | 0.298 | 0.90 | **256,000** |
| c47, 47 hours, Penmanshiel | 0.424 | 0.374 | 0.351 | 0.94 | **256,000** |
| c47, 47 hours, Kelmarsh | 0.404 | 0.359 | 0.324 | 0.90 | **256,000** |

The held-out reading takes **256,000 steps for both arms**. That is the last band measured, so
the curves are unsaturated. The gain is no single seed's: each seed alone falls 5–10 % from the
band at 128,000 to the band at 256,000 and would choose 256,000 too. At single adapters, 256,000
reads 0.87–0.92 of 128,000 for s, and 0.92–0.97 and 0.81–0.93 for c47 on Penmanshiel and
Kelmarsh. Each range spans each seed over all cells, and the two seeds' mean on each of days 2, 7 and 14
and on each turbine.

**The rows against the bars** (read beside), the bar's member that reads lowest:

| | 64,000 | 128,000 | 256,000 | Cut at 2020, 64,000 (the run of 2026-11-28, as declared above) |
|---|---|---|---|---|
| s from the start against the trees with history, Penmanshiel | 0.781 | 0.736 | 0.658 [0.603; 0.720] | 0.804 [0.738; 0.878] |
| c47 from 47 hours against the tuned trees, Penmanshiel | 0.708 | 0.618 | 0.586 [0.515; 0.659] | 0.705 [0.632; 0.782] |
| c47 from 47 hours against the tuned trees, Kelmarsh | 0.903 | 0.822 | 0.703 [0.636; 0.771] | 0.854 [0.740; 0.962] |

The lowest member is the trees with gaps, for s corrected by a ridge on the turbine's own hours.
At 256,000 every upper edge is under the least gain of 0.80. At 64,000 the later cut reads 0.023
better and 0.003 worse (s, c47) than the cut at 2020 on Penmanshiel and 0.049 worse on Kelmarsh; both the
forecaster and the trees were refitted at the later cut.

*Each seed alone* at 256,000, against the zero-shot model: the two seeds' mean reads 5–12 % below
either (s 0.306 and 0.326 for 0.292, c47 0.366 and 0.379 for 0.348 on Penmanshiel, 0.335 and
0.358 for 0.315 on Kelmarsh).

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| s | 0.92 to 1.00; steps 128,000 or 256,000 | 0.90, just below; 256,000, as predicted |
| c47 | 0.95 to 1.03 on each farm; steps 64,000 or 128,000 | 0.94 and 0.90, below; 256,000, missed |
| s against the bar with history, Penmanshiel | 0.66 to 0.90 | 0.658, just below |
| c47 against the tuned trees | Penmanshiel 0.58 to 0.82, Kelmarsh 0.70 to 0.99 | 0.586 and 0.703, in range, near the lower edges |

s's prediction leaned on one seed's flat stretch from 96,000 to 128,000 on Penmanshiel's fold 0,
on 0.64 of this corpus. c47's leaned on a two-seed curve stopped at 64,000, whose last kept
adapter rose 3 %: a move of the size the bands were declared to absorb, and here such rises come
and go.

**Conclusions.**

1. By the declared rule the held-out reading fits s and c47 for 256,000 steps, on both farms.
2. From the band at 128,000 to the band at 256,000 the curves fall 6–10 %, after 8–12 % from
   64,000 to 128,000; per doubling the gain slows for c47 on Penmanshiel (0.88, then 0.94), not for s and barely
   on Kelmarsh. The fits read 0.68 and 0.64 of the held-out corpus. The steps are a floor: the
   held-out reading may stand short of the recipe's best.
3. On these cells, at 256,000, every row's upper edge is under 0.80. The gain from steps is
   measured at the later cut only; whether the smaller corpus of 2026-11-28 would gain as much
   from them is not shown (on fold 0 s on Penmanshiel levelled by 96,000, one seed).
4. Two seeds' mean reads 5–12 % below either seed: the held-out reading keeps two.
5. To consider if the held-out reading's margin or the product calls for it, not measured: fits
   past 256,000, a rate that decays at the end, or adapters kept along a longer fit and one chosen
   on data apart from the reading; or more seeds, since at equal compute two seeds at 128,000 read
   about as one seed at 256,000 (bands 0.330 against 0.324 and 0.323 for s).

**Limitations.** s is read on one farm, c47 on Kelmarsh on one turbine; ten dates of starts, the
intervals resting on ten units. Not every subgroup falls: c47 on Penmanshiel, seed 2, day 14
reads 1.025 at 256,000 against 128,000. The steps and the rows come from the same cells, which
flatters the rows a little; the rows at 64,000 and 128,000 are read beside for that.

## 2026-12-02 — declared before the run: a third farm, of another maker, in the forecaster's corpus and read as new

**Question.** The recipe was chosen on two farms of one maker. Does a farm read as new gain when
the forecaster is fitted on two other farms instead of one, one of them of another maker; does a
new turbine gain from that third farm beside its own; and does the lead on a farm read as new
hold on a farm of another maker? This section claims nothing.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the publications and cells of the screen of 2026-11-27 above; Hill of Towie's hourly means of the eleven turbines read, scored by statistics fitted before 2020 (`wind-fleet-sources.md`, 2026-12-01). Reading scripts kept with the run's files apply the rules |
| Cells | as in that screen, the first month of the starts of 2020 to 2022: Kelmarsh 2,907 windows over 31 starts, Penmanshiel 7,078 over 30, and Hill of Towie 7,938 over 31, thirty temperatures a window. Every fit and tree ends before 2020 |
| Machines | tier M: two sessions on a Colab card, four compiled fits at once: an RTX PRO 6000 as in the screen, about 12 card-hours and 135 units by the screen's fits and the trial's paces, or, where Colab gives none, an A100 at 0.62 of that pace, about 20 hours and 215 units; the bars and the reading on the Mac (M1 Pro). Validation numbers |
| Tried first | 40 steps of each of the fourteen shapes of fit on the Mac, real cells answered within 9 % of the zero-shot model; the screen's kept adapter answered again under this tree within 0.00002 (Kelmarsh, 12,518 cells); the bars on three or four starts of 2018–2019 of each farm; the whole reading on stand-in answers of known ratios, which it returns, each outcome of a switch and each form of the bar read once; on a Colab A100 under the screen's packages, 1,200 compiled steps of o and of each arm with the third farm: every fit ran, those of two makers at 0.90 of one farm's pace with losses within 0.002 of the same fits uncompiled, and one adapter answered all 238,126 cells of Hill of Towie |

**The fits.** The screen's recipe unchanged: seeds 1 and 2; rank 8 at a constant rate of 10⁻⁴;
batch 128; 64,000 steps, the adapters kept every 8,000 and each answered. The library draws
series uniformly from one list until a batch holds 128 rows, so a farm is given a share of the
draws by repeating its series a whole number of times.

| Arm | Read on | Series read (repeats) | Share of the draws |
|---|---|---|---|
| o | a new farm | Kelmarsh and Hill of Towie from Penmanshiel's 430, the same series twice; Penmanshiel from Kelmarsh's 180 | one farm |
| w | a new farm: Kelmarsh | Penmanshiel 430 (×5), Hill of Towie 539 (×4) | 0.4993, 0.5007 |
| w | a new farm: Penmanshiel | Kelmarsh 180 (×3), Hill of Towie 539 (×1) | 0.5005, 0.4995 |
| w | a new farm: Hill of Towie | Kelmarsh 180 (×12), Penmanshiel 430 (×5) | 0.501, 0.499 |
| s, c47 | a new turbine, fold 0 | the farm's other turbines: Kelmarsh 135, Penmanshiel 344 | the farm alone; draws of 47 to 720 hours, and of exactly 47 |
| sh, c47h | a new turbine, fold 0 | the same (Kelmarsh ×8, Penmanshiel ×16), Hill of Towie 539 (×1, ×5) | the farm 0.667 and 0.671 |

A series of Hill of Towie holds 35 rows, one of the other farms 23. By the library's rule,
simulated, the arm with the third farm has at 64,000 steps the draws of its base's farm that the
base has at 38,000 (a new turbine) and 26,000 (a new farm), where the screen's curves still
fall. The held-out reading fits for 256,000 steps, where fewer draws are expected to cost less.
So each switch is read twice: at equal steps, and against its base at the kept adapter nearest
equal draws of the base's farm (o at 24,000; s and c47 at 40,000).

**Rules.** An arm's value on a farm and rung is the mean over its seeds of the log ratio against
the zero-shot model on the same cells; an answer is the mean of the two seeds' answers.

- *Plausibility, or stop and find the cause; nothing further is read.* Each session runs the
  screen's packages, and the screen's kept adapter (s, seed 1, 64,000) answers fold 0's cells
  again within 0.001. Every fit reaches its steps with every adapter kept and finite, falling
  losses, and its record is the one written from this tree with no model: turbines, series,
  repeats, shares, cut, seed, draws. Every answer gives at least 0.99 of the cells the zero-shot
  model gives. For o, s and c47 at 64,000 the mean of the two seeds reads within 0.03 of the
  screen's fits of the same recipe.
- *Plateau.* On each farm and rung, the fewest steps within 2 % of the arm's best kept adapter;
  the longest fit reading more than 2 % above the best is named as harm.
- *A switch,* each arm at its own plateau, leads on a farm where the mean of its seeds reads
  0.97 of its base or less with each seed under its base's, and trails where it reads 1/0.97 or
  more with each seed over. It is adopted where the mean of its log ratio over Kelmarsh and
  Penmanshiel reads 0.97 or less and it trails on neither.
- *Tests.* w against o from the start; sh against s from the start, and c47h against c47 from
  47 hours, on fold 0. Hill of Towie's w against o is read beside and decides nothing.
- *At equal draws,* the arm at 64,000 against its base at the adapter named above, by the rule
  of adoption: the mean over the two farms 0.97 or less, trailing on neither.
- *The other maker's farm read as new.* w, the fit on both farms of the other maker, at its
  plateau from the start, against the zero-shot model and against the bar. Against each: it
  carries where the interval lies under 1, does not where the ratio is 1 or more, and is open
  between. o is read beside.

**The bars.** For a farm read as new: the answers that read no farm, and the normal-behaviour
trees of every farm its arm reads, apart and together, cut at 2020 and corrected by the
turbine's own hours as in the screen. The trees read a farm of the other maker through a table
of counterparts written before any value was read, in the answered farm's scores. Trees
answering under 0.95 of the cells the zero-shot model answers are left out of the bar and named
on its line; on Kelmarsh and Penmanshiel, where the screen's trees answered every cell, that
stops the reading.

**Read beside,** each farm apart, days pooled: the curves and plateaus; a new farm's arms at
their plateaus against their bars, also within each group of temperatures and, on Hill of Towie,
without the converter's water, whose scale is held by the floor.

**What it changes.**

| A switch | The held-out reading |
|---|---|
| adopted | takes it: a farm read as new is fitted on every other farm (w); a new turbine with the third farm beside at a third of the draws, each rung by its own switch |
| not adopted, no lead at equal draws | does not: closed |
| not adopted, leads at equal draws | waits for that switch alone: its arm is fitted again until its draws of the base's farm match the base's at 64,000, declared in its own section |

The held-out reading claims its lead on a farm read as new for a farm of another maker only if
w carries on Hill of Towie against both the zero-shot model and the bar; otherwise for farms of
the fits' maker alone. A lead over the bar without one over the zero-shot model would be the
zero-shot model's own.

**The rule's errors.** Simulated on the noise between the screen's seeds (a standard deviation
of 0.023 of one seed's log ratio), each arm at its own plateau, the rule adopts a switch of no
effect 3 times in 100, one of three switches 9 times, and a true 5 % on both farms 90 times; the
screen's rule, a lead on one farm and no farm trailing, 15, 39 and 95. At equal draws a switch
of no effect is fitted again 3 times in 100, one 4.4 % better 81 times. That reading favours the
third farm, whose arm has run more steps: it can ask for a longer fit, not adopt a switch.

**Predictions.** Ranges come from earlier intervals where there are any.

| | Prediction | From |
|---|---|---|
| w against o, from the start | Kelmarsh 0.97 to 1.14, Penmanshiel 0.97 to 1.06; their mean above 0.97: not adopted | o at 24,000 read 1.14 and 1.06 of o at 64,000 in the screen; the other farm beside read 1.065 (1.034, 1.096) and 0.979 |
| sh against s, from the start | 0.97 to 1.08; the mean above 0.97: not adopted | s at 40,000 read 1.08 and 1.02 of s at 64,000; the other farm beside, as above |
| c47h against c47, 47 hours | 0.96 to 1.07; the mean above 0.97: not adopted | c47 at 40,000 read 1.06 and 1.04 of c47 at 64,000; the other farm beside read 1.027 and 0.967 |
| the same at equal draws, the mean over the farms | w 0.91 to 1.00; sh and c47h 0.95 to 1.00: a lead for w if the third farm's draws are worth a third of the farm's own, for sh and c47h if worth two thirds | the screen's curves between those adapters: the third farm's draws worth nothing, 1.00; worth the farm's own, 0.91 (w) and 0.95 |
| o at its plateau against its bar | Kelmarsh 0.50 to 0.57, Penmanshiel 0.53 to 0.60 | the screen's 0.531 [0.506; 0.559] and 0.564 [0.535; 0.592], the same recipe fitted again |
| Hill of Towie, w against the zero-shot model | 0.75 to 0.99: carries or open | judgement: 0.48 to 0.50 on a farm of the fits' maker; no fit was read on another maker |
| Hill of Towie, w against its bar | 0.48 to 0.74: carries | the row above times the zero-shot model against the answers without the farm in the trial, 0.692 [0.644; 0.744]; the other maker's corrected trees read 1.25 to 1.6 of those answers there |

**Limitations.** The switches are chosen on two farms of one maker and, for a new turbine, on
three turbines; the plateaus and switches on the cells they are read on, Kelmarsh's and
Penmanshiel's read before. The fits end at 64,000 steps, the held-out reading's at 256,000. An
answer is the mean of two seeds, a bar a single fit at its best member on these cells. Hill of
Towie's bar holds no farm of its maker. A group's reading leaves out the windows an answer hits
exactly (202 of 1,056 on the main bearing in the trial). A farm read as new is scored by
statistics of its own earlier years. Leaving the converter's water out moved the zero-shot model
by 6 % against the answers without the farm in the trial, and by 21 % against Kelmarsh's
corrected trees, never the bar's best member. The predictions for Hill of Towie rest on
judgement and four starts; the second reading's errors assume the same noise at a fixed adapter.

## 2026-12-03 — measured: a third farm of another maker does not improve the corpus at equal steps, and the fit's lead on a farm read as new carries to that maker

**Question.** As declared above: does a farm read as new gain from two source farms for one,
does a new turbine gain from the third farm beside its own, and does the lead on a farm read as
new hold on a farm of another maker?

**Conditions.** Declared and fitted at `2c537d283`, tier M, validation numbers.

- Two Colab sessions on an RTX PRO 6000, 18,475 and 24,127 s: 11.8 card-hours for 28 fits and
  226 answers, against about 12 declared.
- One clause of plausibility was not met as written: the sessions ran transformers 5.23.0 and
  accelerate 1.16.0 where the screen ran 5.22.1 and 1.15.0. The cause is the platform's image;
  the notebook pins the forecaster's package and peft alone, and those and torch were the
  screen's. The reading went on, on this: the screen's kept adapter answered 36,692 cells
  again with a largest difference of 0.00000, and the six controls' two-seed means read within
  0.012 of the screen's, where 0.03 was declared. The other clauses held: every fit reached
  64,000 steps with every adapter kept and the record written for it, and every answer gives
  the zero-shot model's cells.
- o was fitted twice from the same series and seed. The adapters differ and read 0.490 and
  0.496, 0.495 and 0.489 on Kelmarsh's cells: repeating a fit moves one adapter by about
  1.2 %, as a change of seed does.
- The first reading stopped on Hill of Towie. One of its 7,938 windows lies inside 36 hours in
  which a turbine's record stood still (`wind-fleet-sources.md`, 2026-12-03); answers that
  repeat the last hour hit it exactly, which leaves no ratio. The option that leaves such a
  window out of a comparison and counts it, declared for the groups, was extended to the
  farm's rows in a commit before this section's, and the reading run again from the start.
  Nothing of the first was read.

**The switches,** each arm at its own plateau; in brackets each seed.

| Switch | Kelmarsh | Penmanshiel | Mean | At equal draws | Outcome |
|---|---|---|---|---|---|
| w against o, a new farm | trails, 1.088 (1.039, 1.139) | level, 0.974 (0.945, 1.005) | 1.029 | 0.941 and 0.928: 0.934 | not adopted; leads at equal draws |
| sh against s, a new turbine from the start | trails, 1.067 (1.087, 1.048) | trails, 1.072 (1.101, 1.044) | 1.070 | 0.954 and 1.056: 1.004 | closed |
| c47h against c47, from 47 hours | trails, 1.116 (1.113, 1.118) | trails, 1.055 (1.042, 1.069) | 1.085 | 1.032 and 1.021: 1.027 | closed |

**The curves of a farm read as new,** the mean of the seeds against the zero-shot model.

| | 8,000 | 16,000 | 32,000 | 48,000 | 64,000 | Plateau |
|---|---|---|---|---|---|---|
| o, Kelmarsh | 0.613 | 0.552 | 0.536 | 0.508 | 0.492 | 56,000, at 0.481 |
| w, Kelmarsh | 0.659 | 0.614 | 0.559 | 0.538 | 0.517 | 56,000 |
| o, Penmanshiel | 0.556 | 0.549 | 0.529 | 0.521 | 0.500 | 40,000 |
| w, Penmanshiel | 0.602 | 0.592 | 0.529 | 0.506 | 0.491 | 56,000 |
| o, Hill of Towie (from Penmanshiel) | 0.881 | 0.861 | 0.879 | 0.880 | 0.907 | 16,000 |
| w, Hill of Towie (from both) | 0.858 | 0.844 | 0.837 | 0.846 | 0.857 | 16,000 |

- On Kelmarsh and Penmanshiel w falls to the last adapter. o does not: it reads 0.500 at
  56,000 and at 64,000 on Penmanshiel.
- Named as harm past the plateau, the last adapter 2 to 5 % above the best: o on Kelmarsh,
  o and w on Hill of Towie, sh on Penmanshiel.
- Kept adapters of one fit move by several per cent from one to the next: o on Kelmarsh,
  seed 2, reads 0.472 at 56,000 and 0.495 at 64,000. The plateau rule took that low point. At
  the same adapter, 64,000, w reads 1.054 [1.029; 1.079] of o on Kelmarsh and 0.984
  [0.959; 1.008] on Penmanshiel: the same outcome, a smaller loss.
- On Hill of Towie the gain is there by 8,000 to 16,000 steps and does not grow. From one
  source farm both seeds drift back (0.857 to 0.902, 0.865 to 0.912); from two, one does
  (0.831 to 0.864) and one does not (0.856 to 0.849).

**A farm of the fits' maker against its bar,** each arm at its plateau, two seeds' mean answer;
the bar's best member is the other farm's trees corrected by a ridge.

| | o | w | The zero-shot model |
|---|---|---|---|
| Kelmarsh | 0.531 [0.507; 0.557] | 0.581 [0.559; 0.606] | 1.179 [1.117; 1.249] |
| Penmanshiel | 0.570 [0.540; 0.600] | 0.561 [0.533; 0.589] | 1.199 [1.133; 1.266] |

**Hill of Towie read as new,** two seeds' mean answer at 16,000 steps; the bar's best member
reads the turbine's own hours and no farm.

| | w, from both farms | o, from Penmanshiel |
|---|---|---|
| Against the zero-shot model | 0.817 [0.799; 0.837]: carries | 0.830 [0.810; 0.853] |
| Against the bar | 0.569 [0.548; 0.591]: carries | 0.579 [0.558; 0.600] |
| Against the bar, without the converter's water | 0.596 [0.579; 0.613] | 0.609 [0.591; 0.626] |
| At 64,000 against the zero-shot model | 0.825 [0.804; 0.848] | 0.867 [0.847; 0.891] |

- w against o by the switch's rule: level, 0.980 (0.970, 0.990), and level at equal draws of
  Penmanshiel, 0.975 (0.982, 0.968). At 64,000 steps each, 0.952 [0.937; 0.965]. It decides
  nothing.
- Against the zero-shot model w leads within every group of temperatures, from 0.536
  [0.495; 0.577] on the main bearing to 0.868 [0.835; 0.904] on the hub and pitch hydraulics,
  and reads the same without the converter's water. One seed's adapter reads 0.831 and 0.856.
  Beside, not declared: each of the eleven turbines reads 0.78 to 0.84 and each year of
  starts 0.79 to 0.85.
- Told apart, as the farm's registered text asks: on the fourteen temperatures the
  publisher's description named, w reads 0.744 [0.729; 0.761] of the zero-shot model and
  0.611 [0.585; 0.636] of the bar; on the sixteen it described later, 0.830 [0.807; 0.855]
  and 0.543 [0.519; 0.566].
- Against the bar within the groups, w's interval holds 1 in four of nine: the generator's
  windings 0.911 [0.805; 1.022], the hub and pitch hydraulics 0.925 [0.824; 1.040], the main
  bearing 0.848 [0.781; 1.042], the transformer 0.912 [0.794; 1.046]. These rows leave out
  the windows an answer hits exactly, up to 1,815 of 7,938 on the main bearing. On Kelmarsh
  and Penmanshiel only the stator's interval reaches 1 (w on Kelmarsh, o on Penmanshiel).
- The bar holds no farm of the maker, and the zero-shot model alone reads 0.697
  [0.671; 0.723] of it: about two thirds of the lead over the bar, in logs, is the zero-shot
  model's own. The other maker's corrected trees read 1.55 to 1.63 of the bar's best member
  (1.25 to 1.6 in the trial).

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| w against o | Kelmarsh 0.97 to 1.14, Penmanshiel 0.97 to 1.06; not adopted | 1.088 and 0.974; not adopted |
| sh against s | 0.97 to 1.08; not adopted | 1.067 and 1.072; not adopted |
| c47h against c47 | 0.96 to 1.07; not adopted | 1.116, above, and 1.055; not adopted |
| At equal draws, the mean | w 0.91 to 1.00; sh and c47h 0.95 to 1.00 | 0.934; 1.004, just above, and 1.027, above |
| o against its bar | Kelmarsh 0.50 to 0.57, Penmanshiel 0.53 to 0.60 | 0.531 and 0.570 |
| Hill of Towie, w against the zero-shot model | 0.75 to 0.99 | 0.817 |
| Hill of Towie, w against its bar | 0.48 to 0.74 | 0.569 |

**Conclusions.**

1. A new turbine's corpus is its farm alone. Beside it at a third of the draws, the third farm
   costs 5 to 12 % on both farms and both rungs, and does not lead at equal draws.
2. Two source farms for one are not adopted for a farm read as new: at equal steps Kelmarsh
   trails and Penmanshiel is level. At equal draws of the base's farm they lead on both farms
   and both seeds (0.934), and the declaration then asks for a longer fit of that arm. It is
   not run: a departure from the declaration, decided on its cost of 60 to 180 units. The
   held-out reading keeps the base, the maker's other farm, for a farm of this maker read as
   new. Whether the third farm helps once the base's farm has its full draws stays open.
3. The lead on a farm read as new carries to the one farm of another maker read: w leads the
   zero-shot model by 18 % and the bar by 43 % on Hill of Towie, so the held-out reading may
   claim it there. The fit's own share is the 18 %, 14 to 17 % for one adapter.
4. On that farm the fit gains early and little, more steps add nothing, and one source farm
   fitted longer drifts back. A second source farm is not shown to help beyond halving the
   first's draws. The held-out reading's 256,000 steps were chosen on this maker's farms, so
   it states its steps for a farm of another maker in its own declaration.
5. Two arms 3 % apart lie inside the movement of one kept adapter at a constant rate: the
   outcomes rest on both seeds and both farms, the sizes are good to a few per cent.

**Limitations.** As declared, and: the longer fit was not run; Hill of Towie is one farm,
eleven turbines over three years of starts; its turbines' and years' rows, and the fourteen
and the sixteen apart, were read after the outcome.

## 2026-12-06 — measured: an interval over the turbines and the months of their starts holds its level where the interval over starts does not

**Question.** The held-out reading holds two, four and ten turbines. Does an interval over the
starts' dates, as every reading above took it, confirm a lead on a new turbine too easily? Does
an interval that adds the spread between the turbines hold its level, and what can it still
find?

**Conditions.**

| | |
|---|---|
| Instrument | `c20ee95` (run before the commit): the bootstrap and the rules of [ADR-0087](../adr/0087-a-lead-on-a-few-units-is-held-to-their-spread-as-well-as-the-occasions.md) in the package; `scripts/fleet_crossed_reading.py simulate` and `read` |
| Layout | the held-out reading's own: starts every 35 days through 2023 and 2024, 24 windows a start; Kelmarsh 2 turbines, Penmanshiel 4, two of them holding February to December 2023 alone; Hill of Towie 10 |
| Spreads | on the log ratio, from the cells of 2026-12-03 (starts of 2020 to 2022): a month 0.13 (measured 0.07 to 0.15), a turbine in a month 0.16, made of a start's 0.10 and a window's 0.6 over 24 windows (measured 0.11 to 0.18); the two farms' months uncorrelated (+0.01 and 0.00 over 26 shared months), read beside at 0.5 |
| Turbines | alike; normal at 0.05 (the new-farm rows read 0.01 to 0.09) and at 0.105 (the rows from the start of 2026-11-28); of two kinds at 0.33, a quarter far under the rest, as the 47-hour row of 2026-11-28 |
| A reading | 4,000 made-up readings a cell, 500 draws of the months each, seed 1; a bar of three members 0, 0.05 and 0.15 apart; Kelmarsh 0.15 under Penmanshiel; the answer the mean of two fits 0.023 apart each (the spread of 2026-12-02), whose variance the bootstrap is given; a family of four rows |
| Machine | M1 Pro, CPU, about 15 minutes. No fit, no held-out value |

**How often a lead is confirmed where none is planted** (a true ratio of 1; nominal 2.5 %).

| Layout, turbines | Starts' months alone | Turbines alone | Both spreads (ADR-0087) |
|---|---|---|---|
| Kelmarsh and Penmanshiel, alike | 5.5 % | 2.3 % | 0.1 % |
| normal, 0.05 | 7.9 % | 2.1 % | 0.4 % |
| normal, 0.105 | 14.4 % | 2.4 % | 0.8 % |
| two kinds, 0.33 | 33.8 % | 0.8 % | 0.7 % |
| Hill of Towie, alike | 5.1 % | 25.3 % | 1.2 % |
| normal, 0.05 | 6.9 % | 14.5 % | 1.3 % |
| normal, 0.105 | 11.2 % | 7.0 % | 1.5 % |
| two kinds, 0.33 | 28.0 % | 0.8 % | 0.6 % |

**What the interval of both spreads finds**, turbines normal at 0.105; alone, and at the level a
family of four holds its strictest row to.

| True ratio | Kelmarsh and Penmanshiel: a lead | in the family | at most 0.80 | in the family | Hill of Towie: a lead | in the family | at most 0.80 | in the family |
|---|---|---|---|---|---|---|---|---|
| 0.90 | 0.19 | 0.03 | 0 | 0 | 0.45 | 0.18 | 0 | 0 |
| 0.80 | 0.80 | 0.39 | 0.01 | 0.00 | 0.99 | 0.91 | 0.01 | 0.00 |
| 0.72 | 0.99 | 0.84 | 0.19 | 0.04 | 1.00 | 1.00 | 0.45 | 0.18 |
| 0.65 | 1.00 | 0.98 | 0.73 | 0.32 | 1.00 | 1.00 | 0.97 | 0.85 |

The upper edge lies 1.18 times the point on the six turbines and 1.12 on the ten. With turbines
of two kinds the six read a lead at a true 0.80 in 7 % of readings, at 0.65 in 83 % (22 % in the
family); the ten in 31 % and 100 % (97 %). The farms' months correlated at 0.5 change no cell by
more than about 0.03. A lead is held under Holm and a gain at the family's Bonferroni level: two
families, each at the level.

**Fewer months than turbines.** One farm, no lead planted, a month 0.13, a window 0.05, 2,000
made-up readings of 300 draws each; the share that confirms a lead, by the degrees of freedom
the sum is read at. No held-out layout has fewer months than turbines (23 for 6, 20 for 10): the
table guards other readings.

| Turbines | Months | Turbines apart | One fewer than the turbines | One fewer than the fewer of the two |
|---|---|---|---|---|
| 10 | 2 | 0.02 | 11.0 % | 0.5 % |
| 10 | 3 | 0.02 | 6.6 % | 1.9 % |
| 10 | 5 | 0.02 | 3.7 % | 2.3 % |
| 6 | 3 | 0.02 | 5.4 % | 1.9 % |
| 10 | 3 | 0.105 | 4.3 % | 0.3 % |
| 10 | 9 | 0.02 | 2.6 % | 2.4 % |
| 10 | 20 | 0.02 | 1.3 % | 1.3 % |

**The validation rows of 2026-12-03 read by both spreads**, with the fits' own spread added
(0.023 a fit, two fits) and the hours a record stood still left out (one window of 7,938 on Hill
of Towie, none elsewhere). The first row's point moves by weighing every turbine alike.

| Row | Turbines | Over starts (2026-12-03) | Both spreads | Each turbine |
|---|---|---|---|---|
| Kelmarsh and Penmanshiel as new farms, against the bar | 14 | 0.531 [0.507; 0.557] and 0.570 [0.540; 0.600] | 0.554 [0.514; 0.598] | 0.48 to 0.64 |
| Hill of Towie as a new farm, against the zero-shot model | 11 | 0.817 [0.799; 0.837] | 0.816 [0.778; 0.857] | 0.78 to 0.84 |
| against the bar | 11 | 0.569 [0.548; 0.591] | 0.569 [0.534; 0.605] | 0.53 to 0.60 |

Read on sets of turbines shaped as the held-out reading's (2 of 4 with 4 of 10; 5 or 10 of 11,
up to 300 sets a row, without the fits' spread), the interval held the value all the turbines
give every time.

**Conclusions.**

1. Drawn over the starts alone, an interval confirms a lead that is not there in 5 % to 34 % of
   readings of this layout, most where turbines differ. It answers for the turbines read, not
   for a new one.
2. Over the turbines alone it fails the other way, where a month's weather moves every turbine:
   25 % on ten turbines alike.
3. Both spreads added, read against Student's t, confirm a lead that is not there in at most
   1.5 % on these layouts. The held-out reading takes this interval, the turbines of every farm read as one. The
   degrees of freedom are those of the fewer of the turbines and the months: by the turbines'
   alone, three months on ten turbines confirm such a lead in 6.6 %.
4. On the six turbines of Kelmarsh and Penmanshiel it finds a lead of a fifth four times in five
   alone and two times in five in a family of four; the least gain of 0.80 is reached in a
   third of readings at a true 0.65. On Hill of Towie's ten it finds both far more often.
5. A row whose turbines fall into two kinds, as the 47-hour row did on validation, cannot be
   decided on six turbines. The held-out reading declares it descriptive.

**Limitations.** The spreads are those of the new-farm rows; the rows from the start and from 47
hours are entered by the range of their turbines' ratios alone, their fits' answers of 2026-11-28
being kept no longer. Turbine effects are normal or of two kinds, nothing between; a made-up
window is normal, and the bar's members share a window's noise, so the choice of a member in each
draw is barely exercised. A month joins two farms only where their starts fall in the same one
(17 of 23 months on this layout). The sets of validation turbines are drawn from 14 and 11, so
they show plausibility, not coverage. The column over the starts' months is a normal quantile on
the months' variance, not the registered bootstrap. A made-up row holds one comparison; a row of
two that must both hold is found less often. Over 4,000 readings a share near 1.5 % carries a
standard error of 0.2 points, over 2,000 near 2.5 % of 0.35. A form with the spread taken within
each farm was set aside: with the farms weighed alike and turbines of two kinds it confirmed a
lead that is not there in 1.8 % of 2,000 readings at a family's level of 0.5 %, where the form
taken read 0.05 %. That run's code is kept with the run's files, not in the history.

## 2026-12-06 — declared before the run: Hill of Towie's turbines read as new within their own farm

**Question.** By the interval over starts the recipe leads the farm's trees on new turbines of
two farms of one maker; from 47 hours on Penmanshiel it does not over turbines. Does it lead on
a farm of another maker, fitted on that farm's other turbines, from every hour since the start
and from 47 hours? The outcome decides whether the held-out reading carries a row for this
farm; this section claims nothing.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; Hill of Towie's hourly means of the eleven turbines read and its cells of 2026-12-02: the first month of 31 starts of 2020 to 2022, 7,938 windows of thirty temperatures, one of them left out by the registry's rule on hours a record stood still. The interval and the rules of [ADR-0087](../adr/0087-a-lead-on-a-few-units-is-held-to-their-spread-as-well-as-the-occasions.md) in the package, by `scripts/fleet_crossed_reading.py`. Reading scripts kept with the run's files apply the rules |
| Fits | the recipe: s (draws of 47 to 720 hours) and c47 (exactly 47), rank 8 at a constant rate of 10⁻⁴, batch 128, 64,000 steps kept every 8,000, compiled, seeds 1 and 2. The eleven turbines are dealt into four folds (three, three, three and two); a fold's fit reads the other folds' turbines before 2020 (392 or 441 series) and answers its own: 16 fits |
| Answers | every cell by its fold's fit at each kept adapter; an answer is the mean of the two seeds' |
| Machines | tier M: one session on a Colab card (RTX PRO 6000), four compiled fits at once, 6 to 7 card-hours and 65 to 80 units by the run of 2026-12-03 (11.8 card-hours for 28 fits, 20 of them of this context); the bars and the reading on the Mac (M1 Pro). Validation numbers |
| Tried first | 20 steps of each shape on fold 0 on the Mac, both kept adapters answering 480 cells within 8 % of the zero-shot model; every fit's record written with no model, each turbine answered by one fit that did not read it; the whole reading on stand-in answers of known ratios over this farm's cells and bars, which it returns; each of the four outcomes below read once on stand-ins over Kelmarsh's cells; thirteen deliberate breakages of the reading, each caught |

**The bars.** The farm's trees of normal behaviour, cut at 2020, the new turbine's fold left
out, with the tuning the other farms' bars had (2026-11-25 above): slower trees; every row, a
missing condition left missing; another farm beside, Penmanshiel or Kelmarsh, which a farm of
another maker allows through counterparts and with gaps alone. By that section's rule the three
corrections by the turbine's own hours are computed on the plain trees and on the variant with
gaps, which reads 0.970 [0.964; 0.977] of the plain trees. *Tuned*: the plain trees and the
four variants. *With the turbine's history*: those and the corrections. Read on these cells
before this section: the bar with history is lowest at the ridge on that variant, 0.754
[0.723; 0.783] of the plain trees; the zero-shot model reads 1.372 [1.240; 1.500] of the tuned
bar from 47 hours and 1.504 [1.419; 1.588] of the bar with history from the start.

**The declared rows**, every fold, days 2, 7 and 14 pooled.

| Row | Answer | Against |
|---|---|---|
| 1. A new turbine, from the start | s at 64,000 | the bar with the turbine's history |
| 2. A new turbine, 47 hours | c47 at 64,000 | the tuned trees |

**The rule.** Each row is read by the interval over the eleven turbines and the months of
their starts: the bar at the member the answer leads least by the mean over the turbines, the
fits' spread stated at 0.023 a fit, the answer the mean of two (2026-12-02). Windows of hours
a record stood still, and windows an answer hits exactly, are left out and counted. The two
rows are one family at a one-sided 2.5 % under Holm, the smaller p-value held to 1.25 %. No
gain is claimed.

| A row | What follows |
|---|---|
| its lead stands in the family | a candidate: the held-out reading carries the row, at steps settled first by a longer fit declared in its own section |
| its point at 1.0 or above | no lead: no row, and where the gap lies is found before any held-out value is used. An earlier kept adapter that reads lower is named beside and decides nothing here |
| its point under 1.0, no lead | open, and its own curve decides. Where the mean of the two seeds at 64,000 reads at most 0.97 of its level at 32,000 against the zero-shot model, by the geometric mean over windows, the longer fit is declared and the held-out reading's declaration names the row as uncertain; otherwise the held-out reading carries the row beside its family, descriptively |

*Plausibility, or stop and find the cause.* The session runs the packages the cell pins and
torch 2.14.1, which the cell checks before the first fit. Every fit reaches its steps with
every adapter kept, finite losses and its last five logged losses under its first five; its
record is the one written from this tree with no model. Every answer gives at least 0.99 of
the cells the zero-shot model gives; no member of a bar answers under 0.95 of them. At 8,000
steps each arm's mean of two seeds reads under 1.0 of the zero-shot model on its rung.

**Read beside** (descriptive): each row by the interval over starts, by each seed and by each
turbine; each kept adapter against the zero-shot model and against its bar; s from 47 hours
against the tuned trees; the rows within each group of temperatures and without the
converter's water; the rows by day.

**Predictions.** The sources do not tell a candidate from an open row or from no lead.

| | Prediction | From |
|---|---|---|
| Row 1 | 0.55 to 1.10 | the zero-shot model's 1.419 to 1.588 of the bar, times 0.39 to 0.69 of the zero-shot model. The lower end is the other farms' fold 0 at 64,000 (0.389 and 0.406, 2026-11-28); the upper is this farm read as new from another maker's, 0.817 [0.799; 0.837], times what a farm's own turbines gave the others over a farm read as new, 0.77 to 0.82. No lead from 0.665 of the zero-shot model; by the stand-ins' spread, a candidate under about 0.90 of the bar |
| Row 2 | 0.48 to 1.13 | 1.240 to 1.500 times 0.385 to 0.75: the other farms' fold 0 (0.385 and 0.458); the upper end as in row 1, wider for the shorter context (judgement). No lead from 0.729 of the zero-shot model; a candidate under about 0.83 of the bar |
| A row's upper edge over its point | 1.05 to 1.18 | this farm's rows read as new (1.05 and 1.06, 2026-12-06 above), the simulation's ten turbines (1.12), this farm's stand-ins (1.10 and 1.18) |
| A row's curve at 64,000 over 32,000 | 0.91 to 1.03, on either side of the rule's 0.97 | the other farms' fold 0 fell to 0.91–0.94 of their level at 32,000; this farm read as new rose to 1.02–1.03 |

**Limitations.** One farm of this maker, its eleven turbines over three years of starts,
dealt into folds whose turbines share their fits. The recipe and its steps were chosen on the
other maker's farms; read as new, this farm's curves were lowest at 16,000 steps. Nothing was
chosen on these cells but the bar's tuning; a bar is read at its best member, which favours
the bar; the answer is the mean of two seeds, a bar one fit. By the stand-ins' spreads a true
ratio of 0.90 is confirmed in about half the readings on row 1 and in a fifth or fewer on
row 2, whose turbines spread more than the simulation assumed; a true 0.95 reads at 1.0 or
above in about 12 % and 25 %. The fits' spread is this farm's two seeds' read as new (0.831
and 0.856) and the other farms'. One temperature, the converter's water, carries much of a
window's loss. A new turbine's readings are scored by statistics fitted on all eleven
turbines before 2020, its own among them, for the forecaster and the bars alike. Five of the
31 starts fall in the farm's blade retrofit from July 2022 (T13's was in 2021); row 2's trees
carry no correction by a turbine's own hours, so a shift there may favour the forecaster. The
farm reads five operating conditions where the others read six.

## 2026-12-07 — measured: fitted on their own farm's other turbines, the forecaster leads Hill of Towie's trees on new turbines from the start and from 47 hours

**Question.** As declared above: does the recipe lead the farm's trees on new turbines of a
farm of another maker, fitted on that farm's other turbines, from every hour since the start
and from 47 hours?

**Conditions.** Declared and fitted at `f97b8e420`, tier M, validation numbers.

- One Colab session on an RTX PRO 6000: 5.0 card-hours by the card's own log for 16 fits and
  32 answers, against 6 to 7 declared.
- The notebook disconnected before the session ended and its printed output was lost. The
  reading takes the files the session wrote to its folder: each of the 16 fits and the 32
  answers ended with status 0.
- Plausibility held on every clause: the pinned packages and torch 2.14.1; every fit at
  64,000 steps with eight adapters kept, finite losses that fall (the fits' mean: s 0.095 to
  0.081, c47 0.149 to 0.132) and the record written for it with no model; every answer on
  each of the 238,126 cells; no member of a bar left out; at 8,000 steps 0.617 and 0.656 of
  the zero-shot model.
- One window lies in an hour a record stood still and is left out; none is hit exactly. Each
  row reads 7,937 windows of eleven turbines.
- A script that shares no code with the reading returns both rows' points to four digits and
  every turbine's ratio to three.

**The declared rows,** the mean of two seeds at 64,000 steps. The interval is over the eleven
turbines and the months of their starts, ten degrees of freedom; in brackets after the
outcome, the row's level against the zero-shot model over its level at 32,000 steps.

| Row | The bar at | Ratio | p | Outcome | Over starts | Each seed | Each turbine |
|---|---|---|---|---|---|---|---|
| 1. From the start, against the bar with the turbine's history | the ridge on the trees with gaps | **0.689** [0.633; 0.751] | 0.000001 | candidate (0.910) | 0.690 [0.655; 0.724] | 0.735, 0.728 | 0.60 to 0.75 |
| 2. From 47 hours, against the tuned trees | the trees with gaps | **0.688** [0.597; 0.793] | 0.00008 | candidate (0.917) | 0.688 [0.635; 0.738] | 0.729, 0.715 | 0.52 to 0.87 |

Both leads stand in the family of two under Holm. The spreads on the log, row 1 and row 2:
months 0.026 and 0.038, turbines 0.023 and 0.048; the fits' is the stated 0.023, 0.016 for
the mean of two.

**The curves,** the mean of two seeds at each kept adapter.

| | 8,000 | 16,000 | 24,000 | 32,000 | 40,000 | 48,000 | 56,000 | 64,000 |
|---|---|---|---|---|---|---|---|---|
| s from the start, of the zero-shot model | 0.617 | 0.552 | 0.532 | 0.504 | 0.487 | 0.466 | 0.466 | 0.458 |
| c47 from 47 hours, of the zero-shot model | 0.656 | 0.596 | 0.566 | 0.547 | 0.536 | 0.516 | 0.508 | 0.502 |
| s from the start, of its bar | 0.928 | 0.830 | 0.800 | 0.758 | 0.732 | 0.701 | 0.702 | 0.690 |
| c47 from 47 hours, of its bar | 0.900 | 0.818 | 0.777 | 0.751 | 0.735 | 0.708 | 0.697 | 0.688 |
| s from 47 hours, of the tuned trees | 0.945 | 0.874 | 0.838 | 0.805 | 0.779 | 0.756 | 0.753 | 0.742 |

**Read beside,** by the interval over starts, descriptive.

| | Row 1 | Row 2 |
|---|---|---|
| Day 2 | 0.752 [0.698; 0.805] | 0.687 [0.623; 0.748] |
| Day 7 | 0.683 [0.647; 0.719] | 0.689 [0.638; 0.740] |
| Day 14 | 0.641 [0.594; 0.685] | 0.689 [0.610; 0.766] |
| Without the converter's water | 0.696 [0.665; 0.728] | 0.697 [0.651; 0.747] |
| Converter | 0.521 [0.477; 0.567] | 0.411 [0.359; 0.464] |
| Cabinets, brake and nacelle | 0.544 [0.516; 0.570] | 0.586 [0.549; 0.625] |
| Gearbox | 0.702 [0.664; 0.742] | 0.769 [0.680; 0.854] |
| Transformer | 0.717 [0.669; 0.776] | 0.965 [0.882; 1.063] |
| Generator bearings | 0.756 [0.691; 0.830] | 0.960 [0.869; 1.053] |
| Hub and pitch hydraulics | 0.808 [0.765; 0.852] | 0.801 [0.731; 0.883] |
| Generator windings | 0.812 [0.736; 0.895] | 0.774 [0.701; 0.851] |
| Main bearing | 1.088 [0.993; 1.194] | 1.050 [0.923; 1.192] |

A group's bar is read at its own best member. In the converter's and the main bearing's
groups three or four windows an answer hits exactly are left out. Against the plain trees the
rows read 0.520 [0.481; 0.555] and 0.668 [0.617; 0.717]; s from 47 hours reads 0.742
[0.684; 0.798] of the tuned trees.

**Predictions.**

| | Prediction | Outcome |
|---|---|---|
| Row 1 | 0.55 to 1.10 | 0.689 |
| Row 2 | 0.48 to 1.13 | 0.688 |
| A row's upper edge over its point | 1.05 to 1.18 | 1.09 and 1.15 |
| A row's curve at 64,000 over 32,000 | 0.91 to 1.03 | 0.910, at the lower edge, and 0.917 |

**Conclusions.**

1. Both rows are candidates: the held-out reading carries a row for Hill of Towie's new
   turbines from the start and one from 47 hours. Each row reads below 1 on every turbine
   and at each seed alone, and from 47 hours the turbines spread twice as wide as from the
   start.
2. The steps are not settled. Both curves read 8 to 9 % lower at 64,000 steps than at
   32,000, most of it by 48,000: since then s falls 2 % and c47 3 %. This farm read as new
   from the other maker's farms was lowest at 16,000. The longer fit the declaration asks for
   is to be declared in its own section.
3. The lead is not the converter's water alone: without it the rows read 0.696 and 0.697. It
   is largest on the converter and on the cabinets, brake and nacelle. On the main bearing
   there is none on either row, and from 47 hours none on the transformer and the generator
   bearings.
4. From the start the lead grows from 0.75 on day 2 to 0.64 on day 14, against a bar whose
   corrections read the same hours. From 47 hours it stays at 0.69.
5. The mean of two seeds' answers reads 4 to 6 % lower than either seed. From 47 hours the
   fit on draws of exactly 47 hours reads 7 % lower than the fit on longer draws, where the
   other maker's farms gave 16 and 21 % (2026-11-28).

No gain was declared and none is claimed.

**Limitations.** As declared, and: the session's printed output is lost, so the session is
known by its files alone; the days, the groups and the seeds are read by the interval over
starts, which confirms too easily on a few turbines; the steps a held-out row takes are not
chosen yet, and cells that choose them no longer read those steps without bias.

## 2026-12-08 — declared before the run: twice the rows a step, at equal rows read, and the card's layouts

**Question.** The recipe fits at a batch of 128 rows, about six spans of a turbine a step,
which the Mac's memory once set; the library's own is 256. At equal rows read, does a fit at
256 learn as well as one at 128, and does a row cost less on the card? The outcome sets the
batch of the longer fits that settle the held-out reading's steps; this section claims nothing.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; the step run's cells and its answers at batch 128 (2026-12-01 above), kept; reading scripts kept with the run's files apply the rule |
| Fits | the step run's six again — fold 1 left out, the cut of 2022, Penmanshiel s and c47, Kelmarsh c47, seeds 1 and 2, rank 8 at a constant rate of 10⁻⁴, compiled, four to a card in the same order — at batch 256 for 64,000 steps kept every 8,000. Built from this tree, their series equal the step run's to the bit (536 and 207 series, digests `455b234c…` and `3143ab3d…`, computed at both commits) |
| Answers | every kept adapter on the step run's cells of 2022: 4,075 on Kelmarsh, 8,144 on Penmanshiel; an answer is the mean of the two seeds' |
| Machines | tier M: one Colab session (RTX PRO 6000), about 3.5 card-hours and 40 units with the layouts below, if a row costs what it did; torch 2.14.1 built for CUDA 13.0, as the step run's, checked before the first fit; the answers on Kaggle (two T4s, free), going on from the session's ledger once it shows every fit published; the reading on the Mac. Validation numbers |
| Tried first | each shape for 20 steps at batch 256 on the Mac (MPS), its record and adapters as declared, an adapter answering 8,007 of Penmanshiel's 8,144 cells as the step run's did; the whole reading on stand-ins of each outcome — no worse and cheaper, worse, no cheaper — each returning its outcome and the step run's own curves (0.327, 0.367 and 0.368 of the zero-shot model at 128,000); thirteen deliberate breakages of the checks, each caught |

**The rule.** An adapter kept at k steps at 256 has read the rows of the step run's at 2k: each
pair is compared window by window, by the geometric mean of their loss ratios, days 2, 7 and
14 pooled. A farm and arm's band is the geometric mean of its three last pairs, k of 48,000 to
64,000 against 96,000 to 128,000. A row's cost is the card's rows a second while the four
Penmanshiel fits share it alone, each fit's pace read off its progress bar from its tenth
minute to the end of that phase, against the step run's logs read the same way (9,131 rows a
second). **Batch 256 is taken** where each of the three bands reads 1.03 or less, their
geometric mean 1.00 or less, and a row costs 0.80 of the step run's or less.

| Outcome | What follows |
|---|---|
| taken | the length run, the transfers and the held-out reading fit at 256, at half the steps that would be fitted at 128, kept every 8,000 |
| learns no worse, costs more than 0.80 | 128 stays; 256 is a variant for the product's fits |
| learns worse | 128 stays, the rows' gap named; a rate scaled with the batch is a variant, not tried here |

*Plausibility, or stop and find the cause.* The session runs the packages the cell pins and
torch 2.14.1. Every fit reaches its steps with every adapter kept, finite losses and its last
five logged losses under its first five; its record names the turbines, cut, seed, context,
batch, series and rate its label says. Colab answers the screen's anchor adapter on each farm
as the step run did, within 0.001 on every cell; Kaggle answers one adapter, the probe, as
Colab did, within 0.001 on every cell. Every answer gives at least 0.99 of the cells the
zero-shot model gives. The session runs on the step run's card, and its four Penmanshiel fits
start within a minute of one another, once each.

**The card's layouts** (read beside, decide nothing here). Before the fits, the same session
runs the bridge's fits for seven minutes a layout, reading each fit's pace from a minute after
its bar first moves:
six and eight fits at once, half s and half c47; four c47 fits as compiled by default; the
same four replayed as CUDA graphs (`--compile-mode reduce-overhead`). The longer fits take the
layout of the most rows a card-hour in their mix. A compiler's mode that gains 10 % or more
enters a fit only after its adapters answer within the seeds' spread of the default's, in a
section of its own.

**Predictions** (judgement: no run has fitted this recipe at another batch).

| | Prediction | From |
|---|---|---|
| A band | 0.97 to 1.05 | under the critical batch twice the batch at half the steps reads about as far (McCandlish et al., 2018); six spans a step is small for a model this size |
| A row's cost | 0.65 to 1.0 | judgement: the card reads busy 98–99 % of the time with four fits (2026-11-28 above), but that share counts the time any kernel runs, not how much of the card it fills, and a model of this size fills little of it a row |

**Limitations.** One fold, one cut, three farm and arm pairs, to 128,000 steps' rows at 128:
the longer fits read beyond the bridge. The step run ran transformers 5.22.1 and accelerate
1.15.0, the session 5.23.0 and 1.16.0; the screen's adapter answered alike under both
(2026-12-03), a fit's trajectory under both is unread. The rate is held at 10⁻⁴; a rate
scaled with the batch might learn more at 256 and is not read. Hill of Towie, whose series
hold 35 rows to the others' 23, is not bridged.

## 2026-12-09 — amended before the run: an A100 in place of the RTX PRO 6000

**Why.** For two days Colab has offered no RTX PRO 6000, the step run's card. The bridge runs on
an A100 (40 GB) instead. The section above holds except where the table below says otherwise;
its plan for the RTX PRO 6000 is kept for when that card returns.

| | Declared on 2026-12-08 | On an A100 |
|---|---|---|
| A row's cost | the session's four Penmanshiel fits at 256 against the step run's logs at 128 (9,131 rows a second) | read on the session's own card: before the run, the same four fits at 128 and then at 256, twenty minutes each, each fit's pace from its seventh minute to the end of its phase and within 5 % between the window's halves, so that no compiling falls inside it; the threshold, 0.80, stands |
| The card's layouts | six and eight fits at once; four c47 fits by default and as CUDA graphs | six and eight dropped: the step run's four fits peaked at 16,715 MiB at 128, so six at 256 would need about 45 GB; four c47 fits both ways kept |
| The card | the session runs on the step run's card | the bench and the run on an A100 of one name and memory; no fit of the cost's phases runs out of the card's memory, and the run starts only once the bench's table says both cost phases can be read |
| Machines | about 3.5 card-hours and 40 units | about 6 card-hours at 0.62 of the RTX PRO 6000's pace (by the A100's trial of 2026-12-02 above) and about 57 units at 9.6 an hour |
| Tried first | the whole reading on stand-ins of each outcome | the same on stand-ins of an A100 session, whose bench runs at 0.62 of the step run's pace: each outcome returned, a row costing 0.77 and 1.00 as made; seventeen deliberate breakages of the checks that apply on an A100, the card's and the bench's six among them, each caught |

The predictions stand.

**Limitations added.** The learning half compares fits at 256 on an A100 with fits at 128 on an
RTX PRO 6000. Both cards run bf16 with TF32 under the same torch build; they sum in another
order, whose effect on a fit's trajectory is unread and taken to be within the seeds' spread. A
row's cost on the A100 does not carry to the RTX PRO 6000; a later run there reads it again. The
cost's phases read about twelve minutes of four fresh fits, not the run's whole shared phase, and
always 128 first, on a compiler's cache the 256 phase may find warm; the window opens after the
compiling either way.

## 2026-12-12 — measured: a row at batch 256 costs no less on any card tried, so the recipe keeps 128

**Question.** As declared on 2026-12-08 and amended on 2026-12-09: at equal rows read, does a
fit at 256 learn as well as one at 128, and does a row cost less on the card?

**Conditions.** Declared at `4fddb697c`, amended at `378935f15`; tier M, validation numbers.
- Two A100 benches, each four Penmanshiel fits at 128 and then at 256 for twenty minutes, read
  from the seventh minute: an A100 of 40 GB on 2026-12-09, one of 80 GB on 2026-12-10. Every fit
  stayed within the card's memory and every window's halves within 1 %.
- One session on the RTX PRO 6000 on 2026-12-12: the layouts' bench, then the run. The run was
  stopped by hand after 1,330 s, once its four Penmanshiel fits had shared the card from the
  tenth minute for over ten minutes (to 1,266 s), with no adapter past 8,000 steps.

**A row's cost** at 256 against 128, the declared statistic:

| Card | Rows a second at 128 | At 256 | A row's cost | Read on |
|---|---|---|---|---|
| RTX PRO 6000 | 9,131 (the step run) | 7,444 | **1.227** | the run's own fits, 600–1,266 s |
| A100, 80 GB | 5,137 | 5,374 | **0.956** | its bench |
| A100, 40 GB | 4,959 | 4,977 | **0.997** | its bench |

The threshold is 0.80. No card comes near it. On the RTX PRO 6000 a row costs more at 256. In the
layouts' bench at 256 the c47 fits ran near the s fits' pace beside them (six at once: s 4.2–4.3
steps a second, c47 4.7–4.9), where four c47 fits alone ran 21.7–22.9 each, 22,721 rows a
second. At 128 the step run's c47 fits ran 21 beside s fits at 15.

**The card's layouts** (read beside): at 256, six fits at once gave 6,998 rows a second and eight
gave 6,514, both under the step run's four at 128. Four c47 fits replayed as CUDA graphs gained
1.4 % (23,038 against 22,721 rows a second), under the 10 % that would let a compiler's mode in.

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| A row's cost | 0.65 to 1.0 | RTX PRO 6000 1.227, above the range; A100 0.956 and 0.997, in it |
| A band | 0.97 to 1.05 | not read |

**Outcome.** Both rows of the declared table left open, "learns no worse, costs more than 0.80"
and "learns worse", keep 128. The length run, the transfers and the held-out reading fit at 128.
The learning half was not read: no outcome of it could have changed this one.

**Conclusions.**

1. Batch 256 does not make a row cheaper on the RTX PRO 6000 or on either A100; the recipe keeps
   128.
2. The s fits (up to 720 hours of context) set the cost: four c47 fits alone at 256 ran 2.5 times
   the rows of the step run's mixed four, and beside s fits at 256 they ran near the s fits' pace.
   The mechanism is not measured.
3. An A100 runs this recipe at 0.54 (40 GB) to 0.56 (80 GB) of the RTX PRO 6000's rows a second.

**Limitations.** The run's cost rests on eleven minutes of its shared phase, not the whole of
it, as declared; the window's halves agree within 5 %, and the cost lies 0.43 above the
threshold. The A100's amendment let its run start once the bench could be read; it was not
started, because its cost could no longer change the outcome. Whether 256 learns as well per row
is unread.

## 2026-12-12 — declared before the run: the recipe's steps up to 512,000, and a probe of twice the rate

**Question.** From 128,000 to 256,000 steps the curves of 2026-12-01 still fell 6–10 %. On
another fold, how far past 256,000 does the recipe gain? The outcome sets the steps of the
held-out reading's rows from the start and from 47 hours. Beside: does twice the rate reach in
half the steps what 10⁻⁴ reaches?

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; fold 2's cells of 2022 and its bars, built at the cut of 2022 as the step run's were; reading scripts kept with the run's files apply the rule |
| Shape | fold 2 left out: Penmanshiel's 04 and 13 (of five folds), the fits reading the other eight turbines before 2022, 536 series; Kelmarsh's 4 (of four), the fits reading 1, 3 and 5, 207 series |
| Fits | the recipe (rank 8, a constant rate of 10⁻⁴, batch 128, compiled) for 512,000 steps kept every 16,000, seeds 1 and 2: Penmanshiel s and c47, Kelmarsh c47 in the slots Penmanshiel's c47 frees. The probe: Penmanshiel c47 at 2·10⁻⁴ for 128,000 steps kept every 16,000, seeds 1 and 2, in the slots Penmanshiel's s frees. 8 fits, four to a card |
| Cells | the fold's starts in 2022, first month, days 2, 7 and 14: Penmanshiel 20 starts, 8,127 cells; Kelmarsh 10 starts, 4,075 cells |
| Machines | tier M: one Colab session on the step run's card (RTX PRO 6000), about 12.5 hours and 150 units by the step run's paces; every kept adapter answered in the session; the reading on the Mac. Validation numbers |
| Tried first | each shape for 20 steps on the Mac (MPS), its record naming fold 2's turbines, series, rate and steps, an adapter of each farm answering 8,007 and 4,063 cells, as many as the zero-shot model; the whole reading on stand-ins of two outcomes (curves falling to 512,000 and a probe twice as fast; curves levelling and a probe no faster), each returning its outcome; the rule on made-up curves; seventeen deliberate breakages of the checks, each caught |

**The rule.** Each arm's answer is the mean of two seeds' answers, its curve read against the
zero-shot model in five bands of three kept adapters, each the geometric mean of its three
ratios: around 64,000, 128,000, 256,000 and 384,000, each centred on its step, and 512,000
(480,000 to 512,000). The band at 256,000 is centred, where the step run's ended at it. s is read
from the start, c47 and the probe from 47 hours, as on 2026-12-01. On each farm read, the arm's
steps are the fewest of the five whose band reads within 3 % of the best band; its steps for the
held-out reading are the larger over the farms read (s on Penmanshiel, c47 on both). On made-up
curves with 2–4 % noise on each kept adapter, the true steps being the rule's on the curve
without noise, the two seeds' mean picks them 70–98 % of the time where a curve stops falling by
256,000, and 42–71 % where it still falls at 512,000. Its errors lean to more steps, which costs
compute, not accuracy; it picks fewer at most one time in fourteen.

**The averaged answer** (declared now, read once Hill of Towie's own curves are fitted, on five
pairs of a farm and an arm: these three and Hill of Towie's s and c47). At each arm's steps N,
the mean of six answers, the adapters at N − 32,000, N − 16,000 and N of both seeds, against the
two seeds' answers at N. **Taken** where every pair's geometric mean ratio is under 1 and the
upper edge of the joint interval is under 1: the joint ratio is the geometric mean over the pairs
of their ratios, its 95 % interval from the dates of each farm's starts drawn again within the
farm, one draw for all of a farm's pairs. On five pairs of the runs of 2026-12-03 (adapters at
32,000, 48,000 and 64,000), drawn again as new samples of ten dates a farm, as fold 2 has, the
rule took an averaging that does nothing in 1.4 % of samples, one worth 2 % on every pair in
58 %, and one worth 3 % in 86 %. With those runs' 30 or 31 dates a farm: 1.3 %, 91 % and 99 %.

*Plausibility, or stop and find the cause.* The session runs on the step run's card under the
packages the cell pins and torch 2.14.1 built for CUDA 13.0. Every fit reaches its steps with
every adapter kept, finite losses and its last five logged losses under its first five; its
record names the farm, turbines, cut, seed, context, rate, batch, steps and series its label
says. The session answers the screen's s adapter of seed 1 at 64,000 on each farm's fold 0 as
the step run did, within 0.001 on every cell. Every answer gives at least 0.99 of the cells the
zero-shot model gives, the same cells by their keys.

**Read beside** (descriptive): the curves; each arm against its bar at each band's steps (s from
the start against the bar with history, c47 from 47 hours against the tuned trees); the probe's
curve beside c47's. Where the probe's band at 64,000 reads within 3 % of c47's at 128,000 or
below, a screen of the rate on every arm is proposed before the held-out reading; otherwise the
rate waits for the product's fits.

**Predictions.**

| | Prediction | From |
|---|---|---|
| s, the band at 512,000 against 256,000 | 0.90 to 1.00: steps 256,000 to 512,000 | 0.90 from 128,000 to 256,000 on fold 1; each doubling has gained less or as much (judgement) |
| c47, the same, each farm | 0.92 to 1.01: steps 256,000 to 512,000 | 0.94 and 0.90 on fold 1; on Penmanshiel the gain per doubling fell from 0.88 to 0.94 |
| s against the bar with history at its steps, Penmanshiel | 0.55 to 0.85 | fold 1 at 256,000, 0.658 [0.603; 0.720], times the steps' gain; another fold's turbines (judgement) |
| c47 against the tuned trees at its steps | Penmanshiel 0.47 to 0.80, Kelmarsh 0.55 to 0.95 | fold 1 at 256,000, 0.586 [0.515; 0.659] and 0.703 [0.636; 0.771], the same way |
| The probe's band at 64,000 against c47's at 128,000 | 0.97 to 1.08 | judgement: under Adam twice the rate seldom halves the steps |
| The averaged answer against the last, each pair | 0.96 to 1.01 | 0.961 to 1.008 on the five pairs of 2026-12-03 above, by this run's script; at 512,000 adapters 32,000 apart lie closer on the curve (judgement) |

**What it changes.** The held-out reading fits each arm for the steps read here, on both farms:
at 512,000 it costs about twice the fits at 256,000. The averaged answer, once read on five
pairs, sets whether every held-out answer is the mean of six. The probe sets only whether a
screen of the rate comes before the held-out reading.

**Limitations.** s on one farm; c47 on Kelmarsh on one turbine, whose noise can only push the
steps up. The fits read 0.68 and 0.64 of the held-out corpus. The steps and the rows come from the
same cells, which flatters the rows a little. The probe is one shape on one farm to 128,000 steps
and says nothing of a higher rate's plateau. A fit does not resume within itself: a session lost
after hours refits the fits then running from their start.

## 2026-12-12 — amended before the run: an A100 beside the RTX PRO 6000

**Why.** Colab offers the RTX PRO 6000 seldom these days, and an A100 now and then. The session
may run on either. The section above holds except where the table below says otherwise.

| | Declared above | Amended |
|---|---|---|
| The card | the step run's | the step run's, or an A100 of 40 or 80 GB, as the session's record names it |
| The anchors | within 0.001 of the step run's on every cell | the same on the step run's card; on an A100 within 0.001 on all but at most two windows a farm, and within 0.05 on every cell |
| Machines | about 12.5 hours and 150 units | on an A100 about 22 hours at 0.54–0.56 of the pace (2026-12-12 above) and 210–250 units, under Colab's 24 |
| Tried first | the reading on stand-ins of two outcomes; seventeen breakages, in fact eighteen (an answer on other cells, added after review) | also on a stand-in of an A100 session, its anchors 0.03 apart on one window, read through; twenty breakages in that mode, the card's and the anchors' among them, each caught |

**The anchors' tolerance.** The answers run in fp32 on either card, but a window of extreme
values may sum otherwise. On the Mac (MPS), a device further from either card, the anchors of
both farms answered 36,509 of 36,526 cells within 0.0001 of the step run's card. The other 17
cells, one window (Penmanshiel's 08, the start of 2021-01-17, values down to −14.9), lay up to
0.030 apart.

The predictions stand.

**Limitations added.** Fits on an A100 sum in another order under the same torch build; their
curves are taken to lie within the seeds' spread of the RTX PRO 6000's, which is unread. The
anchors' tolerance rests on the Mac, not on an A100. A session lost on an A100 after hours costs
more: its fits of s run about 17 hours each.

## 2026-12-12 — declared before the run: Hill of Towie's own steps up to 512,000, and the averaged answer on five pairs

**Question.** Fitted on its own farm's other turbines before 2020, the forecaster led Hill of
Towie's trees on new turbines at 64,000 steps, its curves still falling (0.910 and 0.917 of the
level at 32,000; 2026-12-07 above). How many steps does this farm take for the held-out reading's
row of a new turbine within it, from the start and from 47 hours? Second, with these curves the
averaged answer's rule, declared above, is read on its five pairs.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; fold 2's cells of 2022 and the farm's bars, built at the cut of 2022 as the screen's were; reading scripts kept with the run's files apply the rules |
| Shape | fold 2 left out (T05, T13 and T20 of four folds), the fits reading the other eight turbines before 2022, 584 series |
| Fits | the recipe (rank 8, a constant rate of 10⁻⁴, batch 128, compiled) for 512,000 steps kept every 16,000, s and c47, seeds 1 and 2; 4 fits, four to a card |
| Cells | every start of the fold in 2022, first month, days 2, 7 and 14: 30 starts on 10 dates, 20,310 cells |
| Machines | tier M: one Colab session after the one above, on the step run's card (about 10 to 12 hours and 120 to 145 units by the screen's paces) or an A100 (about 18 to 21 hours and 240 to 275 units at Colab's 13.1 an hour for one of 80 GB), the longer if the s fits gain no pace once the c47 fits end, which no run has timed; every kept adapter answered in the session; the reading on the Mac. Validation numbers |
| Tried first | each shape for 20 steps on the Mac, its record naming fold 2's turbines, series and steps, an adapter answering all 20,310 cells; the anchor (below) answered on the Mac 64,140 cells, one window past 0.001 of the screen's card, at most 0.0039; the whole reading, with session A's on its stand-ins, on stand-ins of three outcomes (curves falling, levelling, and an averaging that loses), each returning its outcome; eighteen deliberate breakages, nineteen in an A100's mode, each caught |

**The rule.** The steps of each arm, s from the start and c47 from 47 hours, are read on this farm
alone by the five-band rule declared above (the fewest steps whose band reads within 3 % of the
best). The farm is read as the screen read it: the windows of hours a turbine's record stood
still are left out, and a window an answer hits exactly is left out and counted.

**The averaged answer** is then read as declared above, on its five pairs: Penmanshiel s and c47
and Kelmarsh c47 at session A's steps, and Hill of Towie's s and c47 at the steps read here, the
latter read as this farm is read.

*Plausibility, or stop and find the cause.* As declared above, on the step run's card or an
A100, except the anchor, which is: the screen's s adapter of fold 2, seed 1, at 64,000 answers the screen's cells
of fold 2's turbines (64,140) as the screen did, within 0.001 on every cell; on an A100 on all
but at most two windows, and within 0.05 on every cell.

**Read beside** (descriptive): the curves; each arm against its bar at each band's steps (s
against the bar with history, c47 against the tuned trees, as the screen's rows, though each
with the interval over its starts, not over the turbines and the months); and the bands
of the starts before July 2022 and from it, apart, since the farm's blades were replaced from
that month, at dates not known turbine by turbine.

**Predictions.**

| | Prediction | From |
|---|---|---|
| Each arm, the band at 512,000 against 256,000 | 0.92 to 1.01: steps 256,000 to 512,000 | the screen's curves 9 % down from 32,000 to 64,000; on the Senvion farms 256,000 read 0.90, 0.94 and 0.90 of 128,000 (2026-12-01); each doubling gains less (judgement) |
| s against the bar with history at its steps | 0.45 to 0.75 | the screen, 0.689 [0.633; 0.751] at 64,000, times the steps' gain; another cut, one fold (judgement) |
| c47 against the tuned trees at its steps | 0.45 to 0.80 | the screen, 0.688 [0.597; 0.793], the same way |
| The second half's band at each arm's steps against the first's | s 0.95 to 1.03, c47 1.00 to 1.10 | the screen's level at 64,000 on every turbine, read by period (a look kept with these files, standing hours not left out): 0.99 for s, 1.05 for c47; widened, one fold (judgement) |
| The averaged answer against the last, each pair | 0.96 to 1.01 | as declared above; on the runs of 2026-12-03, Hill of Towie read as a new farm, 0.968 at 32,000 to 64,000 by this run's script |

**What it changes.** The held-out reading fits Hill of Towie for the steps read here, for its row of
a new turbine within the farm. The averaged answer, taken or not, sets whether every held-out
answer is the mean of six adapters' or of the last two.

**Limitations.** One fold of three turbines, ten dates. These fits read the farm before 2022,
before most of its blades were replaced, and half of their cells come after; the held-out
reading's fits read half a year after. The steps and the rows come from the same cells. On ten
dates a farm the averaged answer's rule takes a gain of 2 % on every pair a little over half the
time.

## 2026-12-12 — declared before the run: the steps of a new farm of the same maker, up to 256,000

**Question.** The held-out reading has a row of a new farm of the same maker: a fit on every read
turbine of the other Senvion farm answers this one's. At the cut of 2020 that fit levelled by
56,000 steps on Kelmarsh and 40,000 on Penmanshiel, Kelmarsh's last adapter 2–5 % above its best
(2026-12-03). At the cut of 2022 a farm's own fits gained past 128,000 where at the earlier cut
they had levelled by 96,000 (2026-12-01). How many steps does the transfer take at the later cut?
This section claims nothing else.

**Conditions.**

| | |
|---|---|
| Instrument | the commit that adds this section; each farm's cells of 2022 on every read turbine, built at the cut of 2022; reading scripts kept with the run's files apply the rule |
| Fits | the arm o: Kelmarsh read as new from Penmanshiel's ten read turbines (670 series), Penmanshiel from Kelmarsh's four (276), each before 2022, draws of 47 to 720 hours; the recipe (rank 8, a constant rate of 10⁻⁴, batch 128, compiled) for 256,000 steps kept every 16,000, seeds 1 and 2; 4 fits, four to a card |
| Cells | the farm's read turbines' starts in 2022, first month, days 2, 7 and 14: Kelmarsh 40 starts on 10 dates, 16,266 cells; Penmanshiel 100 starts on 10 dates, 40,675 cells |
| Machines | tier M: one Colab session after the two above, on the step run's card (about 6 hours, 5.5 to 7, and 70 to 85 units, its 64 answers included) or an A100 (about 10 to 12 hours and 130 to 160 units at 13.1 an hour); the step run timed its s fits beside c47 fits, and four fits of 720 hours at once no run has timed; every kept adapter answered in the session; the reading on the Mac. Validation numbers |
| Tried first | each transfer's fit of seed 1 for 20 steps on the Mac, its record naming the farm answered, the turbines read and their series, its adapter answering every cell of the farm; the whole reading on stand-ins of four outcomes (both farms still falling, both levelling, and one of each either way), each returning its outcome; eighteen deliberate breakages, twenty in an A100's mode, each caught |

**The rule**, as the step run's of 2026-12-01. The arm's answer is the mean of two seeds'
answers, read from the start, its curve against the zero-shot model in three bands of three kept
adapters: around 64,000 (48,000 to 80,000), 128,000 (112,000 to 144,000) and 256,000 (224,000 to
256,000). On each farm the steps are the fewest of the three whose band reads within 3 % of the
best band; the row's steps are the larger over the two farms.

*Plausibility, or stop and find the cause.* As declared for the length run and its amendment
above: the card, the packages, the anchors on each farm and their tolerance on an A100. Every
fit reaches its steps with every adapter kept, finite losses and its last five logged losses
under its first five; its record names the farm answered, the turbines read, the cut, seed,
context, rate, batch, steps and series its label says. Every answer gives at least 0.99 of the
cells the zero-shot model gives, the same cells by their keys.

**Read beside** (descriptive): the curves; each farm against the best answer from the turbine's
own hours alone ("normal behaviour without the farm"; its ridges on the turbine's history answer
a third to two thirds of the cells and fall out) at each band's steps; the averaged answer against the last adapter's at the
row's steps, as the length run's rule reads it, on these two farms.

**Predictions.**

| | Prediction | From |
|---|---|---|
| Each farm, the band at 256,000 against 128,000 | 0.90 to 1.01: steps 64,000 to 256,000 | the plateaus of 2026-12-03 at the cut of 2020; at the cut of 2022 a farm's own s fits read 0.90 (2026-12-01) |
| Each farm against the best answer from its own hours, at the row's steps | Kelmarsh 0.33 to 0.52, Penmanshiel 0.38 to 0.56 | the zero-shot model against that bar on these cells, 0.841 [0.769; 0.928] and 0.942 [0.889; 1.002], read before this section, times o's level at its plateau of 2026-12-03, about 0.48 and 0.50 of the zero-shot model (judgement) |

**What it changes.** The held-out reading fits the row of a new farm of the same maker for the
steps read here; with a fit per farm, the adapter at those steps answers the other farm.

**Limitations.** The steps are chosen on the read turbines of the farm read as new, in 2022; the
held-out reading answers its held-out turbines in 2023 and 2024. Ten dates a farm. The bar
beside lacks the other farm's trees, so it reads weaker than the held-out reading's bar.

## 2026-12-14 — amended before the run: the transfers' fits go on from their last kept adapter

**Why.** On the step run's card the session takes about 7 hours, not 6 (below), and that card is
seldom offered. A session cut short, by the platform or by its paid hours running out, would refit
its fits from their start. A fit can now keep its whole state with each kept adapter and go on
from the last one when the run is started again, on the step run's card or on an A100, which both
compute in bf16 with TF32. On an A100, two uninterrupted fits of 3,000 steps and a third killed
after its first kept adapter and continued agreed to the bit (a test of 2026-12-13). The section
above holds except where the table below says otherwise.

| | Declared above | Amended |
|---|---|---|
| Instrument | the commit that adds the section above; the library's fit | the commit that adds this one. A driver repeats the library's fit, the trainer's settings the same as the library's on the card, and keeps the optimiser, schedule and random generators with each kept adapter. Each fit's start is drawn from its seed; before, each process drew it unrecorded. A loss is logged every 3,200 steps, not 12,800, so the check of the last five logged losses against the first five compares the first and last 16,000 steps, not 64,000 |
| Machines | about 6 hours (5.5 to 7) and 70 to 85 units, or on an A100 10 to 12 hours and 130 to 160 units; four fits of 720 hours at once untimed | four such fits at once ran at 10.2 to 10.6 steps a second each on that card in Hill of Towie's screen (2026-12-07 above, by its logs): about 7 hours and 84 to 88 units with the answers, the stage ending with its slowest fit. Each session cut short adds about half an hour, about 6 units: the set-up and compiling again, and up to 16,000 steps a fit. On an A100, at 0.52 to 0.56 of the pace, 12 to 13.5 hours and 160 to 180 units |
| Plausibility | the session on the step run's card or an A100, under the pinned packages | the cell fits nothing on another card. A session whose record names no package, or a torch other than 2.14.1, is one the cell stopped before it fitted: it is left out and counted. Every other session ran on the step run's card or an A100, under the pinned packages; every fit's start was drawn from its seed; the anchors are held to the A100's tolerance where any session ran on one |
| Tried first | each transfer's fit of seed 1 for 20 steps on the Mac; the reading on stand-ins of four outcomes; eighteen breakages, twenty in an A100's mode | also both transfers' fits of seed 1 on the Mac's processor, killed after a kept adapter and continued through the store, from an empty disk and from the work directory kept: each matched the fit run without a break to the bit, in its adapters, logged losses and record. The reading on a stand-in of three sessions: the step run's card, an L4 the cell stopped at, and an A100. Nineteen breakages, twenty-one in an A100's mode, twenty-three in that of several sessions, each caught |

The rule, the predictions and what the run changes stand.

**Limitations added.** A fit whose sessions ran on both cards runs its later steps in the other
card's order of sums; its curve is taken to lie within the seeds' spread, as the A100 amendment
above takes it. The store keeps a kept adapter for seven days: a run not ended by then starts its
fits again from their first step.

## 2026-12-16 — measured: on the Senvion farms the recipe gains to 512,000 steps, and twice the rate saves none

**Question.** As declared on 2026-12-12 and amended for an A100: on fold 2, how far past 256,000
steps does the recipe gain, and does twice the rate reach in half the steps what 10⁻⁴ reaches?

**Conditions.** Declared at `ef4a3a9e9`, amended and run at `53477f482`; tier M, validation
numbers.
- One Colab session on an A100 of 80 GB, 2026-12-12 to 13: 218 pieces in 79,589 s (22.1 hours,
  as amended), the card busy 87.6 % of the time, about 289 units at 13.1 an hour. As declared,
  Kelmarsh's c47 fits ran in the slots Penmanshiel's freed.
- The reading on the Mac, by the scripts kept with the run's files.

Every check of plausibility held. Each of the eight fits reached its steps with every adapter
kept, the mean of its last five logged losses under that of its first five (s 0.063 to 0.054;
c47 0.099 to 0.084 on Penmanshiel and 0.108 to 0.090 on Kelmarsh; the probe 0.110 to 0.095). The
anchors answered within 0.0001 of the step run's card, no window past 0.001, and every answer
gave the zero-shot model's cells.

**The steps.** Each arm's answer, the mean of two seeds', against the zero-shot model, by band:

| Arm, farm, rung | 64,000 | 128,000 | 256,000 | 384,000 | 512,000 | 512,000 / 256,000 | Steps |
|---|---|---|---|---|---|---|---|
| s, Penmanshiel, from the start | 0.364 | 0.319 | 0.296 | 0.296 | 0.286 | 0.968 | **512,000** |
| c47, Penmanshiel, from 47 hours | 0.408 | 0.358 | 0.323 | 0.312 | 0.299 | 0.925 | **512,000** |
| c47, Kelmarsh, from 47 hours | 0.353 | 0.319 | 0.296 | 0.283 | 0.274 | 0.925 | **512,000** |

On every arm the band at 384,000 reads 3.2 to 4.4 % above 512,000's, just past the rule's 3 %.

**Against the bars** (read beside; intervals over the ten dates):

| Arm | 64,000 | 128,000 | 256,000 | 384,000 | 512,000 |
|---|---|---|---|---|---|
| s against the bar with history, Penmanshiel | 0.866 | 0.784 | 0.719 | 0.743 | **0.711** [0.621; 0.796] |
| c47 against the tuned trees, Penmanshiel | 0.994 | 0.877 | 0.793 | 0.760 | **0.730** [0.680; 0.782] |
| c47 against the tuned trees, Kelmarsh | 0.586 | 0.536 | 0.479 | 0.471 | **0.451** [0.317; 0.581] |

**The probe** (2·10⁻⁴, Penmanshiel's c47; read beside) leads 10⁻⁴ only at 16,000 steps (0.500
against 0.513 of the zero-shot model) and trails from 32,000 (0.378 against 0.360 at 128,000).
Its band at 64,000 reads 1.195 of c47's at 128,000: no screen of the rate comes before the
held-out reading.

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| s, the band at 512,000 against 256,000 | 0.90 to 1.00 | 0.968 |
| c47, the same, each farm | 0.92 to 1.01 | 0.925 and 0.925 |
| s against the bar with history at its steps | 0.55 to 0.85 | 0.711 |
| c47 against the tuned trees at its steps | Penmanshiel 0.47 to 0.80, Kelmarsh 0.55 to 0.95 | 0.730; 0.451, below |
| The probe's band at 64,000 against c47's at 128,000 | 0.97 to 1.08 | 1.195, above |
| The averaged answer against the last, each pair | 0.96 to 1.01 | 0.948, 0.945 and 0.959, below (read with Hill of Towie's pairs, next section) |

**Conclusions.**

1. Every arm gains to 512,000 steps on fold 2; the held-out reading fits s and c47 for 512,000,
   twice the steps and the cost of 256,000.
2. s gains slowly: flat from 256,000 to 384,000, then 3.2 % lower at 512,000, just past the
   3 %. c47 still falls about 7.5 % a doubling at 512,000 on both farms; where it levels is
   unread.
3. At 512,000 on Penmanshiel the forecaster reads 0.711 of the bar with history from the start
   and 0.730 of the tuned trees from 47 hours, both upper edges under 0.80 over dates. Kelmarsh's
   0.451 rests on one turbine.
4. Twice the rate learns faster only in its first 16,000 steps; the rate waits for the product's
   fits.
5. The session cost about 289 units, above the amendment's 210 to 250, which priced an A100 at
   about 10 to 11 units an hour where this one cost 13.1.

**Limitations.** As declared: s on one farm, Kelmarsh's c47 on one turbine, the steps and the
rows from the same cells. The intervals count the dates, not the turbines. The fits summed in an
A100's order; their curves are taken to lie within the seeds' spread of the step run's card.

## 2026-12-16 — measured: Hill of Towie takes 384,000 steps, and the mean of six adapters' answers is taken

**Question.** As declared on 2026-12-12: how many steps does Hill of Towie take for its row of a
new turbine within the farm, from the start and from 47 hours? Is the averaged answer taken on
its five pairs?

**Conditions.** Declared and run at `c1b99cbc7`; tier M, validation numbers.
- One Colab session on the RTX PRO 6000, 2026-12-13: 133 pieces in 31,416 s (8.7 hours), the
  card busy 97.8 %, about 105 units. The c47 fits ran 6.9 hours at 20.6 steps a second each.
  The s fits ran 16.3 beside them and 19.2 once they ended, 8.5 hours in all, which times what
  the declaration left untimed.
- The reading on the Mac, with the run of the section above for the averaged answer's five
  pairs.

Every check of plausibility held. The four fits reached 512,000 steps with every adapter kept,
their losses falling (s 0.083 to 0.073, c47 0.133 to 0.119). The anchor answered its 64,140
cells as the screen did, 0.0 apart. No window of the cells fell in hours a record stood still,
and every answer gave the zero-shot model's cells.

**The steps**, on this farm alone, each arm against the zero-shot model:

| Arm, rung | 64,000 | 128,000 | 256,000 | 384,000 | 512,000 | 512,000 / 256,000 | Steps |
|---|---|---|---|---|---|---|---|
| s, from the start | 0.437 | 0.408 | 0.379 | 0.363 | 0.353 | 0.933 | **384,000** |
| c47, from 47 hours | 0.498 | 0.460 | 0.429 | 0.417 | 0.408 | 0.951 | **384,000** |

The band at 384,000 reads 2.6 and 2.1 % above 512,000's, inside the rule's 3 %.

**Against the bars** (read beside; intervals over the ten dates):

| Arm | 64,000 | 128,000 | 256,000 | 384,000 | 512,000 |
|---|---|---|---|---|---|
| s against the bar with history | 0.691 | 0.658 | 0.605 | **0.580** [0.522; 0.641] | 0.567 |
| c47 against the tuned trees | 0.797 | 0.743 | 0.689 | **0.671** [0.545; 0.801] | 0.657 |

At 384,000 the starts from July 2022 read 1.018 (s) and 1.045 (c47) of those before it.

**The averaged answer**: the mean of six answers against the two seeds' at each arm's steps.

| Pair | Steps | Ratio |
|---|---|---|
| Penmanshiel, s | 512,000 | 0.948 |
| Penmanshiel, c47 | 512,000 | 0.945 |
| Kelmarsh, c47 | 512,000 | 0.959 |
| Hill of Towie, s | 384,000 | 0.965 |
| Hill of Towie, c47 | 384,000 | 0.955 |
| Jointly | | **0.954** [0.945; 0.963] |

Every pair reads under 1 and the joint upper edge under 1: the averaged answer is **taken**.

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| Each arm, the band at 512,000 against 256,000 | 0.92 to 1.01 | 0.933 and 0.951 |
| s against the bar with history at its steps | 0.45 to 0.75 | 0.580 |
| c47 against the tuned trees at its steps | 0.45 to 0.80 | 0.671 |
| The second half against the first | s 0.95 to 1.03, c47 1.00 to 1.10 | 1.018 and 1.045 |
| The averaged answer against the last, each pair | 0.96 to 1.01 | 0.945 to 0.965, four of five below |

**Conclusions.**

1. Hill of Towie gains to 384,000 steps on both arms; the held-out reading fits its row of a new
   turbine for 384,000.
2. At 384,000 the forecaster reads 0.580 of the bar with history from the start and 0.671 of the
   tuned trees from 47 hours, the latter's upper edge at 0.80 over dates.
3. The starts from July 2022, when the blades began to be replaced, read like those before
   from the start, and 4.5 % higher from 47 hours, as predicted.
4. The mean of six adapters' answers reads 4.6 % below the last two over five pairs of three
   farms, every pair below 1, more than predicted; the held-out reading's answers are that
   mean, in a form its declaration states for a row fitted far shorter. Likely a kept adapter
   at a constant rate moves about the curve more at these lengths than at 64,000, and its
   neighbours average part of that out; the mechanism is not measured.
5. An s fit runs 18 % faster once the c47 fits beside it end.

**Limitations.** One fold of three turbines, ten dates; the steps and the rows from the same
cells. The averaged answer was read on fits of 384,000 and 512,000 steps with adapters 16,000
apart; for a row fitted far shorter, Hill of Towie read as a new farm at 16,000 steps, the
held-out declaration states its form. The halves split the dates as well as the blades.

## 2026-12-16 — measured: a new farm of the same maker takes 128,000 steps by the rule, and the held-out reading reads 256,000

**Question.** As declared on 2026-12-12 and amended on 2026-12-14: at the cut of 2022, how many
steps does a fit on one Senvion farm take to answer the other?

**Conditions.** Declared at `5423f1bb4`, amended at `20fee59ed` and run at `7c324f498`, the
next commit, which changed only how the cell lays out its check of the card (one card a line);
tier M, validation numbers.
- One Colab session on an A100 of 40 GB, 2026-12-15 to 16, not cut short: 70 pieces in
  48,467 s (13.5 hours, as amended), the card busy 99.0 %, about 145 units by the balance
  (10.8 an hour). The four fits ran
  12.9 hours at 5.5 steps a second each, 0.53 of the 10.2 to 10.6 steps a second four such
  fits ran at on the RTX PRO 6000. Each kept its
  whole state at its sixteen kept adapters; none was needed.
- The reading on the Mac, by the scripts kept with the run's files.

Every check of plausibility held: one session, on an A100 under the pinned packages. Each fit
reached 256,000 steps from a start drawn from its seed, its losses falling (the fits answering
Kelmarsh 0.074 to 0.056, Penmanshiel 0.081 to 0.060). The anchors answered within 0.0001, no
window past 0.001, and every answer gave the zero-shot model's cells (16,218 on Kelmarsh, 40,358
on Penmanshiel).

**The steps**, each farm's answer, the mean of two seeds', against the zero-shot model:

| Farm read as new (fitted on) | 64,000 | 128,000 | 256,000 | 256,000 / 128,000 | Steps |
|---|---|---|---|---|---|
| Kelmarsh (Penmanshiel's ten turbines) | 0.465 | 0.442 | 0.436 | 0.986 | 128,000 |
| Penmanshiel (Kelmarsh's four) | 0.418 | 0.412 | 0.401 | 0.974 | 128,000 |

The rule gives the row **128,000** steps. On Penmanshiel the band at 128,000 lies 0.3 % inside
the 3 %; seed by seed the rule picks 128,000 on Kelmarsh and 64,000 or 128,000 on Penmanshiel,
never 256,000.

**Against the best answer from the turbine's own hours** (read beside; intervals over the ten
dates):

| Farm | 64,000 | 128,000 | 256,000 |
|---|---|---|---|
| Kelmarsh | 0.393 [0.349; 0.450] | **0.380** [0.338; 0.431] | 0.370 [0.326; 0.428] |
| Penmanshiel | 0.397 [0.367; 0.428] | **0.403** [0.371; 0.435] | 0.368 [0.340; 0.398] |

At 128,000 the mean of six answers reads 0.953 and 0.937 of the last two, jointly 0.945
[0.934; 0.956].

**Prediction against outcome.**

| | Prediction | Outcome |
|---|---|---|
| Each farm, the band at 256,000 against 128,000 | 0.90 to 1.01: steps 64,000 to 256,000 | 0.986 and 0.974: 128,000 |
| Each farm against the best answer from its own hours, at the row's steps | Kelmarsh 0.33 to 0.52, Penmanshiel 0.38 to 0.56 | 0.380 and 0.403 |

**Read after the run** (post hoc, on the cells that chose the steps; intervals from the dates
drawn again within each farm):

| | Ratio |
|---|---|
| The band at 256,000 against 128,000, both farms | 0.980 [0.965; 0.993] |
| The averaged answer ending at 256,000 against that ending at 128,000, both farms | 0.967 [0.951; 0.982] |
| The fit on the other farm against the fit on the farm's own other turbines (s, two sections above), Penmanshiel's 04 and 13, 471 windows, both at 128,000 | 1.31 [1.24; 1.37] |
| The same, both at 256,000 | 1.30 [1.21; 1.41] |

Farm by farm the bands read 0.986 [0.968; 1.001] on Kelmarsh and 0.974 [0.952; 0.993] on
Penmanshiel; each seed on each farm reads the band at 256,000 below that at 128,000.

**The held-out reading reads this row at 256,000.** The rule weighs steps against their cost.
There, this row's adapter comes from the fit of a whole farm that runs to 512,000 steps for the
row of a new turbine, so a later adapter costs nothing; 256,000's gain lies beyond the noise
of the dates over both farms, and every seed shows it. The row's answer is the mean of six of
224,000 to 256,000, with 128,000's beside: a departure from "What it changes" above, decided
after the run. 512,000 is unread for a fit on the other farm.

**Conclusions.**

1. Fitted on the other Senvion farm, the forecaster answers a farm best by 128,000 steps under
   the rule, where at the cut of 2020 it levelled by 40,000 to 56,000: it levels later at the
   later cut, which reads more series, as a farm's own fits do.
2. It reads 0.38 and 0.40 of the best answer from the turbine's own hours, a bar without the
   other farm's trees. Against a bar with them it read 0.53 and 0.57 at the cut of 2020.
3. From 128,000 to 256,000 its bands gain 1.4 and 2.6 % (2.0 % jointly, beyond the noise of
   the dates; Kelmarsh's alone not), its averaged answer 3.3 %. The held-out reading takes it,
   since it costs nothing there.
4. The mean of six answers reads 5.5 % below the last two, as on the five pairs above.
5. On two of Penmanshiel's turbines the fit on the other farm trails the fit on the farm's own
   other turbines by 31 % at equal steps. That fit read twice the series (536 against 276), so
   what the farm gives and what the amount gives are not separated.

**Limitations.** As declared: ten dates a farm, the steps chosen on the read turbines of the
farm read as new. The readings after the run are post hoc, on the cells that chose the steps;
the comparison with the farm's own fit rests on two turbines.
