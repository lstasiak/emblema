# The one reading of the turbines and years held unread

The fleet's forecaster is read once on turbines and years nothing read. Every number before
this note is a validation number ([forecaster-adaptation.md](forecaster-adaptation.md)).

## 2026-12-17 — declared before the run: one reading of the fine-tuned forecaster on the turbines and years held unread

**Question.** On turbines nothing read, in 2023 and 2024, does the published forecaster
fine-tuned on a farm lead the farm's trees on a turbine new to it, and lead the best answer
without the farm, and the zero-shot model, on a farm new to it? The data can be read once.

**Conditions.**

| | |
|---|---|
| Read | Kelmarsh 2 and 6; Penmanshiel 05, 09, 11 and 12; Hill of Towie T02, T03, T08, T09, T11, T12, T14, T15, T16 and T21 ([preregistration](../preregistration.md)). Penmanshiel 05 and 09 hold February to December 2023 alone |
| Instrument | the commit that merges this section: the door `scripts/fleet_held_out.py`, `scripts/fleet_held_out_reading.py` over the rows of `scripts/fleet_held_out_rows.toml`, and the commands of `scripts/fleet_held_out.sh` |
| Rule and configuration | the [register](../preregistration.md)'s rows on this reading, as the commit that merges this section holds them: the rule, one cut at 2023-01-01, the adopted scores, the fits' recipe, and the checks by counts |
| Fits | fourteen (`scripts/fleet_held_out_fits.json`), none reading a turbine held unread or an hour from 2023: on each farm's read turbines, draws of 47 to 720 hours (s) and of exactly 47 (c47), to 512,000 steps on Kelmarsh and Penmanshiel and 384,000 on Hill of Towie; and Hill of Towie from the other two, to 64,000 |
| Answers | as the register's; row 3 from the adapters at 224,000 to 256,000 of a fit that runs on, row 4 the two seeds at 16,000, as validation read it |
| Machines | the fits on a Colab card (RTX PRO 6000 or A100) before anything is opened, and each kept adapter's answers there after; cells, the zero-shot model, bars and the reading on an M1 Pro (MPS, fp32). Tier M |
| Tried first | every step rehearsed in a clone, read turbines standing in for those held unread; adopted scores equal to the bit on read months; 158 deliberate breakages, each caught |

**The bars**, tuned as on validation and fitted on read turbines before 2023. *Tuned*: the
farm's trees of normal behaviour as they are, slower, with gaps, with another farm beside.
*With the turbine's history*: those, and the corrections by the turbine's own hours of the
plain trees and of one variant (with the other farm on Kelmarsh, with gaps elsewhere).
*Without the farm*: the answers from the turbine's own hours and the other farms' trees with
their corrections. The rows' file names each member.

**The declared rows**, in the order of the rows' file.

| Row | Answer | Against | Family |
|---|---|---|---|
| 1. A new turbine from the start, Kelmarsh and Penmanshiel | s at 512,000 | the bar with the turbine's history | yes |
| 2. The same from 47 hours | c47 at 512,000 | the tuned trees | beside |
| 3. A new farm of the same maker | the other farm's s fit at 256,000 | the bar without the farm, and the zero-shot model | yes |
| 4. A farm of another maker read as new, Hill of Towie | the fit on two farms at 16,000 | the zero-shot model, and the bar without the farm | yes |
| 5. A new turbine of Hill of Towie from the start | s at 384,000 | the bar with the turbine's history | yes |
| 6. The same from 47 hours | c47 at 384,000 | the tuned trees | yes |

**How a row reads**, by the register's rule
([ADR-0087](../adr/0087-a-lead-on-a-few-units-is-held-to-their-spread-as-well-as-the-occasions.md)).
Row 2 is read beside: on six turbines of two kinds it cannot be decided.

| A row | Reads as |
|---|---|
| its lead stands in the family | the forecaster leads there |
| its lead stands, and a comparison's gain | it leads that comparator by a fifth |
| its larger ratio under 1.0, no lead | open: a lead neither shown nor ruled out |
| its larger ratio at 1.0 or above | no lead on these turbines; nothing is closed |

*Plausibility, or stop before any loss.* The register's checks come first, by counts
alone. A bar's member under 0.95 of the cells stops the check, but one fitted on the turbine's own
hours, a member only where it answers every cell: a fault of ours is fixed and logged; where the
data cannot answer, the member leaves the bar by this rule and is named. Within a part of
the cells read beside it is left unasked, and named; a row read beside on a part that fails a
check is left unread, named, and stops nothing.

**Read beside.** Each row within 2023 and within 2024. Hill of Towie's rows on the starts whose
first month lies wholly within the works on a turbine's blades (to the publisher's last date
of works on it: T11, T12, T15 and T16; 11 starts) against the same starts on the turbines
whose works had ended (18); and wholly within the publisher's tuning campaign (T02, T03, T08,
T09 and T16 from 14 March 2024, T21 from 2 May, to 31 August; 23) against the same starts on
the turbines out of it (16). Rows 3 and 4 on the turbines read before, as a new
farm's. Row 3 at 128,000 steps; row 4 as the mean of the adapters at 8,000, 16,000 and 24,000
of both seeds. Each row by turbine, and a farm at a time by the interval over starts, as
validation read a farm, with each seed alone and within each group of temperatures.

**Predictions**, each from what was read before: an interval's lower edge less the averaged
answer's 5 %, its upper edge 2 to 5 % up for the later cut.

| Row | Prediction | From |
|---|---|---|
| 1 | 0.59 to 0.84 | Penmanshiel at 512,000, 0.711 [0.621; 0.796] over dates at the cut of 2022; Kelmarsh unread past 64,000 (0.721). A lead likely, no gain |
| 2 | 0.30 to 0.82 | Penmanshiel 0.730 [0.680; 0.782], Kelmarsh 0.451 [0.317; 0.581], over dates |
| 3 | 0.46 to 0.63 of the bar; 0.39 to 0.51 of the zero-shot model | 0.554 [0.514; 0.598] and 0.464 [0.440; 0.490] over 14 read turbines and months at the cut of 2020, the fit at 56,000; from 64,000 to 256,000 the mean of three kept adapters fell 4 to 6 % (to 0.436 and 0.401, at the cut of 2022) |
| 4 | 0.76 to 0.88 of the zero-shot model, 0.52 to 0.63 of the bar | 0.816 [0.778; 0.857] and 0.569 [0.534; 0.605], over turbines and months, on these adapters: each edge 2 to 4 % out. A lead; no gain over the zero-shot model |
| 5 | 0.50 to 0.66 | 0.580 [0.522; 0.641] over dates at 384,000; the screen's 0.689 [0.633; 0.751] at 64,000 |
| 6 | 0.52 to 0.82 | 0.671 [0.545; 0.801] over dates at 384,000; the screen's 0.688 [0.597; 0.793] |
| An upper edge over its point | 1.18 on six turbines, 1.12 to 1.15 on ten; 1.09 on row 4's comparison with the zero-shot model | the simulation below |

**Power**, by the rule's simulation on these layouts (a family of five, 4,000 readings of 500
draws, turbines 0.105 apart and 0.16 on Hill of Towie's second figure, the fits 0.023): a true
0.72 is confirmed as a lead in 79 % of readings on six turbines and in 96 % or more on Hill of
Towie's ten; a gain at a true 0.65 in 26 % and in 54 to 81 %. Row 4 stands by its
comparison with the zero-shot model, whose turbines lay 0.022 apart on validation: there, the
fits at 0.026, a true 0.82 is confirmed in 98 %, 0.86 in 75 % and 0.90 in 31 %. No row can close its question.

**What it changes.** The project's claim of its forecaster: a lead is stated with the row's
ratio; without one the validation numbers stay validation numbers and the mechanism is sought
first. The detector of faults from the forecaster's residuals follows where it leads.

**After the reading.** The first reading stands; a fault found after it is corrected in a
section of its own, marked as made after the fact. A change under `scripts/`, the package or
the locked packages after this section, the rows' file included, and a reading cut short
before its result, read on only with the reason in the log, and the result names it. A refusal
fixed before the log holds a reading is no second reading.

**Limitations.** Sixteen turbines of three farms and two makers, two years of starts: a lead
is one on turbines like those read, and rows 3 and 4 rest on two farms and on one. The steps,
the bars' tuning and the averaged answer were chosen on validation years of the same farms;
row 3's steps on the read turbines of the farm answered; row 4's 16,000 at the cut of 2020.
Validation fitted in folds and made cells beside the farm's ridges; here a farm has one fit,
and the cells none. An answer is the mean of two seeds, a bar one fit, read at its best
member. Row 6's bar carries no correction by a turbine's own hours. Beside an intervention
stand other turbines, and the record does not say whether the tuning ran throughout. The month of a start joins
the farms only where their starts share it. Which hours of a turbine are read follows from
which hours any turbine of its farm reads. The years read are public, and may have entered the
published forecaster's pretraining. The door is a record and no lock: a file can be read past
it, the opened hours go to the card for the adapters' answers, the reader parses a turbine's
every year before its months are cut, and the order is witnessed by the remote's merge and,
for Kelmarsh and Penmanshiel, the store's stamps on the publications. The fits' spread is that
of two seeds' averaged answers on five validation pairs (0.005 to 0.046, root mean square 0.0253, stated as 0.026). Row 4 reads one adapter a seed:
the seeds of such a fit lay 0.021 apart at 16,000 on validation (0.004 to 0.021 at five kept
points); the last adapters of the long fits, 0.033.
