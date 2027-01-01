# Findings

What the project has measured, on one page. Every number but one reading is on the
**validation side** and preliminary: each task's frozen test side is opened once, at the end.
The one is the fleet forecaster's reading on turbines and years held unread, named where it
stands. Each comparison was judged by a rule registered before its run
([preregistration](preregistration.md)); each row links the note that holds its evidence
([`verification/`](verification/README.md)). A row states direction and size; conditions and
caveats are in its note.

Last updated 2027-01-01.

## Status

- **Pretraining gives a small confirmed gain at 20 and 50 stays on one task, short of the
  registered least gain.** On set B, under eight fresh
  pretrainings and 30 draws of labels, full fine-tuning of a small encoder over cells gains
  +0.016 [+0.010; +0.022] at 20 stays and +0.016 [+0.008; +0.024] at 50 over the network from
  scratch: real and small by the registered rule, below the least gain of 0.02, so the claim at
  that gain is not met. It gains +0.024 at 100 stays, read beside, and nothing at 200 (+0.003).
  At 50 stays the size turns on the control's rate: +0.010 with both arms at the rate in force.
  Against gradient-boosted trees per channel on the same draws, read beside and declared after
  the confirmation, fine-tuning reads +0.026, +0.038 and +0.017 at 20, 50 and 100 stays and
  level at 200 ([note](verification/composition-screen.md)). Two screens on the half had read the recipe
  inside their noise under two pretrainings each; of the variants screened beside it, one
  interval hidden in every channel adds nothing and cells of 24 bins read level with it at
  eight times the card time.
- **Pretraining over cells leaves a representation above its initialisation.** A frozen probe
  gains 0.060 to 0.091 over the same encoder untrained at 500 stays (+0.061 on the settled
  input), and still reads about 0.03 below the trees ([note](verification/cell-pretraining.md)).
- **Classical models lead from 200 labels up.** Below that the fine-tuned small encoder is ahead
  of the trees on set B. Trees over per-channel summaries match or beat every network from 200
  labels up on both tasks, except that a small encoder from scratch over cells
  meets them at 200 stays (+0.003 [−0.011; +0.017]), leads by 0.028 at 50, and reads 0.008 below
  the tuned trees on set B, not shown no worse by 0.015
  ([note](verification/encoder-candidates.md)).
- **On satellite telemetry pretraining adds nothing without labels.** No distance over the states
  shows an advantage of pretraining on either mission, and the pretext's error trails a ridge. A few
  taught events lift either encoder alike and beat trees taught the same events by 0.10. Without a
  label the best detectors are classical ([note](verification/telemetry-readout.md)). Fine-tuning on
  a few events shows no large gain over its initialisation. With all 99 events the frozen direction
  reaches about 0.26, with or without pretraining ([note](verification/taught-fine-tuning.md)), and
  the same network trained on all 99 events, at the length chosen on later fitting months (500
  steps, the shortest), reaches the same 0.26 (−0.001 [−0.044; +0.040] against the direction at
  its initialisation) and misses the same events: no room above 0.26 shows for either readout ([note](verification/telemetry-supervised-reference.md)).
  A longer input does not lift it either: over windows of 6 to 72 hours ending at the scored
  hour no layout is chosen, and read beside every context arm over the untrained states falls
  below the hour (−0.130 [−0.195; −0.066] under the direction), since the hours after an event
  inherit its trail and the mean over cells dilutes the hour ([note](verification/telemetry-context.md)).
  Each channel against its own recent hours does carry the missed events: with no label the
  largest departure over the channels reads 0.18, level with the best bar and twice the
  backbone's zero-label reading, and finds as many events at 1 % false alarms as the taught
  direction; taught linearly the departures add nothing to the state, taught by trees they find
  50 to 54 of 61 events at 1 % against 30 to 40, at a lower area. On the second mission the
  same zero-label detector reads 0.885 against the best bar's 0.627 and the taught direction's
  0.900 ([note](verification/telemetry-channel-local.md)). The detector is now part of the
  package, a bar the backbone is held to, read by area and by the events found at 1 % false
  alarms, the product's measure. A pretext that forecasts each channel's hour from the two days before it, pretrained twice
  on the satellites' first halves, forecasts 17 times better than the history's median on the first mission, yet its
  error reads the events no better than the departures with no model (−0.018 [−0.074; +0.039])
  and not demonstrably better than the last hour carried forward (+0.036 [−0.033; +0.112]);
  every detector referenced to its own history ranks an event's first hour high and its later
  hours at chance, so the event-weighted area reads the tail: an onset-only oracle would read
  0.30 here, these read 0.12 to 0.21
  ([note](verification/telemetry-history-pretext.md)). Read as a forecaster against a ridge per
  channel over the same 47 hours, that pretext beats the ridge by 13 to 16 % on the months it
  read or held out, but on the first mission's later years (2007 to 2013) the declared rule reads
  **noise** (1.00 [0.94; 1.06]): 1 % of cells at values the publication now bounds carry 99 %
  of the decoder's loss and 98.5 % of the ridge's, and on the ordinary window the decoder reads two to three times the ridge
  and grows worse with the years, while the ridge, the answers with no model and Chronos-2
  zero-shot hold their loss there. The pretrained forecaster does not transfer across the years
  of its own mission; on that mission a published forecaster that normalises each series does.
  Against the best of nine classical answers, four of them fitted on each window's own hours,
  that forecaster's squared error is about half theirs on the first mission's later years
  (0.475 [0.454; 0.499] by the geometric mean over windows), and level with the best local
  forecaster, AutoARIMA, on the second mission (1.02 [0.93; 1.15]); those months were read before, so this
  is a gate, not a confirmation ([note](verification/telemetry-history-pretext.md)). Read as an
  event detector, its envelope finds no more events beyond chance than the departures, alone
  (−2.9 [−11.9; +6.2]) or fused with them (+0.9 [−2.9; +3.8]): the detector stays the
  departures, and the forecaster's role is the forecast
  ([note](verification/telemetry-channel-local.md)). In a satellite's first 30 days it does not
  lead the classical answers on both missions (1.29, harm; 0.75, real and small), and another
  satellite's nearest series makes it worse (1.15, harm); the departures' alarm holds its level
  from the third month, not after a year ([note](verification/telemetry-cold-start.md)). On each
  turbine of two wind farms read as new it reaches the least gain in no verdict in the first month:
  from the past it trails the farm's boosted trees (1.27 and 1.26, harm), and handed the hour's
  operating conditions it matches or trails a regression of the turbine's own 47 hours on them
  (0.99, noise; 1.06, harm) ([note](verification/wind-fleet-cold-start.md)). With those
  conditions it misses 1.75 and 1.97 times what the farm's trees miss. Fine-tuned briefly on the
  farm's other turbines, it lost its lead once the trees read the turbine's own hours: 0.93 on
  Kelmarsh, trailing in the mean squared error, and 1.15 on Penmanshiel. Fitted eight times
  longer, for 64,000 steps, it leads them on the turbines that did not choose its recipe: from the
  start the trees corrected by the turbine's own hours by 28 and 16 %, from 47 hours the tuned
  trees by 27 and 13 % (on Penmanshiel carried by two turbines of eight). On a farm it never read,
  whose recipe was chosen on the cells it is read on, it leads the best classical answer without
  that farm by 44–46 %. On six temperatures that follow load and pitch it still trails the trees:
  on Kelmarsh in what it makes of the forecast hour's conditions, on Penmanshiel for a reason not
  found. On a corpus near the held-out one it gains to 512,000 steps on these two farms.
  A third farm, of another maker, does not improve the fine-tuning corpus at equal steps. On
  that farm read as new, the forecaster fitted on the other maker's two farms leads its
  zero-shot form by 18 %, so the lead on a new farm carries to the one other maker read. These
  intervals are over the starts and answer for the turbines read; held also to the spread
  between turbines, the leads on a farm read as new stand (0.55 [0.51; 0.60] of the bar, 0.82
  [0.78; 0.86] of the zero-shot form). Fitted on the third farm's own other turbines, it
  leads that farm's trees on a new turbine under that interval, by 31 % from the start and
  from 47 hours, and gains to 384,000 steps
  ([note](verification/forecaster-adaptation.md)). Synthetic thermal systems on the farm's own
  conditions do not improve its fine-tuning: they carry real skill (fitted on them alone the
  forecaster gains 18 % over zero-shot), but mixed in or read first they add nothing beyond
  equal steps on the real series, which already teach what they teach
  ([note](verification/synthetic-systems.md)).
  **Read once on sixteen turbines and two years held unread**, it leads in every row of its
  declared family: the farm's trees on a new turbine, and the best answer without the farm and
  its own zero-shot form on a farm it never read, of the same maker or of another. These are
  ratios of squared errors at the typical hour; in degrees its mean error on a new turbine is
  12 % to 17 % under the trees', and its root mean square is level with theirs on one farm
  ([note](verification/fleet-held-out-reading.md)).
  On labelled faults of wind turbines the departures, unchanged, do not rank the excerpts with a
  fault above those without (0.68 for the best of twelve; 0.73 with every value floored in its
  own channel's unit, no difference seen), and a model of normal behaviour ranked
  them at 0.73 whether fitted on the turbine's own year or on the farm's other turbines alone,
  short of its registered level. Three of those faults the models read by a failed sensor's
  codes: with such readings removed they rank the faults at 0.66 and 0.69 and the departures
  still at 0.73, none confirmed, and the same with no reading kept of a sensor that failed
  through most of a year; the share of an event spent out of normal operation ranks
  them higher with no model, 0.80 ([note](verification/wind-fleet-detection.md)).
  Chronos-2 zero-shot, given a temperature's recent hours, follows an added slow rise and
  detects none; without them it detects less than the farm's trees, and the test does not
  resolve it against a ridge on the same hours. On the test repaired, a tabular foundation
  model given the farm's other turbines leads a ridge on the same rows and is level with the
  trees. Given three days of a turbine's own hours alone it leads a ridge and small trees on
  those hours by 0.02 to 0.03, one of four declared edges short of confirmed; with a month of
  its own hours a turbine's small trees are not resolved from the farm's trees
  ([note](verification/wind-fleet-detection.md)).
  At 1 % false alarms the departures leave little room: they miss 13 of 61, too
  few for the rule to reopen the perturbation term (at most 10.67 beyond chance, 11 required), and
  other detectors with no label find 3.7 of them beyond chance. Ten-minute cells gain one of the 11
  events nothing found and lose two. A fusion of five detectors reads 0.738 against
  `channel_local`'s 0.607, unresolved against the mean of the departures (0.672: +0.066
  [−0.052; +0.176]), and its share from the states is the same within one event at their
  initialisation
  ([note](verification/telemetry-ceiling.md)).
  The first mission's verdict is the events found at 1 % false alarms beyond chance, against the
  best of twelve departure detectors (32.4 of 61), least gain 10.6 events; trees taught the events
  pass it (+10.0 [+3.1; +17.0]), and the benchmark's F-score, which they cannot pass, is reported
  beside ([note](verification/telemetry-channel-local.md)). Under the robust publication the
  pretrained states on the second mission read 0.05 against 0.45 for the untrained encoder and
  0.79 for the summaries: the mission's fitting months, which the pretraining read, hold the same
  rare events, and a reference contaminated with them is no reference for a distance over states
  ([note](verification/composition-screen.md)).
- **Ruled out as levers:** more pretraining data, a five times larger model, continuing on the
  task's own domain, the adaptation recipe, six variants of the pretext, and one interval hidden in every
  channel.
- **What transfers is the encoder's machinery.** Fitting only the channel rows of an unread corpus
  brings the pretext to within 0.006 of a backbone that read it, and carries part of a task
  (+0.031 on sepsis at 4,000 patients) ([note](verification/task-transfer.md)).

## Setup

| | |
| --- | --- |
| Tasks | Remaining life on C-MAPSS FD001 (RMSE; 79 tuning, 21 validation engines); death in hospital on PhysioNet 2012 (AUROC, first 48 h); sepsis on PhysioNet 2019; events in telemetry (event-weighted PR-AUC) |
| Backbone | Set encoder over (channel, time, value) tokens or cells, 4.8M parameters (25.3M for scale; small shape: 2 blocks, 64 wide), pretrained by masked reconstruction ([ADR-0017](adr/0017-encoder-architecture.md)) |
| Pretraining corpora | Mixture of four ([ADR-0029](adr/0029-pretraining-over-a-mixture-of-corpora.md)); up to about 10⁹ values for scale; the stays are 4.5 % of the mixture's windows ([note](verification/pretraining-corpus-sampling.md)) |
| Arms | From scratch (control), frozen probe, closed-form probe, LoRA, full fine-tuning; trees, MiniRocket and a patch model as classical baselines |
| Statistics | Paired bootstrap over engines or stays, seeds paired; a backbone comparison counts past 2·√(SE² + (s²/2)(1/n₁ + 1/n₂)), s the spread between pretrainings ([ADR-0032](adr/0032-statistics-of-a-paired-comparison.md)) |
| Instrument | Closed-form probe over all blocks at 500 stays, half the tuning side, ten seeds; resolves 0.02 to 0.03 in area, not 0.01 ([note](verification/verdict-statistics.md)) |

## Results

### Pretraining against training from scratch

FD001, RMSE, lower is better; one paired campaign, five seeds, every arm tuned per budget
([note](verification/label-efficiency-curve.md), [classical](verification/classical-baselines.md)).
The registered endpoint, full fine-tuning at 200 windows, is 10.5 % worse than from scratch
([−2.56, −0.54] RMSE).

| Labelled windows | From scratch | Frozen probe | Full fine-tuning | Trees | MiniRocket |
| --- | --- | --- | --- | --- | --- |
| 50 | **16.34** | 16.93 | 17.61 | 19.35 | 17.17 |
| 200 | 14.29 | 14.66 | 15.77 | **14.08** | 15.30 |
| 1,000 | 12.77 | 14.53 | 13.40 | **12.04** | 15.40 |
| all (2,568) | **11.47** | 14.18 | 12.71 | 11.76 | 15.42 |

PhysioNet 2012, AUROC, higher is better; half the tuning side, ten seeds. The 4.8M encoder over
raw tokens ([note](verification/verdict-statistics.md),
[classical](verification/gap-to-the-trees.md)):

| Labelled stays | 200 | 500 | 1,000 | all (2,000) |
| --- | --- | --- | --- | --- |
| Network from scratch | 0.65 | 0.75 | 0.79 | 0.79 |
| Small network from scratch, 6-bin cells ([note](verification/encoder-candidates.md)) | 0.73 | 0.78 | | 0.83 |
| Full fine-tuning, mixture of four | 0.69 | 0.74 | 0.76 | 0.79 |
| Probe, mixture of four | 0.65–0.67 | 0.69–0.71 | 0.72–0.74 | 0.74–0.76 |
| Probe, untrained encoder | 0.64 | 0.69 | 0.75 | 0.78 |
| Trees per channel | **0.74** | **0.79** | **0.82** | **0.84** |
| MiniRocket | 0.71 | 0.76 | 0.78 | 0.81 |
| Logistic head over the summaries | 0.73 | 0.77 | | 0.81 |
| Network over the summaries (diagnostic) | 0.71 | 0.75 | 0.79 | 0.81 |

Under the mixture, fine-tuning's gain at 200 stays, +0.024 [+0.014; +0.033], does not replicate on
two unread pretrainings (+0.014 against 0.021) ([note](verification/few-label-fine-tuning.md)). On
set B the small encoder reads 0.850 against the tuned trees' 0.858 (−0.008 [−0.017; +0.001]); the
network 0.81 ([note](verification/encoder-candidates.md),
[full grid](verification/intensive-care-curve.md)).

The small encoder over cells, pretrained without labels, each arm at its chosen setting:

| Labelled stays | 20 | 50 | 200 | 500 |
| --- | --- | --- | --- | --- |
| Fine-tuning, stays only ([note](verification/cell-pretraining.md)) | 0.62 | 0.66 | 0.74 | |
| Fine-tuning, stays + eICU demo + satellites ([note](verification/composition-screen.md)) | 0.63 | 0.67 | 0.74 | |
| Network from scratch, its chosen rate | 0.62 | 0.65 | 0.74 | |
| Network from scratch, robust input, seeds 2–31 ([note](verification/clinical-input.md)) | 0.63 | 0.67 | 0.75 | |
| Fine-tuning, robust input, two pretrainings ([note](verification/composition-screen.md)) | 0.63 | 0.68 | 0.75 | |
| Network from scratch, robust input, the same campaigns and seeds | 0.64 | 0.67 | 0.74 | |
| Fine-tuning, the same recipe under the rule for a bin's edges, two pretrainings ([note](verification/composition-screen.md)) | 0.64 | 0.70 | 0.76 | |
| Fine-tuning, cells of 24 bins, two pretrainings | 0.65 | 0.70 | 0.75 | |
| Set B, 30 draws: fine-tuning, eight pretrainings ([note](verification/composition-screen.md)) | 0.64 | 0.69 | 0.75 | |
| Set B, 30 draws: network from scratch / trees per channel at their tuned setting | 0.62 / 0.61 | 0.67 / 0.65 | 0.75 / 0.75 | |
| Probe, pretrained / untrained (composition) | | | | 0.76 / 0.67 |
| Trees per channel | 0.62 | 0.63 | 0.74 | **0.79** |

### Is the pipeline sound?

| Check | Result | Source |
| --- | --- | --- |
| Generated data with known shared structure | pretrained error 0.094 [0.089; 0.099] below a fresh encoder | [synthetic-transfer](verification/synthetic-transfer.md) |
| Published network (STraTS) on the same stays | 0.827; ours from scratch 0.818 with its best epoch and two blocks | [intensive-care-curve](verification/intensive-care-curve.md) |
| The network from scratch in two campaigns | differs by at most 0.005 | [verdict-statistics](verification/verdict-statistics.md) |
| Gain on stays the backbone read, less on those it did not | −0.007 / −0.003 / −0.010 at 20 / 50 / 200: no gain from having read them | [cell-pretraining](verification/cell-pretraining.md) |
| Pretext over cells answered without a model | stays: mean 0.12, presence 0.59, under a tail 0.22; on grids interpolated at 0.53 to 0.80 | [cell-pretext](verification/cell-pretext.md) |
| The same at 6 to 48 bins, under the robust score | stays: presence 0.60 to 0.77, mean 0.37 to 0.48 at every count; under an interval hidden in every channel the same-bin answer falls from 0.53–0.61 to 0.19–0.34 on the 2012 stays | [cell-pretext](verification/cell-pretext.md) |
| How the cells lay out a corpus on a clock | the 2019 stays' hourly rows sat on the bins' edges, where rounding put a reading a bin early: 0.24 of readings on an edge at 6 bins, 7 of 24 bins empty at 24; fixed by the grids' rule ([ADR-0082](adr/0082-a-reading-on-the-edge-of-a-bin-belongs-to-the-bin-it-opens.md)) | [cell-pretext](verification/cell-pretext.md) |
| Added data measured as the stays are | eICU demo matches the 2012 stays; the Water Quality Portal lies nearer a grid | [task-regime-sources](verification/task-regime-sources.md) |

### What changes the backbone

Each recipe by the instrument at 500 stays against the mixture of four. Bold passes the threshold
in force, s = max(0.014, the recipe's own): about 0.024 for one pretraining, 0.021 for two.

| Recipe | Pretrainings | Gain in area | Source |
| --- | --- | --- | --- |
| Scale, about 10⁸ and 3·10⁸ values | 1 each | −0.018, −0.021 | [layer-readout](verification/layer-readout.md) |
| Scale, about 10⁹ values | 1 | 0.02 to 0.05 below every mixture | [verdict-statistics](verification/verdict-statistics.md) |
| 25.3M parameters at about 10⁹ | 2 + 1 | −0.021 / +0.004; four epochs **−0.032** | [layer-readout](verification/layer-readout.md) |
| Intensive-care corpora alone | 4 | +0.015 [+0.005; +0.025], threshold 0.022 | [pretext-variants](verification/pretext-variants.md) |
| PhysioNet 2019 alone | 1 | +0.020 ± 0.005 | [layer-readout](verification/layer-readout.md) |
| Stays four times as often | 1 | +0.012 ± 0.003 | [layer-readout](verification/layer-readout.md) |
| Masks over three quarters of a window | 1 | +0.008 ± 0.005 | [layer-readout](verification/layer-readout.md) |
| Masks over the forecast tail | 1 | −0.019 ± 0.005 | [layer-readout](verification/layer-readout.md) |
| Water Quality Portal added | 2 | −0.014 on the probe, threshold 0.020 | [composition-screen](verification/composition-screen.md) |
| One interval hidden in every channel; fine-tuning's gain over the network from scratch at 50 stays | 2 | +0.020 beside the base's +0.026 over 6 bins; −0.003 over 24, −0.014 at 20 stays | [composition-screen](verification/composition-screen.md) |
| Cells of 24 bins; the same reading | 2 | **+0.029** [+0.017; +0.042], threshold 0.023, beside the base's +0.026 [+0.014; +0.038], threshold 0.031 | [composition-screen](verification/composition-screen.md) |
| Decoder of four blocks | 2 | **−0.037** | [pretext-variants](verification/pretext-variants.md) |
| Predicting a teacher's states | 2 | **−0.055** | [pretext-variants](verification/pretext-variants.md) |
| Contrast between a window's halves | 2 | **−0.103** [−0.125; −0.081] | [pretext-variants](verification/pretext-variants.md) |
| Hidden part's summaries beside reconstruction | 2 | not read: term learnt below a linear answer (0.57 against 0.63) | [pretext-variants](verification/pretext-variants.md) |
| 10⁹ continued on the task's domain, rate 1e-4 / 1e-3 | 2 / 1 | **−0.025** / −0.002 | [domain-continuation](verification/domain-continuation.md) |

### How the backbone is used

| Change | Result | Source |
| --- | --- | --- |
| All blocks side by side, not the last | +0.020 to +0.036 at 50 stays; registered as the reader | [layer-readout](verification/layer-readout.md) |
| Encoder slowed during fine-tuning (LP-FT) | loses up to 0.11; at the full rate within 0.01 | [fine-tuning-recipe](verification/fine-tuning-recipe.md) |
| Mean per channel, not over the stay | +0.037 / +0.038 at 200 / 500; same at initialisation; diagnostic | [head-and-representation](verification/head-and-representation.md) |
| Mean over the channels a stay measured | −0.058 / −0.052 behind the per-channel mean | [head-and-representation](verification/head-and-representation.md) |
| Network kept at its best epoch | +0.027 at every stay | [intensive-care-curve](verification/intensive-care-curve.md) |

### Transfer to a corpus the backbone never read

| Reading | Result | Source |
| --- | --- | --- |
| Pretext, unseen channels as drawn | loses to interpolation and regression by 0.12 to 0.21 | [zero-shot-pretext](verification/zero-shot-pretext.md) |
| Pretext, channel rows fitted without labels | within 0.006 of the reading backbone (2012, C-MAPSS); 0.02 behind on 2019 | [zero-shot-pretext](verification/zero-shot-pretext.md) |
| Pretext, rows copied from the same quantity | within 0.01 to 0.02 of the fitted rows | [zero-shot-pretext](verification/zero-shot-pretext.md) |
| Sepsis at 4,000 patients, rows fitted | +0.031 [+0.015; +0.047] over drawn rows; none at 500 stays on 2012 | [task-transfer](verification/task-transfer.md) |

### Events in telemetry

Frozen encoder against its initialisation; M1, M2 = the two satellite missions.

| Reading | Result | Source |
| --- | --- | --- |
| Nearest neighbours, unread sensors | M1 +0.033 [+0.005; +0.090], below the least gain 0.05; OPS-SAT **−0.069** [−0.110; −0.026]; M2, SKAB indistinguishable | [anomaly-tasks](verification/anomaly-tasks.md) |
| Channels' summaries against the untrained encoder | SKAB **+0.188** [+0.057; +0.340]; OPS-SAT −0.086 [−0.160; −0.002] | [anomaly-tasks](verification/anomaly-tasks.md) |
| Each month as its own reference | alarm on 1–4 % of normal windows, from 64–98 %; M1 +0.007 [−0.011; +0.037] | [anomaly-tasks](verification/anomaly-tasks.md) |
| Counts of readings alone | near chance on M1, M2; OPS-SAT 0.387, below the plain count 0.51 | [anomaly-tasks](verification/anomaly-tasks.md) |
| States of pretraining on the satellites' first halves | M1 +0.018 [−0.008; +0.045]; 87 % of M1's events hold no reading beyond ten deviations | [composition-screen](verification/composition-screen.md) |
| Raised windows: is a reading's size kept? | kept, 0.85 to 1.41 times the initialisations' at ×3; normal windows lie 2.3 to 3 times as far apart | [magnitude-in-states](verification/magnitude-in-states.md) |
| Other distances over the states | no advantage of pretraining by the declared rule | [anomaly-signal-in-states](verification/anomaly-signal-in-states.md) |
| Whitened Gaussian against each month | M1 +0.009 [−0.009; +0.026]; M2 −0.41 below initialisation | [telemetry-readout](verification/telemetry-readout.md) |
| Pretext's error per channel, less its ridge | **−0.121** [−0.194; −0.058]; raw −0.026 | [telemetry-readout](verification/telemetry-readout.md) |
| Taught 3, 5 or 10 events | +0.01 to +0.05 under either encoder, interaction −0.017 to +0.010; over taught trees +0.10 to +0.12 | [telemetry-readout](verification/telemetry-readout.md) |
| Best zero-label bar on M1 | the cells' farthest neighbour 0.154 against the states' 0.090; the bar's number rests on a near-constant feature's spread and read 0.017 refitted with 39 windows fewer, the same within every month; under one alignment of the months both read 0.21, the states 0.18; recomputed under the floored standardisation in the channel-local note | [telemetry-readout](verification/telemetry-readout.md) |
| Fine-tuning on 5, 10 events, 2,000 steps, against its initialisation | +0.045 [+0.010; +0.089], −0.024 [−0.043; +0.015]; neither a large gain nor harm | [taught-fine-tuning](verification/taught-fine-tuning.md) |
| Fine-tuning at 200 steps against 2,000, every encoder | 5 events +0.035 [+0.014; +0.082]; 10 events +0.105 [+0.064; +0.154]; mechanism not shown, length chosen on the months read | [taught-fine-tuning](verification/taught-fine-tuning.md) |
| All 99 events taught, M1 | frozen direction: pretrained 0.261, 0.217, initialisation 0.266; fine-tuning at 2,000 steps 0.093 to 0.096; trees 0.154 | [taught-fine-tuning](verification/taught-fine-tuning.md) |
| Trained on all 99 events, length chosen on later fitting months, against the direction at its initialisation | 0.265 against 0.266, −0.001 [−0.044; +0.040]; 500 steps chosen, longer runs read worse; 11 of 62 events found by no arm; pretrained 0.152, 0.219; the direction finds the six unseen classes (0.57 to 0.84), the trained network 0.27 to 0.34 | [telemetry-supervised-reference](verification/telemetry-supervised-reference.md) |
| Each channel's hour against its own recent hours (6 to 72), untrained encoder's states beside | no label, largest departure over channels: 0.179 against the cells' bar 0.160, +0.019 [−0.093; +0.086], recall 0.61 at 1 %; taught, departures beside the state **−0.079** [−0.138; −0.036], as order statistics −0.001 [−0.011; +0.003]; trees over the departures recall **0.84 to 0.88** at 1 % (direction 0.60), area 0.17 to 0.19, 7 of the 11 unfound events found | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| The same on the second mission, as a confirmation | no label, largest departure **0.885** against the bar 0.627, **+0.258** [+0.199; +0.322], against the taught direction 0.900 and the whitened states 0.687; taught, departures beside the state **−0.052** [−0.079; −0.028], order statistics +0.001 [+0.001; +0.002]; trees +0.006 [−0.017; +0.026], every taught arm finds 228 of 229 events at 1 % | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| The same detector in the package, a campaign cell against the report's answers | every month ranked alike, least Spearman 1.00000 (M2) and 0.99998 (M1), top 1 % held; M2 the same to the bit; area and recall at 1 % equal at four decimals (M1 0.179, 0.607; M2 0.885, 0.996) | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| Windows of 6, 24, 72 hours ending at the scored hour, untrained encoder, layout chosen on later fitting months, against the hour | no layout chosen; read beside, 6x6 under the direction **−0.130** [−0.195; −0.066], under the whitened distance **−0.059** [−0.136; −0.008]; smoothing the hour's scores −0.18 to −0.23; pooling the previous hours' states −0.006 [−0.037; +0.021]; trees over the cells with 24 hours +0.023 [−0.037; +0.060]; none of the 11 unfound events found, which are local (10 of 11), touch 3 channels of 48 (median) and last 5.5 hours against 12 channels and 15 hours for the found | [telemetry-context](verification/telemetry-context.md) |
| The pretext that forecasts each channel's hour from the 47 before it, two pretrainings, its error read by the largest channel | against `channel_local` −0.018 [−0.074; +0.039], against the last hour carried forward +0.036 [−0.033; +0.112]: around or below; recall at 1 % 0.59 against the bar's 0.60, the raw error's 0.67; every history-referenced detector ranks an event's later hours at chance, so the area reads the tail (an onset-only oracle 0.30, these 0.12–0.21); M2 0.889 against the bar 0.886 and the carried hour 0.928 | [telemetry-history-pretext](verification/telemetry-history-pretext.md) |
| The forecasting pretext against a ridge per channel over the same 47 hours, two pretrainings, on months it read, held out and never read (the first mission's later years, 2007 to 2013), Chronos-2 zero-shot beside | read 0.87 [0.82; 0.92], held 0.84 [0.81; 0.88], **the later years 1.00 [0.94; 1.06]: noise**, the direction closed; there 1 % of cells at values up to 26,000 carry 99 % of the decoder's loss and 98.5 % of the ridge's, and on the 1,003 windows with ordinary values the decoder reads 0.020 / 0.030 against the ridge's 0.0098 (2.2 / 3.3 on the median window), growing with the years, while Chronos-2 reads 0.0007 on the mean's squared error there as on the held months (0.0008) and the decoder 0.012 / 0.025; M2 unread 0.92 [0.88; 0.97], Chronos-2 level with the decoder but for eight cells whose history holds a reading of 2·10⁹ | [telemetry-history-pretext](verification/telemetry-history-pretext.md) |
| Chronos-2 zero-shot against the best of nine classical answers (the ridges, the answers with no model, and AutoETS, AutoARIMA, AutoTheta and seasonal naive fitted on each window's own 47 hours), squared error of the hour's mean, geometric mean over windows, on the months read on 2026-11-15 | first mission's later years **0.475** [0.454; 0.499] against AutoARIMA, at least the least gain of 0.80; second mission's unread months 1.020 [0.929; 1.148] against AutoARIMA, level with it, AutoETS 0.94 and AutoTheta 0.90 trailing; held months 0.68 and 0.96. Post hoc: lower than AutoARIMA on 85 % of the later windows; from the held months to the later years Chronos-2's own error holds (6.0·10⁻⁴ → 6.2·10⁻⁴) and AutoARIMA's (1.45·10⁻³ → 1.31·10⁻³), the ridge over the window's grows 14-fold and the decoder's 17-fold | [telemetry-history-pretext](verification/telemetry-history-pretext.md) |
| Chronos-2's envelope for each channel's hour (10th to 90th percentile from the 47 hours before) as an event detector, alone and fused with the 24-hour bins' departures, against the best of the twelve departure arms, first mission, events beyond chance at 1 % | envelope by its largest channel −2.9 [−11.9; +6.2], fused mean +0.9 [−2.9; +3.8], neither confirmed, both under the least gain of 10.6; the envelope finds 48 events at 1 % against the bar arm's 42, but fewer beyond chance (29.5 against 32.4); at its own alarm every candidate raises more false runs (201 to 478) and a lower F-score (0.11 to 0.19) than the arm that leads the F-score (124; 0.269) | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| Chronos-2 zero-shot on 47 hours against the best classical answer in each satellite's first 30 days, read as a new system (the local forecasters on the same hours, the answers with no model); another satellite's nearest series of the same kind handed beside | M1 **1.29** [1.22; 1.37], harm; M2 **0.75** [0.66; 0.86], real and small: the claim of a lead from the first days not met; with every hour so far 0.92 and 0.64, descriptive; the nearest series on M2 **1.15** [1.07; 1.23], harm, though the route carries the hour itself (oracle 0.06) | [telemetry-cold-start](verification/telemetry-cold-start.md) |
| The departures' floor and alarm fitted on the first mission's first 7 to 365 days instead of seven years, read on the validation months | at 1 %, fitted on 7 to 30 days `mean`, `bins-24h` finds **+4.5 to +4.7** events beyond chance over the whole side (lower edges +0.4 to +0.6), +4.4 [+1.1; +8.5] at a year: the floor fitted on years costs events; at its own alarm, fitted on 7 to 30 days, flags 4.4 to 13.5 % of normal windows (987 to 3,192 false runs), from day 60 1.15 to 1.39 % (18 to 94; whole side 1.92 %, 119) with the F-score at or above the whole side's | [telemetry-cold-start](verification/telemetry-cold-start.md) |
| Chronos-2 zero-shot on each turbine of two wind farms read as new, first 30 days: from the past against the best classical answer with the farm's ridges and trees (A); with its neighbours' past (B); with six operating signals of the hour against the best classical answer that knows them, without the farm's models and with them (C) | A **1.27** [1.19; 1.35] and **1.26** [1.20; 1.33], harm; B **0.994** [0.991; 0.998] and **0.981** [0.977; 0.985], real and small; C without the farm **0.99** [0.95; 1.02], noise, and **1.06** [1.02; 1.10], harm, against the cell's own regression; C with the farm **1.84** [1.71; 1.97] and **2.11** [1.98; 2.25], harm; descriptive: on every hour since the start 0.83 and 0.91 without the farm, the farm's trees 0.54 and 0.50 | [wind-fleet-cold-start](verification/wind-fleet-cold-start.md) |
| Labelled faults of wind turbines (19 turbines of three farms, 24 excerpts with a fault and 27 without; the area between them, pairs inside a farm): the telemetry's twelve departures, a model of normal behaviour per component temperature, and that model fitted on the farm's other turbines alone; a first reading void for its instrument, the corrected one chosen on its labels | departures 0.68 (chance 0.18); normal behaviour 0.73 (0.0097); the farm's model **0.73** [0.56; 0.87] (0.0084 against a level of 0.0083, 0.0094 over two million shuffles): none confirmed. With no model, the share of an event's rows out of normal operation 0.80 | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| The departures' floor of a value without spread taken from its own channel (its other values' spread, else its readings' smallest step, else none) instead of every channel's typical spread, the same 48 excerpts, declared before the run | best of twelve 0.727 (chance 0.052) against 0.680; `max-bins-6h` −0.047 (chance 0.47): no difference seen, taken for not depending on other channels' scale. Farm C gains, farm A falls on 10 arms of 12: its grid frequency's 0.1 Hz steps no longer depart about 80 floors | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| Chronos-2 zero-shot as a model of normal behaviour for a turbine's component temperatures: slow linear rises (7 to 30 days, 1 to 4 robust deviations) added to fitted years without a fault, six excerpts; the lift of the reading's statistic against the trees fitted on the farm's other turbines; the second reading declared with a floor, a lead of **0.05** over a ridge on the same hours | given a temperature's recent hours 0.007 against the trees' 0.346 (108 rises): the forecast follows the rise. Without them, on a stretch of 168 or 720 earlier hours, 0.150 and 0.214 against the trees' 0.354 (90 rises of five excerpts); against the ridge **−0.016** [−0.25; +0.19] and **−0.050** [−0.22; +0.14]: no form passes the floor, and the gaps lie within the test's noise, so the declared closure is not carried out and the test is repaired first | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| TabPFN v2 (not fitted; 10,000 fitted hours of the farm's other turbines as context) as a model of normal behaviour, on the test repaired: every 30-day month of 27 fitted years without a fault takes the rise in turn, 18 turbines, the lead read over the turbines and the months they share; declared with a floor, a lead over a ridge on the same rows with its lower edge **above zero** at 2.5 %, read by months and by half-years | over the ridge **0.064** [0.031; 0.097] by months and **0.072** [0.026; 0.119] by half-years: it passes the floor; beside the trees +0.003 [−0.007; +0.013], level, at 0.93 to 0.97 of their error. The ridge is linear, so the lead is what the trees have over it (0.061). Two defects found after the reading (two farms' months counted apart though they share weather; one temperature's impossible values) leave 0.059 [0.026; 0.093] and 0.063 [0.013; 0.114] | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| The same labelled faults with a failed sensor's readings read as missing (a temperature outside −50 to 200 °C, or whose own least or largest reading is; an hour whose condition lies beyond the farm's other turbines' span answered by no model), the three bars read again as declared, and a third time with no reading kept of a sensor that failed through more than half of the fitted year; and the test of added slow rises with the two farms that share weather on one clock, 70 months | the farm's model **0.688** [0.52; 0.83] (chance 0.036) against 0.731, normal behaviour 0.658 [0.42; 0.82] (0.067) against 0.727, both as predicted; the departures 0.731 [0.53; 0.89] (0.046) against 0.727, unmoved: none confirmed, no pair resolved. The third reading gives the same areas, no fault changing order with a quiet excerpt. The models had read three faults at 1.00, and the farm's model a quiet excerpt of one of their turbines at 0.99, by the codes. The share of readings removed alone reads 0.57. On the held-out layout a family of two must reach 0.72, with a power of 0.23 to 0.59 between 0.65 and 0.70. On one clock the trees lead a ridge on the farm's rows by 0.048 [0.018; 0.077] and are not resolved from a ridge on the turbine's own 720 hours (−0.024 [−0.061; +0.013]); a lead of 0.05 is confirmed in 83 to 92 % of simulated readings | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| TabPFN v2 (not fitted) given a turbine's own first days alone: the hours that end a week before each 30-day segment (72, 168 or 720) as context, against a ridge and small boosted trees fitted on the same rows, on the same test of added slow rises; the claim at 72 hours, a lead over both with each lower edge **above zero** by months and by half-years, the other lengths read beside | at 72 hours over the ridge 0.029 [0.008; 0.050] and 0.024 [−0.006; 0.055], over small trees 0.024 [0.006; 0.041] and 0.023 [0.008; 0.039]: three of four edges, so not confirmed, and not closed either (both upper edges above 0.03); a second reading of this size would confirm such a lead in about three readings in ten. Beside: about 0.02 over small trees at each length; with a month of its own hours a turbine's small trees are not resolved from the farm's trees (+0.021 [−0.020; 0.061]), nor is the tabular model (+0.038 [−0.0001; 0.077]) | [wind-fleet-detection](verification/wind-fleet-detection.md) |
| Chronos-2 fine-tuned by low-rank adapters for a turbine read as new (on the farm's other turbines, before 2020) and for a farm read as new (on the other farm alone, two seeds; with satellite series beside), first 30 days of 2020 to 2022, with the hour's operating signals; a pilot under rules written before the runs but not registered | new turbine against the farm's trees fitted before 2020 with the turbine's fold left out 1.16 [1.08; 1.25] and 1.24 [1.18; 1.31] (zero-shot 1.75 and 1.97; against the row above's trees 1.23 and 1.33): a gap remains, largest on the stator, the pitch motors and the transformer; against zero-shot 0.67 and 0.63. New farm against the best answer without the farm 0.65 and 0.64, 0.76 and 0.79 [0.76; 0.82] by seed: a descriptive gain, one upper edge over 0.80, against a bar weakened by a defect of units fixed later. Satellites beside the turbines 1.04 to 1.07 on Kelmarsh, 0.98 to 1.04 on Penmanshiel: nothing. Longer fits read lower in three of four comparisons (0.91 to 0.97). After the run: on every hour since the start it leads the classical bar from day 7 and day 14 (0.82, 0.86), a bar in which no answer reads the farm and more than 47 hours of the turbine | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| Chronos-2 fine-tuned for a turbine read as new, its recipe settled on starts in 2020 to 2022: two seeds' mean at 64,000 steps, from the start against the trees corrected by the turbine's own hours, from 47 hours (fitted on draws of exactly 47 hours) against the tuned trees, on the folds that did not choose the recipe; the steps then read at a cut of 2022 | from the start **0.721** [0.686; 0.763] and **0.837** [0.806; 0.866], below 1 on every turbine; from 47 hours **0.728** [0.672; 0.782] and **0.875** [0.837; 0.917], on Penmanshiel carried by two turbines of eight (over turbines 0.874 [0.671; 1.064]); a farm never read, against the best answer without it, 0.54 and 0.56, its recipe chosen on those cells; the turbine's own hours added to the forecaster nothing; on the six temperatures that follow load and pitch it trails the trees, 1.08 to 1.09 from the start and 1.35 and 1.47 from 47 hours. On the fold that chose the recipe, the other farm beside, a larger adapter and complete hours did not help on both farms; read at the mean of its quantiles it gained too little to keep. Handed the trees' answers 8–12 % better, matched or beaten by blends of it with the trees (read after the run); not taken, since its answer contains the bar's trees. At the cut of 2022, from 128,000 to 256,000 steps a further 6–10 %; at 256,000, read beside on one fold and ten dates, the cells that chose the steps: Penmanshiel 0.658 [0.603; 0.720] from the start, 0.586 [0.515; 0.659] from 47 hours; Kelmarsh 0.703 [0.636; 0.771] from 47 hours | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| A third farm, of another maker (Hill of Towie, eleven of its 21 turbines read), in the fine-tuning corpus and read as a new farm, starts in 2020 to 2022, two seeds fitted for 64,000 steps with adapters kept every 8,000: two source farms for one for a farm read as new, the third farm beside at a third of the draws for a new turbine, each also at equal draws of the base's farm | a new turbine with the third farm beside 1.07 and 1.07 from the start, 1.12 and 1.06 from 47 hours, no lead at equal draws (1.00, 1.03): closed. Two source farms for one 1.09 and 0.97, not adopted; 0.93 at equal draws, and the longer fit the rule then asks for was not run. The third farm read as new, fitted on the other maker's two farms: **0.817** [0.799; 0.837] of the zero-shot model, read at 16,000 steps, a lead within every group of temperatures that does not grow with more steps; **0.569** [0.548; 0.591] of a bar that holds no farm of its maker, which the zero-shot model alone leads at 0.697 | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| The interval a lead on turbines read as new is judged by, simulated on the held-out reading's layout (two, four and ten turbines, starts every 35 days through two years) with spreads measured on validation cells, no lead planted, at a nominal 2.5 % | drawn over the starts alone it confirms a lead that is not there in 5 % to 34 % of readings, over the turbines alone in 1 % to 25 %; **both spreads added and read against Student's t: 0.1 % to 1.5 %**, the interval the held-out reading takes. It finds a true 0.80 in 80 % of readings on six turbines and 98.5 % on ten (39 % and 91 % in a family of four rows); in that family the least gain of 0.80 is reached in 32 % of readings on six turbines at a true 0.65. The validation rows of a farm read as new keep their leads under it: 0.554 [0.514; 0.598] and 0.569 [0.534; 0.605] of the bar, 0.816 [0.778; 0.857] of the zero-shot model | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| Chronos-2 fine-tuned for a new turbine of the third farm on that farm's other turbines (Hill of Towie, eleven turbines in four folds, fitted before 2020), first month of 31 starts in 2020 to 2022, the mean of two seeds at 64,000 steps, declared before the run; the interval over the turbines and the months of their starts, a family of two rows under Holm | from the start against the trees tuned or corrected by the turbine's own hours **0.689** [0.633; 0.751]; from 47 hours against the tuned trees **0.688** [0.597; 0.793]: both leads stand, below 1 on every turbine (0.60 to 0.75; 0.52 to 0.87), and both rows go to the held-out reading. The curves read 0.91 and 0.92 of their level at 32,000 steps, most of it by 48,000, so the steps are not settled. Over starts: without the converter's water 0.70 and 0.70; no lead on the main bearing (1.09 [0.99; 1.19], 1.05 [0.92; 1.19]) | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| Chronos-2's recipe for the held-out reading, read on one fold of each farm, the transfer on every read turbine, at a cut of 2022 (first month of starts in 2022, ten dates a farm): a constant rate, adapters kept every 16,000 steps, the mean of two seeds, declared before the runs | steps by the declared rule: **512,000** on the two farms of one maker (s 3.2 %, c47 7.5 % below 256,000) and **384,000** on the third; at those steps, over dates, Penmanshiel 0.711 [0.621; 0.796] of the trees with the turbine's history from the start and 0.730 [0.680; 0.782] of the tuned trees from 47 hours, Hill of Towie 0.580 [0.522; 0.641] and 0.671 [0.545; 0.801]. The mean of six kept adapters' answers reads **0.954** [0.945; 0.963] of the last two over five pairs: taken. Twice the rate saves no steps. Fitted on the maker's other farm, a farm read as new levels by 128,000 steps under the rule, 0.38 and 0.40 of the best answer from the turbine's own hours; 256,000 reads 2.0 % lower jointly (averaged 3.3 %), beyond the noise of the dates, and the held-out reading takes it at no cost (after the run). On two turbines that fit trails one on the farm's own other turbines by 31 %, with half their series | [forecaster-adaptation](verification/forecaster-adaptation.md) |
| The fine-tuned forecaster **read once on the turbines and years held unread** (sixteen turbines of three farms, first month of starts in 2023 and 2024; fourteen fits, none reading a held turbine or an hour from 2023; a family of five rows under the interval over the turbines and the months of their starts, declared before the fits) | a lead in every row of the family. A new turbine from the start against the trees with its history **0.631** [0.562; 0.708] on two farms of one maker and **0.539** [0.449; 0.648] on the third; a new farm of the same maker **0.454** [0.392; 0.527] of the best answer without the farm and **0.385** [0.341; 0.434] of the zero-shot model; a farm of another maker **0.545** [0.491; 0.605] and **0.816** [0.768; 0.867]; from 47 hours on the third farm **0.660** [0.535; 0.814], on the two farms 0.735 [0.591; 0.914] beside. The least gain of 0.80 is reached in all but the zero-shot comparison on another maker's farm and the 47-hour row. No turbine reads at or over 1; six of eight predicted ranges held, the two of a new farm of the same maker read 1 % under. In degrees, read after the fact, the mean error on a new turbine falls from 0.87, 0.95 and 0.62 °C to 0.76, 0.84 and 0.52 °C, and the root mean square is level on one farm (1.55 °C) | [fleet-held-out-reading](verification/fleet-held-out-reading.md) |
| Synthetic thermal systems (each one turbine's grey-box models on a real span's operating conditions, randomised within calibrated widths; a generic arm of coupled random filters) as fine-tuning data beside a farm's turbines, Kelmarsh fold 0, 2,000 steps, one seed, the 2019 cells of one turbine; a diagnostic of the method, no registered rule | mixed at 1/8 of the draws 1.009 [0.983; 1.037] of the real series alone (generic 1.030 [1.010; 1.048], harm); read first, then the real series, 0.991 [0.964; 1.016] of the real series twice at equal steps; fitted on the systems alone 0.817 of zero-shot, against 0.710 for the real series alone; on held-out systems the real series alone answer as well as the systems (1.817 and 1.800 of an oracle). The systems match the real changes' correlations to about 0.08, but a classifier still tells them apart (no heat flow between components, no sensor noise) | [synthetic-systems](verification/synthetic-systems.md) |
| Events the channels' departures miss, against other detectors with no label at 1 % false alarms | others find 6 of 13, 3.67 beyond chance, at most 10.67 possible, least 11; stays deferred; fusion +0.131 [+0.037; +0.234] over `channel_local`, +0.066 [−0.052; +0.176] over the mean of the departures | [telemetry-ceiling](verification/telemetry-ceiling.md) |
| The 11 events nothing found, on their annotated channels, ten minutes against the hour | one gained, two lost, least 4; not queued; six stand out at the hour beyond chance | [telemetry-ceiling](verification/telemetry-ceiling.md) |
| The departure bar, chosen on months no detector was read on (2000–2003, a class nearly absent later left out), then read forwards on the validation months | beyond chance at 1 %: mean over 72 hours 14.6 of 42 against 5.2 for the bar chosen by area; beyond chance the order turns on validation (Spearman −0.03), best 32.4 of 61, so the bar is the best of twelve in each reading | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| The oracle and trees taught the events against both bars on the validation months | beyond chance: trees over `bins-24h` **+10.0** [+3.1; +17.0] over the best of twelve, the 6-hour trees +3.3 and +5.4 unresolved; F-score at the own alarm: trees 0.15 to 0.28 against 0.269, the 6-hour trees below it, as they raise 344 to 367 false runs; at the best alarm, chosen on the months read, trees 0.71 to 0.81 against 0.53 to 0.69; the verdict becomes the excess alone | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| The raw telemetry's input: the fitting side's scale per channel, and whether the channel-local detector reads it | the labelled events set the standard score's scale (44 to 94 % of the variance of ten Mission1 channels from 0.3 to 1.1 % of their readings; Mission2's channels 18 to 20 with a standard deviation of 534, 22 and 9 robust deviations, read as constant); the telemetry takes the robust score held to 100, which clips five normal readings in 50 million; the detector's value summaries are invariant to the scale, its readings-count summary is not and carries 50 to 71 % of its top-1 % windows (0.5 to 2 % of the verdict arms' move under the exact change of score) | [telemetry-input](verification/telemetry-input.md) |
| The twelve departure arms on the telemetry published under the robust score, the verdict's bar | the best of twelve finds 32.4 of 61 events beyond chance on either publication and the least gain of 10.6 stands; ten arms move by under one event, the two over 72 hours by up to 4.7 through the readings-count floor | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| The twelve departure arms read again under today's instrument (a reading on a bin's edge opens that bin; every departure floored in its own channel's unit, the readings count at a ratio of 1.1), and beside them with the readings count out | the bar 32.4 events beyond chance and its least gain 10.6 stand, every arm within 0.03 events of before; the package's detector ranks the bar's windows as the report does (Spearman 1.00000 in each month); without the count the 72-hour arms find 1.1 to 23.1 more (`mean`, `bins-72h` 4.7 to 27.8) and the bar 4.1 fewer | [telemetry-channel-local](verification/telemetry-channel-local.md) |
| States and pretext of two pretrainings over the robust publication | M1 states less initialisation +0.019 [−0.005; +0.041], pretext's error less interpolation +0.007 [−0.011; +0.047], the leg's conditions unmet as before; M2 states 0.05 against 0.45 untrained and 0.79 summaries (−0.40 [−0.60; −0.34]); the encoder answers M2's channels 19 and 20 above interpolation, channel 18 below it under either score | [composition-screen](verification/composition-screen.md) |

### What the failures have in common

- **A better pretext loss is not a better backbone.** Thirteen passes over the mixture lower it and
  lose 0.057 under fine-tuning to eight passes.
- **The loss sits in the top blocks.** Under about 10⁹ values the early blocks read like an
  untrained encoder and the deficit grows to the last.
- **The probe's average loses what the task reads, not the tokens.** A linear map recovers a median
  86 % of a channel's level from its own tokens, 15 % from the mean over the stay (31 % before
  training); pooling per channel adds 0.04, and pretraining has no share in it
  ([note](verification/head-and-representation.md)).
- **Pretexts are solved by cues that are not the task:** interpolation under heavy masks, the clock
  of measurements under contrast, a linear answer for hidden summaries.
- **Pretraining reads little that is sampled like the tasks.** Only the stays read channels at
  their own times: 1 to 3 % of the values along the scale curve
  ([note](verification/pretraining-corpus-sampling.md)).
- **Below 500 labels the network's gap is representation; above it, the trees' table.** From 500
  stays both the network and a linear head over the summaries stop 0.03 below the trees
  ([note](verification/gap-to-the-trees.md)).

## Limitations

- **Validation only.** Each configuration was chosen on the side it is reported on; the single test
  run removes that bias.
- **Resolution.** At 500 stays the instrument resolves 0.02 to 0.03; published gains of
  self-supervision in the clinic at 10 % of labels or more are 0.004 to 0.013, below it.
- **Few independent units.** FD001 has 21 validation engines; its 95 % interval covers about 92 %
  on known answers.
- **Two main tasks.** The intensive-care task learns from set A only, so its levels are not
  comparable with published benchmarks.
- **Controls' rates.** The network from scratch and fine-tuning chose the lowest rate on their grid;
  a lower one was not read. Between two runs the network moved by 0.011 at 200 stays. In the
  confirmation on set B the network from scratch ran at 0.003 at 50 and 100 stays, the upper
  edge the half chose, which reads 0.009 below the default rate there.
- **Accelerators.** Arms ran on Colab G4, A100 and Kaggle T4; between them an arm drifts by up to
  0.7 RMSE.

## Next

1. The clinical leg is confirmed at 20 and 50 stays and reads nothing at 200, so the larger
   shape, held for a confirmed gain at 200 stays, is not run. Whether cells of 24 bins add to
   the base stays a comparison on the half. The named levers for a larger gain remain the
   pretext (a cell's mean, which interpolation answers on a grid) and the scale of data in the
   tasks' regime (credentialed MIMIC-IV or the full eICU).
2. Read once on turbines and years held unread, the fine-tuned forecaster leads in every row
   of its declared family, by the least gain on a new turbine from the start and on a farm of
   the same maker read as new, under an interval over the turbines and the months of their
   starts
   ([ADR-0087](adr/0087-a-lead-on-a-few-units-is-held-to-their-spread-as-well-as-the-occasions.md)).
   Whether that lead finds faults sooner is not shown. The
   detector of faults for the fault benchmark's held-out turbines is not set yet. On the
   repaired test of added slow rises a tabular foundation model given the farm's other
   turbines passed the floor, level with the farm's trees. With a failed sensor's readings
   removed the farm's model ranks the read turbines' faults at 0.69, where a claim above
   chance on the held-out turbines has a power of 0.23 to 0.59. A claim there will rest on
   the test of added slow rises, with the ranking of faults beside it, and the fault
   benchmark's held-out turbines stay unopened until a foundation model shows more than a tie with the trees.
   On a turbine's own first three days the tabular model's lead over a ridge and small trees
   was not resolved, so no foundation model is read on the faults or on the fault benchmark's
   held-out turbines.
3. Open the frozen test side once.
