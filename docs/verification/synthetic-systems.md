# Synthetic thermal systems as fine-tuning data for the published forecaster

The fine-tuned forecaster leads the farm's trees on most temperatures of a new turbine but trails
them on six that the load drives: the hub, the stator, the three pitch motors and the
transformer (`forecaster-adaptation.md`). This note asks whether synthetic systems — a real
span's operating conditions with temperatures drawn from a physical model — teach it the
response it lacks. A synthetic system can only teach what its model renders, so the model is
measured first against the trees, then its free runs against the real spans, and only then is
anything drawn for a fit. Every number here is from validation years (2016–2019), Mac CPU, and
reads no turbine or year held unread.

## 2026-12-03 — measured: a grey-box thermal model against the farm's trees

**Question.** How much of each temperature's hour-ahead behaviour does a lumped thermal model
render, given the hour's conditions, beside the farm's boosted trees that read the same?

**Conditions.**

| | |
|---|---|
| Code | `scripts/thermal_network.py`, `scripts/thermal_network_audit.py` at `16e4b14d3`, where every script of this note last ran; every section but the last ran on an earlier form of them, before a system became one turbine. The scripts were removed in the next commit, the direction closed. |
| Cells | Every unheld turbine of Kelmarsh (4) and Penmanshiel (10) read as new from starts in 2019, days 2, 7 and 14 pooled (`fleet_cold_start_cells.py`, 24 windows per start and day, seed 101): 2,540 and 7,148 windows. |
| Answers | `physics_fleet`: one model per temperature fitted on the farm's turbines outside the new turbine's fold (4 and 5 folds); `physics_own`: the turbine's own model, beside. Both on hours before 2019, an hour ahead from the two hours before and the conditions of both. |
| Bar | `fleet_nbm_trees` fitted before 2019 without the fold (`fleet_tree_answers.py`). |
| Measure | As `forecaster-adaptation.md`: geometric mean over windows of the answer's squared error over the bar's, 95 % interval over whole starts, within each group of temperatures. |

**The model.** Two thermal masses sampled hourly are exactly a regression of the hour's
temperature on the two hours before; on top of that, each a known piece of a turbine's physics:

| Term | Physics |
|---|---|
| sources by kind of component, bent at their quartiles and ninth decile | stator and transformer losses grow with the load squared, bearings' with the rotor's speed, a pitch motor's with the blades' movement and the hour's change of load and wind |
| a heat source times each air flow (rotor speed, wind) | heat the flow carries away |
| the last hour's temperature times the state (each source and flow, now and an hour before, bent) | a rate of cooling that follows the operating state: forced ventilation switches with the rotor |
| the two hours before bent outward at the temperature's deciles | heaters below a band, fans and coolers above it |

Ridge on columns scaled to unit spread, its penalty chosen on the last fifth of the hours fitted.

**Against the trees**, first: the model linear in its sources; second: the model above.

| Group | Kelmarsh, fleet / own | Penmanshiel, fleet / own |
|---|---|---|
| all | 2.24 / 2.10 → **1.34** [1.31; 1.38] / **1.04** [1.01; 1.08] | 1.98 / 1.80 → **1.18** [1.13; 1.23] / **0.90** [0.86; 0.93] |
| stator | 5.66 / 5.46 → 1.38 [1.22; 1.55] / 1.19 [1.03; 1.38] | 5.16 / 5.15 → 1.52 [1.34; 1.69] / 1.45 [1.32; 1.57] |
| pitch motors | 4.22 / 4.14 → 1.54 [1.41; 1.68] / 1.59 [1.45; 1.73] | 4.82 / 4.72 → 1.41 [1.30; 1.53] / 1.28 [1.16; 1.40] |
| transformer | 1.34 / 0.74 → 1.31 [1.23; 1.42] / 0.65 [0.58; 0.76] | 1.59 / 0.64 → 1.34 [1.16; 1.48] / 0.53 [0.44; 0.60] |
| main bearings | 2.52 / 2.36 → 1.31 / 0.90 | 1.97 / 1.62 → 1.26 / 0.87 |
| generator bearings | 1.90 / 1.68 → 1.59 / 1.05 | 1.83 / 1.75 → 1.35 / 1.17 |
| gear oil | 2.22 / 2.20 → 1.22 / 0.84 | 1.70 / 1.58 → 1.30 / 0.85 |
| cabinets and nacelle | 1.21 / 1.12 → 1.12 / 0.91 | 0.92 / 0.74 → 0.92 / 0.70 |

**Where the trees' lead lay** (stator, every usable hour of 2019, MSE; diagnostic scripts in
the run's files):

| Answer on the model's own inputs | Kelmarsh | Penmanshiel |
|---|---|---|
| linear in its sources | 0.52 | 0.32 |
| boosted trees of depth 1 (each input alone) | — | 0.147 |
| boosted trees of depth 2 (pairs) | 0.140 | 0.087 |
| boosted trees of depth 6 | 0.131 | 0.081 |

Trees of depth 2 hold nearly all of the trees' lead, and their largest pairs (SHAP interaction)
are the last hour's temperature with the rotor's speed an hour before, with the heating band and
with the load squared an hour before: the rate of cooling follows the operating state. Adding
the 24 hours before and the power's last day to a linear model moved the stator by a fifth; the
same inputs read nonlinearly by fourfold.

**Conclusions.**

- A model linear in its sources renders the transformer and the cabinets as the trees do and
  trails them four to six times on the stator and the pitch motors.
- The trees' lead there is a pairing of the same inputs, not further inputs: the rate of
  cooling depends on the operating state.
- With that rate, bends in the sources and the temperature, and heat times flow, the model
  trails the trees by 1.38–1.54 on the stator and the pitch motors as a fleet model, and a
  turbine's own model matches them overall (1.04 / 0.90).
- Heat times flow is the physical product only: a flow times a flow added noise where the pitch
  is idle and was left out.

**Limitations.** Fitted on three years of two farms of one maker; the reading is on 2019 alone,
nine (Kelmarsh) and ten (Penmanshiel) starts. The models are fitted an hour ahead; the systems
are free runs of them, whose fidelity is the next section's question. The fleet model is the
fair comparison with the trees; a turbine's own model reads its own past, which no new turbine
has.

## 2026-12-03 — measured: the models running free, and how far they may be randomised

**Question.** A synthetic system is a model run free on a real span's conditions. Do the fitted
models, run so, behave as the real temperatures do, and how far may they be randomised before
they stop doing so?

**Conditions.** Each turbine's own model fitted an hour ahead on 2016–2018, then refined on the
error of 24-hour free runs from starts 12 hours apart (damped Gauss-Newton, sensitivities
carried forward, held near the fit). The spans: the fit's own (Kelmarsh and Penmanshiel fold 0,
hours before 2020, every condition read), 60 spread over each farm. Per span and temperature:
the spread, the forgetting (one less the lag-one autocorrelation) and the response (the
correlation of the hourly change with the power's); medians per kind
(`scripts/synthetic_calibration.py`).

**Free runs with no randomisation against the real spans**, the six temperatures the load drives:

| Kind | Kelmarsh: forgetting real / runs | response real / runs | Penmanshiel: forgetting | response |
|---|---|---|---|---|
| stator | 0.104 / 0.081 | 0.367 / 0.342 | 0.058 / 0.057 | 0.486 / 0.407 |
| pitch motors | 0.112 / 0.136 | 0.264 / 0.255 | 0.136 / 0.144 | 0.305 / 0.229 |
| transformer | 0.028 / 0.027 | 0.460 / 0.453 | 0.025 / 0.025 | 0.500 / 0.462 |
| hub | 0.012 / 0.013 | −0.052 / −0.011 | 0.013 / 0.015 | 0.111 / 0.148 |

Three things the first runs got wrong were found and mended before this table:

| Fault | Mechanism | Mend |
|---|---|---|
| pitch runs followed the power at 0.13 against 0.29 | the pitch's heat comes from the controller's activity within the hour, which the blade angle's hourly mean carries weakly | the hour's change of load and of wind as the pitch's and the hub's sources: 0.25 |
| randomised stator runs forgot twice as fast and drifted out of bounds in a quarter of draws | scaling the terms that set the rate of cooling changes the dynamics | those terms scaled by at most 1.1; the lags' time constants by at most 1.25 |
| one span drove every draw of the pitch out of bounds | the hidden activity was drawn once per system, and an extreme one swamped every model | the activity drawn again with the models when the pitch drifts |

**How far to randomise.** On a grid of widths (time constants, sources' gains, the dynamics'
terms, the noise, the hidden activity: 96 points), a width passes where every kind's median
spread, forgetting and response stay within a factor (1.5, 1.3, 1.33; the response within 0.05
where near nought) of the unrandomised runs' and the real median lies within the systems' tenth
to ninetieth percentiles, on both farms. Twenty points pass; the widest is taken: time constants
×1.25, sources' gains as fitted, dynamics' terms ×1.1, noise ×1.5, hidden activity 1.0. Any
wider spread of the sources' gains carries the cabinets' and the gear oil's spread past the
fleet's. At most 7 % (Kelmarsh) and 14 % (Penmanshiel) of a kind's draws drift and are drawn
again; with no randomisation 0–14 % per kind do.

**Conclusions.**

- Run free, the models keep the real spans' forgetting and response on the six temperatures
  within the tolerances, but for the pitch motors' response on Penmanshiel (0.229 against
  0.305, on the edge).
- The pitch's heat follows the hour's change of load and wind; without it the systems would
  teach a pitch that ignores the power.
- The systems' diversity comes from the turbines' and channels' models, the time constants, the
  noise and the hidden activity, not from rescaled gains.

**Limitations.** The cabinets, the gear oil and the generator bearings miss one statistic each
with no randomisation; they are not among the six. A fitted model drifts on some spans with no
randomisation at all, so redrawing favours the models that stay in bounds; the calibration reads
the systems after that selection.

## 2026-12-03 — measured: the zero-shot forecaster on held-out systems

**Question.** Is there anything for the systems to teach: how far is Chronos-2 zero-shot from
the physics of systems it never read?

**Conditions.** `scripts/synthetic_headroom.py`, 200 held-out physical systems per farm (seed
1000; no fit draws it) on fold 0's spans before 2020, 8 windows each: 47 hours of the 17
temperatures, the six conditions as covariates and known in the forecast hour; Mac, MPS, fp32,
`chronos-forecasting` 2.3.2. The oracle is the model each temperature ran on, an hour ahead;
the pooled model is the kind's grey-box model fitted on the other half of the systems, as the
farm's trees are fitted on other turbines. Each error is scaled by the temperature's spread over
its span; ratios are geometric means over windows. The response is the slope, through nought, of
the forecaster's change between the forecast hour's conditions and the last hour's on the
oracle's.

| Kind | Kelmarsh: / oracle | / pooled | response | Penmanshiel: / oracle | / pooled | response |
|---|---|---|---|---|---|---|
| all | 2.01 | 1.13 | 0.45 | 2.26 | 1.17 | 0.36 |
| stator | 2.60 | **1.71** | 0.55 | 3.81 | **1.23** | 0.50 |
| pitch motors | 2.55 | **1.63** | **0.22** | 2.71 | **1.78** | **0.19** |
| transformer | 4.70 | **3.13** | 0.78 | 5.12 | **1.62** | 0.77 |
| hub | 1.75 | **1.52** | **0.05** | 1.79 | **1.50** | **0.16** |
| main bearings | 2.52 | 0.54 | 0.73 | 2.35 | 0.61 | 0.71 |
| cabinets | 1.78 | 0.96 | 0.44 | 1.66 | 1.08 | 0.45 |

**Conclusions.**

- On the six temperatures the zero-shot forecaster misses 1.2–3.1 times what a model of the
  kind fitted on other systems misses, and follows 5–22 % of the hour's change on the pitch
  motors and the hub, half on the stator.
- This is the shape of its gap on the real turbines: it uses the hour's conditions too little
  where the load drives the temperature. There is something for the systems to teach.
- Where it leads the pooled model (main bearings), it leads the trees on the real turbines too.

**Limitations.** The oracle and the pooled model are of the systems' own family, so they are
favoured on systems drawn from it; the ratios bound how much the forecaster can learn of this
family, not how much it will gain on real turbines.

## 2026-12-04 — measured: what a fine-tuning learns from the systems

**Question.** Does a fit with synthetic systems beside the fleet learn the systems' physics, and
does it learn more of it than a fit on the fleet alone, or one with systems of no physics?

**Conditions.** Mac, MPS, fp32, `chronos-forecasting` 2.3.2, `peft` 0.18.1. Kelmarsh fold 0, the
hours before 2019, LoRA r8, rate 1e-4 constant, batch 128, contexts up to 720 hours, 2,000 steps,
seed 1 (64 minutes a fit). Three arms on the same 99 real series (one digest): `control`, the
fleet alone; `physics`, the real series handed 16 times and 226 physical systems, 1/8 of the
draws; `generic`, the same with systems of random filters of the conditions. Read on the 2019
cells of turbine 1 (9 starts, 598 windows) and with `synthetic_headroom.py` on the physics arm's
own 226 training systems (seed 1) and on 200 held-out ones (seed 1000), 8 windows each; ratios
paired on the same windows, 95 % intervals over starts or systems. A batch of 128 rows holds
about six series of 23 rows, so 2,000 steps draw about 1,500 synthetic windows.

**The three arms** (ratio of window losses):

| Read on | physics / control | generic / control | physics / generic | control / zero-shot |
|---|---|---|---|---|
| real cells, all temperatures | 1.013 [0.994; 1.034] | 1.014 [0.994; 1.036] | — | 0.710 [0.678; 0.742] |
| real cells, transformer | 0.89 [0.77; 1.03] | 0.89 [0.75; 1.05] | — | 0.67 |
| real cells, pitch motors | 1.05 [0.99; 1.12] | 1.04 [0.98; 1.12] | — | 0.62 |
| held-out systems, 47 hours | 0.984 [0.975; 0.993] | 0.982 [0.973; 0.991] | 1.002 [0.997; 1.008] | 0.900 |
| training systems, 47 hours | 0.990 [0.982; 0.999] | 0.988 [0.980; 0.997] | 1.001 [0.997; 1.006] | 0.886 |
| training systems, 384 hours | 0.944 [0.934; 0.954] | 0.957 [0.947; 0.967] | 0.987 [0.981; 0.992] | 0.919 |

**A fit on the systems alone** (the 226 training systems and nothing else; read on them):

| Fit | / control, 47 hours | / control, 384 hours | loss, first → last 100 steps |
|---|---|---|---|
| 1,000 steps | 0.985 [0.975; 0.995] | — | 0.123 → 0.113 |
| 3,500 steps | 0.946 [0.935; 0.958] | 0.896 [0.886; 0.908] | 0.123 → 0.109 |
| 1,000 steps, rate 1e-3 | 1.062 [1.042; 1.081] | 1.184 [1.161; 1.210] | 0.123 → 0.126 |

After 3,500 steps on nothing else, the forecaster still trails, on its own training systems at
384 hours, the kind's grey-box model fitted on other systems by 1.42 on the pitch motors, 1.21 on
the transformer and 1.32 on the hub (zero-shot: 1.75, 2.37, 1.44); on the stator it matches it.

**Conclusions.**

- The mechanics hold: losses fall and stay finite, the real cells gain 0.71–0.72 over zero-shot
  in every arm and none is harmed.
- What the synthetic arms learn is not the physics: the generic arm, whose systems carry none,
  gains as much on the physical systems as the physical arm, on held-out and training systems
  alike; the physics adds 1.3 % on its own training systems at 384 hours and nothing at 47.
- The forecaster learns these systems slowly under this recipe: fitted on them alone for 3,500
  steps, it gains 5 % (47 hours) to 10 % (384 hours) on them over a fit that never read them,
  and a tenfold rate learns less.
- On the real cells no arm moves the gap: physics and generic sit at the control, within 1–3 %.

**Limitations.** One fold, one seed, 2,000 steps against a declared 64,000; the synthetic-only
fits are diagnostics on their own training systems, read once. The systems' noise is drawn up to
1.5 times the fitted one, which bounds what any answer can learn of them; how far that slows the
fit was not varied.

## 2026-12-04 — measured: coherent systems, their fidelity, and a fit that starts from them

**Question.** The systems above were a mosaic: each temperature of a system came from its own
perturbed model, so siblings that move as one in a turbine did not. Once a system is one turbine,
how far are the systems told from the real spans, does a fit learn more from them, and does a fit
that reads them before the real series (the order sim-to-real work uses) do better than one that
mixes them in?

**What the literature leads one to expect.**

| Source | Setting | Finding |
|---|---|---|
| Chronos-2 (2610.41956, App. A.7) | first-stage pretraining from scratch, all of fev-bench (skill, higher is better) | every multivariate series is synthetic and coupled: synthetic only 0.449, real only (univariate) 0.419, without instantaneous coupling 0.449 against 0.469 |
| 2412.17285 | fine-tuning a pretrained forecaster (TTM) on real buildings, then with 900,000 simulated ones beside | error 0.384 → 0.378 (1.6 %) |
| 2610.08118 | full fine-tuning of Chronos-2 on synthetic forced systems | gains on plants inside the synthetic prior, a loss outside it, forgetting elsewhere |
| 2605.06032 | synthetic augmentation of forecasters trained from scratch, many trials | it hurts in two trials of three |

Synthetic series carry a model's covariate skill when it is learned from nothing; added to the
fine-tuning of a model that already has it, gains are small or negative. Two practices carry over:
coherent, coupled channels, and a synthetic share near a tenth (here 1/8).

**What changed.** A physical system is now one turbine: every temperature from that turbine's
models, siblings under one draw of perturbation, innovations correlated as that turbine's
one-hour residuals, and the whole turbine redrawn when a kind drifts out of bounds. The generic
arm couples its channels through a mixing matrix, dense or sparse, instantaneous or lagged, as
Chronos-2's multivariatisers do. The calibration gained a fourth statistic, the correlation of a
temperature's hourly changes with its siblings', and chose the widest widths that pass: time
constants ×1.25, sources and dynamics unchanged, noise ×1.5, hidden activity 0 (before: dynamics
×1.1, hidden activity 1.0). Where the unrandomised models already miss the real median (the
coherence of the bearings and the gear oil, whose models have no heat flow between components,
and a few responses; `data/report/l42/calibration3/choose.py`), only the tolerance to them is
required.

**Conditions.** Mac, MPS, fp32, `chronos-forecasting` 2.3.2, `peft` 0.18.1, the scripts at
`16e4b14d3`. Fidelity: `synthetic_fidelity.py`, fold 0, the hours before 2019, one system on each
real span, weeks as windows, seed 2000. Fits: as in the section above (Kelmarsh fold 0, LoRA r8,
rate 1e-4 constant, batch 128, 2,000 steps, seed 1, 59–68 minutes a fit), read on the 2019 cells of
turbine 1 (9 starts, 598 windows, 10,159 cells) and on 200 held-out systems (8 windows each, 47
hours of context). Two sequential fits: 2,000 steps on the 226 systems alone, merged, then 2,000
on the 99 real series; and its equal-steps control, 2,000 on the real series, merged, then 2,000
more on them. Both real stages, like the control, draw under seed 1, so the second stage reads
the same windows in the same order as the first. The mosaic systems' row is step 2,000 of the
3,500-step fit on those systems alone in the section above. Commands: `data/report/l42/g3b/run.sh`
and `diag.sh`.

**Coherence and fidelity.** The changes of the pitch motors correlate with their siblings' at
0.98 in the real spans and 0.95–0.96 in the coherent systems at the chosen widths (calibration
medians, Kelmarsh and Penmanshiel); in the mosaic systems siblings shared only their conditions.

| | Kelmarsh | Penmanshiel |
|---|---|---|
| correlation score, physical systems (all / within kinds) | 0.076 / 0.065 | 0.083 / 0.072 |
| correlation score, generic systems (all / within kinds) | 0.261 / 0.606 | 0.271 / 0.632 |
| discriminative score, physical / generic | 0.484 / 0.487 | 0.484 / 0.484 |

The correlation score is the mean absolute difference between real and synthetic correlations of
changes (0: alike). The discriminative score is a boosted classifier's accuracy on unseen spans
less a half (0: not told apart; 0.5: told apart every time). Weeks of the physical systems are
still told from real weeks almost every time. The features that tell them apart best, one by
one (`fidelity2/which-features-*.txt`), are correlations between components: on Kelmarsh the
stator with the rear generator bearing (0.71 real, 0.33 synthetic), on Penmanshiel the two
generator bearings (0.78, 0.59) — no heat flows between components in the models; and on
Kelmarsh the rear generator bearing's lag-one autocorrelation of changes (−0.18 real, +0.23
synthetic), a measurement noise of real sensors the models lack.

**The fits on the real cells** (ratio of window losses, 95 % intervals over starts):

| Fit | all temperatures | stator | pitch motors | transformer |
|---|---|---|---|---|
| physics / control | 1.009 [0.983; 1.037] | 1.003 | 1.100 [1.009; 1.211] | 0.885 [0.785; 0.996] |
| generic / control | 1.030 [1.010; 1.048] | 1.004 | 0.995 | 0.935 |
| systems alone / zero-shot | 0.817 [0.804; 0.830] | 0.766 | 0.698 | 0.690 |
| (mosaic systems alone, 2,000 steps / zero-shot) | 0.803 [0.786; 0.823] | 0.846 | 0.757 | 0.738 |
| control / zero-shot | 0.710 [0.678; 0.742] | 0.708 | 0.620 | 0.666 |
| sequential / control | 0.962 [0.947; 0.978] | 0.914 | 0.958 | 0.903 |
| real twice / control | 0.971 [0.957; 0.985] | 0.894 | 1.033 | 0.963 |
| **sequential / real twice** | **0.991 [0.964; 1.016]** | 1.022 | 0.928 [0.864; 0.987] | 0.938 [0.870; 1.040] |

**On the held-out systems** (forecaster / an oracle that knows each system's parameters; trees
pooled over other systems at 1.833 of it):

| zero-shot | control | physics | generic | systems alone | sequential | real twice |
|---|---|---|---|---|---|---|
| 2.055 | 1.817 | 1.786 | 1.814 | 1.800 | 1.778 | 1.856 |

**Conclusions.**

- Coherence was fixed at its source, and the systems now match the real changes' correlations to
  about 0.08. A classifier still tells them apart. The two features it uses (heat flow between
  components, sensor noise) are absent from the physics, not errors in how it is sampled.
- The systems carry real skill. A fit on them alone, never reading a real temperature, reaches
  63 % of the real fit's gain over zero-shot on the real cells. The coherent systems did not
  raise it: against the mosaic ones on the same windows 1.018 [1.001; 1.035] in all, with
  unresolved shifts towards the load-driven temperatures (stator 0.905 [0.817; 1.003],
  transformer 0.935 [0.869; 1.004]); the widths changed with them, so the shift is not
  coherence's alone.
- Mixed in, or read first, they add nothing beyond equal steps on the real series: physical
  systems mixed 1.009 [0.983; 1.037], generic ones mixed 1.030 [1.010; 1.048] (harm), sequential
  against real twice 0.991 [0.964; 1.016]. The sequential fit's 3.8 % over the control is mostly
  the extra 2,000 steps (2.9 %); the rest is within noise.
- The real series already teach what the systems teach. On the held-out systems, a fit on the
  real series alone answers as well (1.817) as one on the systems alone (1.800). The gap left to
  the oracle is a system's parameters, which 47 hours of context do not identify; trees pooled
  over other systems sit at the same place.
- This agrees with fine-tuning in the literature: a small effect whose interval covers both
  2412.17285's gain and no change. It differs from pretraining, where the synthetic series are
  the only source of the skill.

**Limitations.** One farm, fold and seed; 2,000 steps against a declared 64,000. At long runs,
where the real series repeat many times over, synthetic diversity may matter more; that was not
measured. The groups' intervals (pitch motors, transformer in the sequential fit) are
descriptive, read on 9 starts. The physics lacks heat flow between components and sensor noise.
The conditions are the real spans', so the systems widen the parameters, not the regimes.
