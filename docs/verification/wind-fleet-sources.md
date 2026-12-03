# A fleet of wind turbines: what three open sources hold

The onboarding of a system with no history is to be read on many systems of one design, and wind
turbines are the open data that offers them: farms of identical machines under one weather, and a
benchmark of labelled faults. This note records what the three sources hold, measured from their
files before any reading was built on them, and what the two farms' publications hold.

## 2026-11-20 — measured: two farms are a clean fleet on a ten-minute grid whose latest tables repeat every instant

**Question.** What do the Kelmarsh and Penmanshiel farm data hold, as files: which signals, on
what grid, with what errors, and how far do a farm's turbines move together? What must a reader
and a reading know before they touch them?

**Conditions.**

| | |
|---|---|
| Commit | the one that adds this note |
| Machine | Mac (M1 Pro), CPU |
| Kelmarsh | Zenodo 10.5281/zenodo.16807551, CC BY 4.0: nine yearly archives, 3.69 GB |
| Penmanshiel | Zenodo 10.5281/zenodo.16807304, CC BY 4.0: twenty archives, 7.36 GB |
| Checks | every archive against the publisher's MD5 (`scripts/fetch_corpora.py`) |
| Commands | `scripts/wind_fleet_audit.py farm` per farm, the values on the turbines and years a first publication reads (below); `scripts/regime_coverage_report.py measure --corpus kelmarsh penmanshiel` |

Six turbines and the years 2023 and 2024 are held unread from here on
([preregistration](../preregistration.md), "The fleet of wind turbines"). The tables' structure,
their instants and each signal's coverage were measured on everything; every statistic of a
value on the other fourteen turbines before 2023.

**The two farms.**

| | Kelmarsh | Penmanshiel |
|---|---|---|
| Turbines | 6 Senvion MM92 | 14 Senvion MM82 (no turbine 03) |
| First reading | 21 January to 5 February 2016 | 2 June to 27 July 2016, turbine by turbine |
| Last reading | 31 December 2024 | 31 December 2023 (nine turbines, without January 2023) or 2024 (five) |
| Tables | 54 | 144 |
| Rows, and distinct instants | 28,305,504 and 2,839,104 | 36,912,986 and 5,758,976 |
| Tables that repeat an instant | 12, all of 2023 and 2024 | 46, all of 2023 and 2024 |
| Most rows of one instant | 81 | 92 |
| Instants whose rows disagree | 0 | 0 |
| Readings of the sixty signals | 157,169,305 | 308,715,149 |
| Steps of ten minutes, by turbine | 99.998 % or more | 99.993 % or more |

- A table holds 299 to 372 columns. Up to sixty are the averages of the signals the
  manufacturer's mapping names for both farms; the rest are their minima, maxima and
  deviations, a few averages the mapping does not name, and what the export derives (lost
  production, availability, potential power).
- The tables of 2023 and 2024 are cumulative. A table restarts its period every few hundred rows
  and repeats every instant before, with values in its newest rows alone: on average 41 rows an
  instant at Kelmarsh and 34 at Penmanshiel. Taken together the rows of an instant hold each
  signal once and never two values.
- The signals grow with time. At Kelmarsh 44 of the sixty read in 2016, 14 more from 2017 and
  two from 2018; power and wind begin in January and February 2016, the temperatures on 3 May
  2016 at 09:40 in all six turbines at once. At Penmanshiel 38 read from the start and 22 from
  2018, among them the gear oil and the front and rear bearing temperatures.
- One signal stands under two spellings of its unit (`mm/ss`, then `mm/s2`) and one title is
  cased otherwise in the tables than in the mapping.

**Sampling**, as the coverage report measures every corpus (100 months of a turbine, seed 1,
windows of an hour; median [10th; 90th percentile]):

| Corpus | Co-observed | Gap variation | Rate spread | Tokens / window |
|---|---|---|---|---|
| Kelmarsh | 1.00 [0.95; 1.00] | 0.05 [0.00; 1.56] | 0.00 [0.00; 0.00] | 360 [264; 360] |
| Penmanshiel | 1.00 [0.97; 1.00] | 0.02 [0.00; 1.24] | 0.00 [0.00; 0.00] | 360 [228; 360] |

Both are grids: every signal of a turbine is read at the same instants.

**Values**, on the turbines read, before 2023.

- For 50 of the sixty signals at Kelmarsh and 51 at Penmanshiel the standard deviation is 0.7
  to 3.0 times the robust deviation (1.4826 times the median absolute deviation). The others
  sit at one value most of the time: the three blade angles (17 to 242 times), the energy
  imported (57 to 59) and the reactive energy exported (341 to 8,982), the grid voltage (24 to
  26) and frequency (6 to 14), the power factor (7), the drive train acceleration at Kelmarsh
  (5) and the metal particle count, whose robust deviation is nought. Under a robust score held
  to 100, 15 % of Kelmarsh's blade angle readings lie at the bound.
- The ranges Penmanshiel's mapping states are limits of storage (−275 to 200 °C for every
  temperature), and one is wrong (0 to 360° for a vane that reads −180 to 180°); Kelmarsh's
  states none. They bound nothing.
- A failed sensor writes a sentinel. Readings outside a wide physical range (−50 to 150 °C,
  0 to 60 m/s, −10 to 2,500 RPM; `*-implausible.csv`):

| Signal | Kelmarsh: readings, commonest value, hours touched | Penmanshiel |
|---|---|---|
| Transformer temperature | 6, −273.2 °C, 4 | 122, −273.2 °C, 25 |
| Transformer cell temperature | 6, −273.2 °C, 4 | 122, −273.2 °C, 25 |
| Temperature motor axis 1, 2 and 3 | 3, 2 and 3; 215.0 °C; 2, 1 and 2 | 27, 16 and 3; 215.0 °C; 10, 7 and 1 |
| Ambient temperature (converter) | 1, −113.3 °C, 1 | 2, −104.6 °C, 2 |
| Stator temperature 1 | 0 | 1, 264.0 °C, 1 |
| Wind speed Sensor 2 | 409, −15.0 m/s, 87 | 4,327, −15.0 m/s, 769 |
| Wind speed Sensor 1 | 6, −1.5 m/s, 6 | 1, −1.0 m/s, 1 |
| Generator RPM | 430, −576.6, 170 | 403, −576.0, 298 |

  Of the 167,000 to 559,000 hours a temperature reads on a farm, its sentinels touch at most
  25; twelve of the nineteen temperatures hold none at either farm. Values between a sentinel
  and the ordinary range are ten-minute averages over a sensor that failed part-way. Outside
  these units an energy of 230,667 kWh in ten minutes and a particle count of −13,223 stand at
  Penmanshiel.

**The fleet**, hourly means on the turbines read, before 2023 (`*-hourly.csv`): the correlation
of a signal's change from one hour to the next between two turbines of a farm, median over pairs.

| Signal | Kelmarsh | Penmanshiel |
|---|---|---|
| Wind speed | 0.72 | 0.86 |
| Power | 0.71 | 0.77 |
| Nacelle ambient temperature | 0.97 | 0.94 |
| Transformer temperature | 0.79 | 0.76 |
| Rotor bearing, front and rear bearing temperatures | 0.64 to 0.67 | 0.60 to 0.68 |
| Gear oil temperature | 0.57 | 0.56 |
| Generator bearing temperatures | 0.30 to 0.32 | 0.46 to 0.50 |
| Nacelle temperature | 0.30 | 0.44 |

- The 19 temperatures of a turbine behave as 6.4 independent signals at Kelmarsh (6.2 to 6.6 by
  turbine) and 6.1 at Penmanshiel (6.0 to 6.5): the participation ratio of the correlations of
  their hourly changes (`*-independent.csv`).
- Only the ambient signals carry a day's rhythm: a change correlates with the change a day
  before at 0.29 to 0.67 for the two ambient temperatures and Kelmarsh's transformer cell, and
  below 0.21 for every other temperature. A temperature's level correlates with the hour
  before at 0.88 to 1.00.

**Conclusions.**

1. Kelmarsh and Penmanshiel are a fleet as the readings need one: twenty turbines of one maker
   over up to nine years at real instants on one grid, sixty signals named alike. Their reader
   keeps the averages of those signals and takes the rows of an instant as one reading
   (ADR-0084); read otherwise, the cumulative tables lose nearly every value of 2023 and 2024.
2. A turbine's neighbours carry much of the same hour: wind and power move together at 0.7 to
   0.9, the component temperatures at 0.3 to 0.8. Nineteen temperatures are about six signals,
   which is what a reading's power counts.
3. All of a farm's turbines start within weeks, Kelmarsh's temperatures within the same ten
   minutes: the real first days are one stretch of weather per farm.
4. The values need two decisions before a publication, which ADR-0085 takes. A few hundred
   readings are sentinels of failed sensors with no published bound to remove them by, and nine
   or ten signals of a farm have no robust spread to be scored by.

**Limitations.** The values and the fleet's correlations are read on fourteen of the twenty
turbines, before 2023. The physical ranges are this note's, wide by choice, and no publisher's.
The status logs, which name each turbine's stops, were not read.

## 2026-11-20 — measured: the fault benchmark's excerpts overlap and share real time only in nine groups

**Question.** CARE to Compare offers what the farms lack, turbines with annotated faults. How
are its excerpts laid out, and can they be read as a fleet?

**Conditions.** As above; Zenodo 10.5281/zenodo.15846963 (version 6), CC BY-SA 4.0, one archive
of 5.50 GB checked against the publisher's MD5; `scripts/wind_fleet_audit.py care`, which
reads every excerpt's stamps and wind speed and no other sensor (`care-excerpts.csv`,
`care-groups.csv`, `care-sensors.csv`).

95 excerpts of 36 turbines on three farms, each a year of training followed by the window a
detector is scored on.

| | Farm A | Farm B | Farm C |
|---|---|---|---|
| Excerpts, turbines | 22, 5 | 15, 9 | 58, 22 |
| With an annotated fault, without | 12, 10 | 6, 9 | 27, 31 |
| Sensors, of them temperatures | 54, 25 | 63, 25 | 238, 77 |
| Training, days | 350 to 363 | 361 to 365 | 353 to 365 |
| Scored window, days | 8 to 34 | 9 to 98 | 4 to 73 |
| Fault's annotated lead-up, days | 7 to 32 (median 7) | 20 to 61 | 2 to 66 (median 15) |
| Groups sharing real time, by size | 20, 2 | 10, 4, 1 | 26, 16, 15, 1 |
| Pairs of one turbine with the same rows, with other rows at equal stamps | 30, 8 | 6, 0 | 40, 24 |

- The publisher shifted every excerpt by whole years to begin in 2022. Excerpts of different
  turbines share real time where their wind speeds at equal stamps correlate above 0.7: within
  the groups found they do at 0.89 or more, between them at 0.55 at most.
- Two excerpts of one turbine either hold the same rows, so the scored window of one can lie
  inside the training year of the other, or hold another year's rows under the same stamps.
- The version read counts 45 excerpts with a fault and 50 without; its README still says 44 and
  51. The "86, 257 and 957 features" of its description count five descriptive columns and the
  statistics; the sensors are 54, 63 and 238.

**Conclusions.**

1. The benchmark is no fleet as published: its excerpts overlap, share time in nine groups that
   nothing marks, and each ends in its own scored window. A neighbour can be read only inside a
   group found from the data.
2. It is read from its files for a detection reading, its excerpts split by turbine so that no
   scored window lies in another excerpt's training year, and it joins no corpus as it is.
3. Its faults are slow: an annotated lead-up of two days to two months, a week or more at each
   farm's median.

**Limitations.** Shared time is inferred from wind alone, at a threshold the gap between 0.55
and 0.89 leaves free. No sensor but the wind speed was read, so nothing here says what a
detector finds.

## 2026-11-21 — measured: the two publications hold the audit's readings less the ones it listed as a failed sensor's

**Question.** Published as decided (ADR-0085), does each farm hold what the audit counted on the
turbines and years it reads, and does it remove the readings the audit listed and no others?

**Conditions.** Commit `c9a47a0f`, the reader at `7f643708`; Mac (M1 Pro), CPU; 2026-11-20 to 21.
Per farm, the turbines not held unread and the months before 2023:

    uv run --env-file .env.r2 python -m emblema.entrypoints.cli.publish_corpus --corpus kelmarsh \
        --subset 1 --subset 3 --subset 4 --subset 5 --exclude-units <the months of 2023 and 2024> \
        --window 1 --stride 1 --normalisation robust --robust-bound 100 \
        --cleaning corpora/cleaning/wind_farms.toml --vocabulary-from <the publication before> \
        --hold-out <the months of 2020 to 2022>

Kelmarsh continues the vocabulary of the raw ESA counterparts' publication (`f5f675bb…`),
Penmanshiel that of Kelmarsh. The counts below are read from the manifests.

| | Kelmarsh | Penmanshiel |
|---|---|---|
| Manifest | `95596b21…` | `451ab8f5…` |
| Turbines | 4 | 10 |
| Months of a turbine: fitted on, held out | 191, 144 | 426, 360 |
| Windows of an hour | 242,582 | 565,407 |
| Tokens | 79,658,907 | 180,052,542 |
| Readings the audit counted there | 79,659,773 | 180,057,566 |
| Readings removed, channels they lie in | 866, 9 | 5,024, 10 |
| Block | 1.36 GB | 3.08 GB |
| Time to publish | 10 min | 22 min |

**Conclusions.**

1. Each publication holds exactly the audit's readings less those it removed (79,659,773 − 866
   and 180,057,566 − 5,024), so the reader and the audit's own count agree on every turbine and
   year published.
2. The readings removed are the audit's inventory, channel by channel: at Penmanshiel 122 each
   of the two transformer temperatures, 27, 16 and 3 of the three axis motors', 4,327 of the
   second anemometer, 403 of the generator's speed. Nothing was clipped.
3. All sixty channels have statistics from the fitting side, 2016 to 2019, under the robust
   score held to 100.

**Limitations.** A check of counts, not of values: no reading has yet read these publications.
The stray readings between a range's edge and the ordinary values stay (ADR-0085).

## 2026-12-01 — measured: a third farm's archives hold every turbine in one file a month on a clean ten-minute grid, and sixteen temperatures its publisher does not describe

**Question.** What do the archives of the Hill of Towie wind farm hold, as files: which tables
and columns, on what grid, with what repeats, and do the columns match what the publisher
describes? What must be fixed before any value is read?

**Conditions.**

| | |
|---|---|
| Commit | the one that adds this section |
| Machine | Mac (M1 Pro), CPU; 25 seconds on four processes |
| Source | Zenodo 10.5281/zenodo.22662930, version 2.1.0, CC BY 4.0, published by RES on behalf of TRIG: eleven yearly archives of the ten-minute tables, 15.30 GB, and seven files that describe them. The record's high-rate logs, lidar files and computed shutdown durations were not fetched |
| Checks | every file against the publisher's MD5 (`scripts/fetch_corpora.py hill_of_towie`) |
| Command | `scripts/hill_of_towie_hours.py structure --root data/raw/hill_of_towie --out DIR` |
| What was read | every file's name and size and its header; in the three tables a reading takes a signal from, every row's stamp and station, and every other cell only as a text that is there or not. No value was parsed, of any turbine or year |

The turbines and years held unread are declared next, before any value is read
([preregistration](../preregistration.md), "The fleet of wind turbines").

**The archives.**

| | |
|---|---|
| Turbines | 21 Siemens SWT-2.3-VS-82, stations 2304510 to 2304530 |
| Stamps | 1 January 2016 00:00 to 1 May 2026 00:00 UTC, each the end of its ten minutes |
| Files | 1,612: thirteen tables a month over 124 months, 66.1 GB unpacked |
| Tables read | the temperatures (14.0 GB, 154 columns over the years), the turbine's (16.3 GB, 100) and the grid's (8.2 GB, 52) |
| Rows of each table read | 11,246,258, 11,246,815 and 11,246,812 |
| Turbine-months held | 2,602 of 2,604: none of T20 in April 2021 or of T06 in February 2022 |
| Rows that repeat an instant within a file | 0 |
| Stamps off the ten-minute grid | 0 |
| Share of the farm's ten-minute grid held, a row counted where its ten minutes start | 98.55 % |

- A file holds the rows of every turbine, told apart by their station, so no turbine has a file
  of its own.
- A file's first row is stamped at the month's first midnight (2,592 of the 2,602
  turbine-months; the other ten start later in the month). Its ten minutes lie in the month
  before, and the same instant ends the file before. A January file thus holds one row a
  turbine of the year before, which that year's December file holds too: taken by the start of
  its ten minutes, every row of a year lies in that year's files. The first file's first row
  starts in 2015.
- Three months hold less than 90 % of the grid on the whole farm: August 2022 (78 %), September
  2022 (86 %) and September 2025 (56 %). Of the 2,602 turbine-months held, 72 are under 90 %,
  26 of them in 2022.
- The record's description lists three interventions: a blade retrofit on T13 in September
  2021 and on the other twenty turbines between July 2022 and May 2023, a tuning campaign on
  nine turbines from March to August 2024, and a yaw-control campaign switched on and off every
  50 minutes from January to April 2026.

**The temperature table's averages**, against the publisher's description of the fields.

| | Averages | |
|---|---:|---|
| Described, held in every month | 15 | ambient; three generator windings; two generator bearings; gear oil; four gearbox bearings; hub; pitch hydraulic oil; main bearing; nacelle |
| Not described, held in every month | 16 | `TraOilTF`, `TraRooTF`, `ConvWTmp`, `ReacUTmp`, `ReacVTmp`, `ReacWTmp`, `GFilB1Tm`, `GFilB2Tm`, `GFilB3Tm`, `BrkTmpGn`, `A1ExtTmp`, `A3LefTmp`, `A3RigTmp`, `A9IntTmp`, `A21IntTm`, `DeltaTmp` |
| Not described, held from April 2022 | 3 | `GenAvgTm`, `InvUpTmp`, `TrafoTMa` |
| Not described, held from January to July 2016 only | 4 | `IO1IntTm`, `IO2IntTm`, `IO3IntTm`, `NMMBrdTm` |
| Described, held in no file | 12 | `Gen2U1Tm`, `Gen2V1Tm`, `Gen2W1Tm`, `GenBeITm`, `GenBeOTm`, `GenCoTmA`, `GenCoTmB`, `TrafL1Tm`, `TrafL2Tm`, `TrafL3Tm`, `TrafOilT`, `TraRoomT` |

- Each of the 31 averages held in every month holds a text in 99.98 % or more of its rows on
  every turbine over the years and in every year over the farm; the lowest turbine-year holds
  99.86 %.
- The wind speed of the active sensor, the active power, the main shaft's speed and blade A's
  pitch are held in every month, in 99.99 % of all rows; the lowest turbine-year holds 99.37 %.
- Neither the publisher's companion code nor its question board names any of the sixteen. Their
  meaning was asked there
  ([discussion 134](https://github.com/resgroup/hill-of-towie-open-source-analysis/discussions/134)).

**Conclusions.**

1. The archives are a fleet on one clean grid: 21 turbines over ten years, no instant repeated
   within a file and no stamp off the grid. A reading takes a row's hour from the start of its
   ten minutes.
2. Every turbine shares its files with the others, so a turbine held unread is dropped by its
   station as a table is read; a year is held unread by its files.
3. The publisher's description and the files differ: twelve described temperatures are in no
   file, and sixteen undescribed ones are in every file. Read by the description alone, the
   farm would lose its transformer, its converter and its reactors.
4. The temperatures read are therefore every average of the table held in every month of the
   years read but the ambient one: thirty, fourteen described and sixteen named by the table
   alone, told apart wherever a result is given.
5. Five operating signals are held throughout. The farm has one outside temperature where the
   other two farms have two, and no pitch motor.

**Limitations.** Structure only: whether a column holds a reading, a constant or a failed
sensor's sentinel is not seen until values are read. What the sixteen undescribed averages
measure is read from their names. A cell counts as held when it is neither empty nor a word for
a missing value. A gap in the grid is not told apart from a stop.

## 2026-12-01 — measured: the third farm's thirty temperatures all vary and behave as five signals, and after an early blade retrofit one turbine's generator reads a degree and a half low

**Question.** Do the thirty temperatures read of Hill of Towie hold real readings, the sixteen
its publisher does not describe among them? What do the physical ranges and the robust score do
to them, how do a farm's turbines move together, and does a blade retrofit change a temperature
its operating conditions explain?

**Conditions.**

| | |
|---|---|
| Commit | the one that adds this section |
| Machine | Mac (M1 Pro), CPU; 22 seconds on four processes, then 4 seconds |
| Read | the eleven turbines not held unread, every ten minutes that start before 2023 (held unread declared at `fb30a2c1`, [preregistration](../preregistration.md)); 252 files, a row of a turbine held unread dropped by its station while still text |
| Commands | `scripts/hill_of_towie_hours.py hours --root data/raw/hill_of_towie --out DIR`, then `scripts/hill_of_towie_fleet.py --hourly DIR --out DIR` |
| Scores | as the other farms' publications: a reading outside its unit's range removed, then the robust score held to 100, its deviation floored at a twentieth of the standard one, fitted on the readings before 2020 |
| Recount | by another path, kept with the run's files (pandas, no stream): two temperatures' fitted count, median, deviations and mean agree to twelve digits, and one turbine's 1,488 hourly means of December 2019 and January 2020 in three channels to the stored precision |

**What was read.** Each of the 35 channels holds 3,988,066 to 3,988,069 readings, and a turbine
59,292 to 60,860 hours of the 61,368.

| | Readings removed, above their unit's range | Readings at the score's bound |
|---|---:|---:|
| The four gearbox bearings | 1,733 to 1,749 each (0.04 %) | 0 |
| `DeltaTmp` | 2,400 (0.06 %) | 0 |
| Ten other temperatures | 1 to 17 each | 0 |
| Fifteen temperatures and the ambient one | 0 | 0, but the converter's water: 23,091 (0.58 %) |
| Wind speed, shaft speed | 0 | 0 |
| Active power (no range) | — | 0 |
| Blade A's pitch (no range) | — | 161,785 (4.06 %) |

- No reading lies below −50 °C. Readings far from a channel's usual values but inside the range
  stay, as on the other farms: the ambient temperature down to −30 °C, the reactors down to
  −38 °C, the grid filter to −44 °C, two channels at −50 °C exactly.
- Every temperature varies on every turbine read: the least an hourly score spreads on one is
  0.59 of a deviation (`fleet.csv`). The medians of the sixteen undescribed ones fit what
  their names suggest: 48 °C and 34 °C for `TraOilTF` and `TraRooTF`, 30 °C for
  `ConvWTmp`, 39 to 40 °C for the three `Reac`, 30 to 36 °C for the three `GFil`, 16 to 29 °C
  for the five `A…`, 27 °C for `BrkTmpGn`, 30 °C for `DeltaTmp`.
- The converter's water is held near 30 °C, so its robust deviation lies under the floor and
  its score reaches the bound 19 °C from the median. The blade's pitch rests near −1°, and its
  score reaches the bound at 67°; the readings there run to 98°, where a blade stands when it
  is turned out of the wind.

**The fleet**, on hourly means.

| | |
|---|---|
| Signals a turbine's 31 temperatures behave as | 4.96 to 5.33 (the other farms' 19: 6.0 to 6.6) |
| Hourly change against the same temperature of another turbine, median over pairs | 0.53 over the thirty (0.02 to 0.75); the ambient one 0.80 |
| Temperatures whose hourly change follows the turbine's power at 0.5 or more | 11: the three windings and the three reactors (0.75), the two high-speed bearings (0.68, 0.74), `BrkTmpGn` and the gear oil (0.52), one intermediate bearing (0.50) |
| Temperatures that do not follow it (under 0.1 either way) | 9: hub, pitch hydraulic oil, nacelle, `TraOilTF`, `TraRooTF`, `ConvWTmp`, `A3LefTmp`, `A3RigTmp`, `A21IntTm` |

**The early retrofit.** T13's blades were retrofitted in September 2021, the other turbines'
from July 2022. Per turbine and temperature, a line of the hour's five conditions was fitted on
October 2020 to August 2021 and its residual averaged over October 2021 to June 2022, in scores.

| | |
|---|---|
| Temperatures on which T13's shift lies inside the other ten turbines' range | 30 of 30 |
| The same without T06, the turbine that moved most | 24 of 30. T13 is the lowest of the ten on the three windings (−0.07 of a deviation, about −1.4 °C, where the nine lie between −0.01 and 0.03), on the generator's `GenBeGTm` bearing (−1.0 °C), on `TraRooTF` (−0.6 °C) and on `TraOilTF`, level where the nine rose |
| T13's shift less the others' median | negative on 23 of 30 temperatures; −0.03 in the median and 0.06 in the median of its sizes; largest 1.56, on `A21IntTm`, where the others range from −0.40 to 1.97 |
| Shifts within 0.2 of a deviation, over all 330 turbine-temperatures (`shifts.csv`) | 270 (82 %); within 0.5: 306 (93 %) |
| The turbine that moved most | T06, none of whose rows of February 2022 exist: −6.2 on the converter's water, −3.6 on the pitch hydraulic oil, −2.1 on the main bearing; 0.43 in the median of its sizes, where the other ten lie between 0.02 and 0.10 |

**Conclusions.**

1. All thirty temperatures hold varying readings on every turbine read, and the sixteen the
   publisher does not describe read as temperatures of the components their names suggest.
2. The physical range removes 0.04 % of the gearbox bearings' readings, 0.06 % of `DeltaTmp`'s
   and next to nothing elsewhere. The floor on the robust deviation (ADR-0086) is at work on
   two channels, the converter's water and the blade's pitch.
3. A turbine's 31 temperatures behave as five signals where the other farms' 19 behave as six,
   so they are more alike. Eleven of the thirty follow the power from hour to hour; the
   transformer's oil and room and the hub do not.
4. After its early retrofit one turbine's generator reads about 1.4 °C under what its
   conditions gave before, lower than on any of nine turbines not retrofitted then, and 23 of
   its 30 temperatures lie under the others' median. The shift is small, 0.07 of a deviation,
   and a turbine back from a month without rows moved several times as far.

**Limitations.** Eleven turbines of 21, before 2023. The retrofit is one turbine's, read by a
line of five conditions fitted on eleven months and read on the nine after, so its shift may be
the turbine's own and not the retrofit's. What the sixteen undescribed averages measure is
still read from their names and medians. A channel's statistics are pooled over the turbines,
so a turbine's own level enters its score.


## 2026-12-03 — measured: the publisher describes the sixteen temperatures as measured ones, and a turbine's record can stand still for a day and a half

**Question.** The sixteen temperatures the description leaves out were read from their names.
What does the publisher say they measure? And a reading met an hour that an answer repeating
the turbine's last hour hits exactly: how often does a record stand still?

**Conditions.**

| | |
|---|---|
| Descriptions | the publisher's reply of 2026-12-03 in [discussion 134](https://github.com/resgroup/hill-of-towie-open-source-analysis/discussions/134), from the manufacturer's latest documentation |
| Standing hours | the hourly means of the section above (eleven turbines, before 2023): a stretch is a run of hours in a row that hold the same mean on each of the 35 channels, and every hour of it counts. The two other farms' hourly means are read the same way |
| Machine | Mac (M1 Pro), CPU; seconds. The count is a few lines kept with the run's files |

**The publisher's descriptions**, all in °C.

| Averages | Described as |
|---|---|
| `TraOilTF`, `TraRooTF` | transformer oil and transformer room, filtered |
| `ConvWTmp` | inverter coolant, in the tower |
| `ReacUTmp`, `ReacVTmp`, `ReacWTmp` | main reactor, phases U, V and W |
| `GFilB1Tm`, `GFilB2Tm`, `GFilB3Tm` | grid filter B1 to B3 |
| `BrkTmpGn` | brake, generator side |
| `A1ExtTmp` | A1, external |
| `A3LefTmp`, `A3RigTmp`, `A9IntTmp`, `A21IntTm` | A3 internal, left and right; A9 and A21 internal |
| `DeltaTmp` | delta modules, in the tower |
| `GenAvgTm`, `InvUpTmp`, `TrafoTMa` (from April 2022) | the generator's average segment; the converter's outlet; transformer, input a |
| `IO1IntTm`, `IO2IntTm`, `IO3IntTm`, `NMMBrdTm` (2016 only) | inside input-output modules 1 to 3; the grid module's board |

- The twelve described temperatures held in no file belong to other configurations of the
  turbine: the manufacturer's documentation is not specific to the type on the site.
- The manufacturer adds fields with software updates, and the description missed the newer
  ones. The publisher will correct it in the record's next version.

**Records standing still.**

| Turbine | From (UTC) | Hours alike on every channel |
|---|---|---:|
| T05 | 2020-05-24 20:00 | 36 |
| T05 | 2021-08-04 23:00 | 8 |
| T13 | 2016-08-29 09:00 | 3 |
| T19 | 2016-09-01 10:00 | 2 |

- 49 of 665,328 turbine-hours. Each of them holds its six ten-minute readings on every
  channel, wind and power among them: the files hold the same values hour after hour, they
  are not empty.
- No hour of Kelmarsh's or Penmanshiel's 807,989 turbine-hours repeats the one before.
- One hour of the first stretch is among the windows of the
  [reading of the farm as a new one](forecaster-adaptation.md), which leaves it out of the
  comparisons with the bar and counts it.

**Conclusions.**

1. All sixteen are measured temperatures, so nothing leaves the thirty read. Fifteen are of
   the components their names suggested. `DeltaTmp`, whose name gave nothing, is a temperature
   in the tower, as the inverter's coolant is, not a difference between sensors.
2. The description and the files differ because the description lists another configuration's
   fields and misses those a software update added, not because the files lack columns.
3. A record can stand still on every channel for up to a day and a half. The audit of values
   did not see it: it reads each channel's range and spread over years. An answer that repeats
   a turbine's last hour meets no error there, so a reading of this farm needs a rule for such
   hours, stated before the years held unread are read.

**Limitations.** The descriptions are the manufacturer's one line each: where the cabinets
stand and what a delta module is are not said. An hour counts as standing only when every
channel repeats, so one sensor that holds its value is not counted. Eleven turbines of 21,
before 2023.
