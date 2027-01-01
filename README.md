# Emblema

[![CI](https://github.com/lstasiak/emblema/actions/workflows/ci.yml/badge.svg)](https://github.com/lstasiak/emblema/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/lstasiak/emblema/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/lstasiak/emblema/blob/python-coverage-comment-action-data/htmlcov/index.html)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![Architecture: import-linter](https://img.shields.io/badge/architecture-import--linter-blue)](https://import-linter.readthedocs.io/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Emblema is a research platform for label-efficient learning on heterogeneous sensor streams.
One transformer that takes any set of channels is pretrained without labels on corpora that
differ in channel count and sampling, then adapted to small labelled tasks on intensive-care
stays, jet engines and satellite telemetry, against tuned classical baselines and published
models. The platform measures, with paired intervals, whether and when pretraining pays off,
and serves whichever candidate a finished comparison measured.

## The name

In a Roman mosaic the *emblema* is the central panel. It was laid in a workshop from the finest
tesserae, then carried to the site and set into a floor of coarser tiles. The pretrained core
here is made once, over many corpora, and carried into new arrangements of sensors. Each
measurement is a *tessera*: a self-contained token of channel, time and value.

![A mosaic emblema with Pegasus inside a guilloche border, second century AD, Archaeological Museum of Córdoba](docs/images/emblema.jpg)

*Emblema with Pegasus, second century AD, Archaeological Museum of Córdoba. Photograph by
[Carole Raddato](https://commons.wikimedia.org/wiki/File:Mosaic_emblema_with_Pegasus,_the_immortal_winged_horse_which_sprang_forth_from_the_neck_of_Medusa_when_she_was_beheaded_by_the_hero_Perseus,_2nd_century_AD,_Archaeological_Museum_of_C%C3%B3rdoba,_Spain_(24783223879).jpg),
[CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/), via Wikimedia Commons; scaled down.*

## How it works

**The problem.** A jet engine reports 21 sensors every cycle; an intensive-care patient has a
heart rate every few minutes and a blood test twice a day; a satellite sends telemetry in bursts.
Most time-series models expect fixed channels on a regular clock, so each dataset is resampled,
filled in and given a model of its own, trained on its own labels, the expensive part.

**The idea.** Train one model on many unlabelled sensor datasets first, then adapt it to a new
task with a few labels, as pretrained language models do for text.

**Measurements as a bag of tokens.** Each measurement becomes one token: which sensor, its value
scaled per sensor, when it was taken, and how long since that sensor's previous reading. A
window is the set of its tokens: three sensors or thirty, read every second or twice a day, with
nothing interpolated.

![Sensor readings of an intensive-care stay and a turbofan engine, and the same windows as sets of tokens](docs/images/token-view.png)

*Real data tokenised by this repository's code: 48 hours of an intensive-care stay (heart rate
read 189 times, glucose 5) and 50 cycles of a turbofan engine, every sensor every cycle; on the
right, the same kind of input for each.*

**One encoder for any sensor set.** A transformer reads the set in any order. Each sensor has a
learned identity vector, so a new sensor needs only a new vector, learned from a little data.

**Learning without labels.** In pretraining, parts of each window are hidden (whole sensors,
stretches of time, single readings) and the model predicts them; it counts as learning only
where it beats a simple method for the same gap, such as interpolation.

**Adapting to a task.** The encoder is frozen under a small output layer, adjusted through a few
extra weights (LoRA), fully fine-tuned, or trained from scratch as the control, each at several
label budgets.

**Keeping the comparison honest.**

- **Rules first.** The comparisons, the improvement that counts and what is reported if the
  answer is no are committed before the runs they judge
  ([`docs/preregistration.md`](docs/preregistration.md)).
- **Units, not windows.** Intervals run over engines or patients, not overlapping windows.
- **Strong baselines.** Gradient-boosted trees, frequency features and MiniRocket compete in the
  same grid, tuned by the same declared procedure as the networks.
- **A positive control.** A generated dataset with known structure checks that the pipeline
  finds it.

## Status

Preliminary, on validation data but for one reading of wind turbines held unread; each task's
test data is used once, at the end.

**The research question: does pretraining without labels pay off at few labels?**

- On one task, by a small margin. On death in hospital (PhysioNet 2012), fine-tuning the
  pretrained encoder gains 0.016 in area over the same network from scratch at 20 and 50
  labelled stays, real and small by the registered rule but below the 0.02 the claim asks for
  (0.010 at 50 with both arms at the default learning rate), and nothing at 200; read beside, it
  leads gradient-boosted trees by 0.03 to 0.04 at 20 and 50 stays and is level at 200. On
  turbofan remaining life (NASA C-MAPSS) nothing beats training from scratch, and the registered
  comparison, full fine-tuning at 200 windows, is 10.5 % worse.
- Ruled out: more pretraining data (up to about 10⁹ values), a five times larger model,
  continuing on the task's own domain, the adaptation recipe and six variants of the pretext.

**The product: one backbone for irregular, multichannel sensor streams.**

- On intensive-care stays a small network over channel-by-time cells is ahead of
  gradient-boosted trees at 50 stays, level at 200 and 0.008 behind tuned trees on all stays; a
  published network (STraTS) reads 0.827 on the same stays, ours from scratch 0.818.
- A new sensor set joins without labels: fitting only the channel rows brings the pretext to
  within 0.006 of a backbone that read the corpus, and lifts a task by 0.031 at 4,000 patients,
  none at 500 stays.
- On satellite telemetry the best detector without labels, now in the package, is each channel's
  departure from its own recent hours: 32 of 61 events beyond chance at 1 % false alarms on the
  first mission, about 10 fewer than trees taught the events; no pretext tried does better.
- A published forecaster (Chronos-2) zero-shot halves the best classical error on one mission's
  later years, where our pretrained forecaster does not carry, is level on the other, and trails
  the farm's trees on a new wind turbine. Fine-tuned and read once on turbines and years held
  unread, it leads those trees on a new turbine of a farm it was tuned on (mean error 12 to
  17 % lower in degrees) and its zero-shot form on a farm it never read.
- On wind turbines' labelled faults the departures rank them at an area of 0.73 and a
  model of normal behaviour at 0.66 to 0.69 without a failed sensor's readings, neither
  confirmed; the share of an event out of normal operation ranks them at 0.80 with no model.

Numbers, intervals and limitations: [`docs/findings.md`](docs/findings.md).

![Validation error of the network arms and classical baselines by labelled windows](docs/verification/figures/label-efficiency-curve.png)

*Remaining-life error on C-MAPSS FD001 by labelled windows, lower is better; bottom, each
pretrained arm against training from scratch, 95 % interval.*

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```sh
uv sync --all-extras
uv run pytest                    # unit, domain and application tests
uv run lint-imports              # architecture contracts
```

### Local stack

Postgres, Garage, MLflow, RabbitMQ and the API run in Docker:

```sh
cp env.example .env
docker compose up -d --wait      # builds the images and migrates the database
bash scripts/smoke.sh
uv run pytest -m integration     # adapter contracts against the stack
```

The API listens on `http://127.0.0.1:8000` (`/docs`, `/health`, `/metrics`).

The merge gate is the same suite inside the image:

```sh
docker compose run --rm tests pytest -o addopts="-ra --strict-markers" --cov
```

On macOS the XGBoost fits run apart from torch:
`uv run pytest --without-torch tests/evaluation/adapters/xgboost`.

### Workflow

**Data.** Download and publish a corpus as a block of windows beside a manifest:

```sh
uv run scripts/fetch_corpora.py
uv run python -m emblema.entrypoints.cli.publish_corpus --corpus cmapss --window 50 --stride 5
```

**Pretraining.** Order a run, run it on any machine with a GPU, accept the result against the
order ([ADR-0024](docs/adr/0024-handing-a-run-to-another-machine.md)):

```sh
uv run python -m emblema.entrypoints.cli.pretrain order \
    --experiment experiments/<file>.toml --corpus <manifest key> <checksum> --run <name>
uv run python -m emblema.entrypoints.cli.pretrain run --order <key> <checksum>
uv run python -m emblema.entrypoints.cli.pretrain accept --result <key> <checksum> \
    --track http://127.0.0.1:5000
```

**Evaluation.** A campaign is declared from a file under `campaigns/`; its cells run on the
workers or from an order in the artifact store:

```sh
uv run python -m emblema.entrypoints.cli.campaign define-task --corpus <key> <checksum> --task turbofan-fd001
uv run python -m emblema.entrypoints.cli.campaign define --file campaigns/baselines-fd001.toml --task <task id>

# either through the queue
docker compose --profile workers up -d worker-ml worker-general
uv run python -m emblema.entrypoints.cli.campaign advance --campaign <id>

# or from an order, run anywhere and accepted back
uv run python -m emblema.entrypoints.cli.campaign order --campaign <id> --pool ml [--budget 200]
uv run python -m emblema.entrypoints.cli.campaign_run --order <key> <checksum>
uv run python -m emblema.entrypoints.cli.campaign accept --result <key> <checksum>
```

**Serving.** Only an artifact a finished campaign kept can be promoted, by checksum
([ADR-0037](docs/adr/0037-promoting-what-a-campaign-kept.md)); it answers over HTTP with raw
readings by channel name ([ADR-0042](docs/adr/0042-the-prediction-service.md)):

```sh
uv run python -m emblema.entrypoints.cli.serving promote --checksum <checksum>
curl -s -X POST http://127.0.0.1:8000/served-models/<model id>/predictions \
  -H 'Content-Type: application/json' \
  -d '{"windows": [{"start": 1, "length": 50,
                    "observations": [{"channel": "T24", "time": 1, "value": 641.8}]}]}'
```

## Documentation

| Where | What |
| --- | --- |
| [`docs/findings.md`](docs/findings.md) | Results, setup and limitations on one page |
| [`docs/preregistration.md`](docs/preregistration.md) | Rules and configuration in force, with a register of every change |
| [`docs/adr/`](docs/adr/README.md) | Architecture decision records |
| [`docs/verification/`](docs/verification/README.md) | Dated measurement notes: the lab notebook |
