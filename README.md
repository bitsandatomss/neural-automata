# Neural Automata

**Can a learned model predict which changes help a reproducing machine, and when the same change will fail?**

[Latest experiment](evidence/transfer/REPORT.md) · [Offline explorer](evidence/transfer/index.html) · [Protocol](TRANSFER.md) · [Evidence manifest](evidence/transfer/manifest.json)

Two inherited programs beat their parent but lost to their founder in matched
competitions. We tested both edits in 448 digital worlds and compared the
trajectories with forecasts made before the tests. Download the HTML explorer
and open it locally to inspect individual worlds.

```powershell
python -m neural_automata.cli transfer --source artifacts/ecology/ecology.json --out artifacts/my_transfer --worlds 16
```

## Research programme

This project asks a scientific question rather than only building a predictor:

> Which cellular-automaton dynamics are learnable, at what level of abstraction, for how long, and with
> what evidence?

It trains neural surrogates on exact automaton trajectories, measures where they succeed and fail, uses
ensemble disagreement to decide when to spend an exact oracle step, and tests whether the surrogate is
useful for searching unseen rule space.

The exact automaton is always the reference. A surrogate is evidence about learnability, not a proof of
exact behaviour.

## Shared digital habitat

[Open the interactive habitat](artifacts/ecology/index.html) to inspect reproduction,
competition, ancestry, intervention forecasts and parent–offspring competitions.
Read the [ecology protocol](ECOLOGY.md) for assumptions and results.

```powershell
python -m neural_automata.cli ecology --out artifacts/my_ecology --steps 800 --seeds 11 29 47 61 83 101 127 149
```

## Dynamics-guided discovery and intervention experiments

The [paired benchmark](artifacts/discovery_v2/report.md) compares learned rollouts,
direct population forecasting, adaptive selection, scalar ranking and uniform search.
The [recovery study](artifacts/discovery_v2/recovery.md) tests deletion predictions with
hidden rules. See [experimental design and limits](DISCOVERY.md).

```powershell
python -m neural_automata.cli benchmark --out artifacts/new_study --seeds 11 29 47 --budget 32 --batch 8 --horizon 12
python -m neural_automata.cli recovery --out artifacts/new_study --budget 4
```

## Artificial life and evolutionary discovery

[Open the replication lab](artifacts/alife/index.html) to replay exact trajectories, inspect
search ancestry, compare guided and uniform selection, and review offspring experiments.
See [the protocol and results](ALIFE.md) for the reproduction criterion and limitations.

```powershell
python -m neural_automata.cli evolve --out artifacts/my_lab --generations 50 --batch 16
python -m neural_automata.cli passage --out artifacts/my_lab --specimen 1 --cycles 30 --mutation 0.25
python -m neural_automata.cli evolve --out artifacts/my_lab --resume --generations 10
```

## Budgeted identification study

Run a paired intervention experiment with an existing context checkpoint.

```powershell
python -m neural_automata.cli study --run-dir artifacts/context_medium --out artifacts/study --repeats 12 --steps 24 --budgets 1 2 4 --seed 42
```

Open [the offline report](artifacts/study/index.html). Compare policies, switch between unchanged
and perturbed states, inspect ECA forecasts, and explore the exact block laws for all 256 rules.
The same command supports Life-like context runs with tables and trial exports. See the
[experimental protocol](STUDY.md) for assumptions, references and interpretation.

## Two modes

### Context-conditioned inference (default)

The model receives only a short observed trajectory and must infer the hidden local rule before
forecasting. This is the harder and more scientifically meaningful setting.

- Input: `context` consecutive frames.
- Output: the next frame.
- Rollout: predicted frames are fed back as context.
- Evaluation: the first context frames are observed; all later frames are predicted.

### Rule-conditioned learning (ablation)

The model receives the explicit rule description as extra planes and, in the current architecture, as a
FiLM modulation. This isolates dynamics learning from rule inference.

Rule-conditioned ECA learning is almost trivial at the scales used here. The context mode exists because
the rule-conditioned benchmark saturates.

## What is implemented

- Exact 1D elementary cellular automata and 2D Life-like automata on finite toroidal grids.
- Batched, vectorised CA rollouts.
- Residual CNN surrogate with circular padding.
- Rule-conditioned FiLM mode and context-conditioned mode using the same backbone.
- Multi-step training with soft unrolling, validation-based model selection, and ensembles.
- Predictability atlas over a rule pool:
  - teacher-forced accuracy;
  - free-running cell and grid accuracy;
  - rollout completion and predictability horizon;
  - density, activity, entropy, LZ complexity, and damage spreading;
  - Fourier/Walsh sensitivity metrics and empirical Wolfram-class proxy;
  - Spearman correlations between complexity predictors and learnability targets.
- Adaptive-fidelity scheduling:
  - pure surrogate baseline;
  - exact baseline;
  - ensemble-uncertainty threshold policy;
  - random and periodic oracle policies;
  - abstract cost accounting and uncertainty/error diagnostics.
- Surrogate-guided rule discovery:
  - rank unseen rules by predicted macro-fitness;
  - audit the proposed top-k against exhaustive exact scores;
  - compare against random top-k selection.
- HTML and Markdown reports with embedded plots and machine-readable artifacts.

## Install

Python 3.11 or newer is required. The current environment was tested with Python 3.13, PyTorch 2.7.1,
CUDA 11.8, NumPy 2.3.5, SciPy 1.15.3, and Matplotlib 3.10.8.

```powershell
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
```

For a CUDA build of PyTorch, install the appropriate wheel from the PyTorch index first, then install the
remaining requirements.

## Quickstart

```powershell
python -m neural_automata.cli doctor
python -m neural_automata.cli demo --fast --mode context --out artifacts/context_smoke
python -m neural_automata.cli demo --mode context --out artifacts/context_demo
```

Open `artifacts/context_demo/report.html` for the report. The same run directory contains
`atlas.json`, `atlas.csv`, `hybrid.json`, `discovery.json`, `summary.json`, checkpoints, and plots.

A medium context-conditioned ECA run:

```powershell
python -m neural_automata.cli demo `
  --mode context `
  --ca eca `
  --length 128 `
  --rules-limit 256 `
  --train-steps 1500 `
  --eval-steps 24 `
  --eval-batch 12 `
  --ensemble 2 `
  --ensemble-steps 600 `
  --hybrid-batch 24 `
  --hybrid-steps 20 `
  --discovery-steps 20 `
  --discovery-ic 24 `
  --discovery-top-k 8 `
  --out artifacts/context_medium
```

The original rule-conditioned ablation:

```powershell
python -m neural_automata.cli demo --config configs/rule_eca.json
```

The context configuration used for the medium run is in `configs/context_eca.json`:

```powershell
python -m neural_automata.cli demo --config configs/context_eca.json
```

## Commands

```text
neural-automata doctor
neural-automata evolve [--out RUN] [--generations N] [--resume]
neural-automata passage --out RUN --specimen ID [--population guided|uniform]
neural-automata demo [options]
neural-automata train [options]
neural-automata study --run-dir RUN [--steps 24 --repeats 4 --budgets 1 2 4]
neural-automata atlas --run-dir RUN
neural-automata hybrid --run-dir RUN
neural-automata discover --run-dir RUN
neural-automata report --run-dir RUN
```

Useful options:

- `--mode {context,rule}`: choose the surrogate setting.
- `--context N`: number of observed frames in context mode.
- `--ca {eca,life}`: choose the automaton.
- `--fast`: use smaller defaults for a quick end-to-end run.
- `--device`: for example `cuda`, `cpu`, or `cuda:0`.
- `--no-plots`, `--no-checkpoints`: disable optional outputs.

Subcommands reload the configuration and split from an existing run directory. They do not retrain the
main model unless needed.

## Results

The following numbers come from the checked-in `artifacts/` runs on a single machine. They are
illustrative, not universal benchmarks.

### Medium ECA: context-conditioned rule inference

Run: 256 rules, length 128, 1500 training steps, 24 evaluation steps, 12 evaluation initial conditions,
2-model ensemble trained for 600 steps each, hybrid batch 24 with 20 steps, discovery on 51 held-out rules.

| Quantity | Result |
|---|---:|
| Teacher-forced accuracy, all rules | 0.976 |
| Free-running mean cell accuracy | 0.940 |
| Rollout completion | 0.584 |
| Mean predictability horizon | 16.35 of 24 steps |
| Hybrid completion at 10.2% of modeled observation cost | 0.750 |
| Pure surrogate completion | 0.667 |
| Exact completion | 1.000 |
| Ensemble uncertainty/error Spearman | 0.655 |
| Discovery precision@8 | 1.000 |
| Random top-8 precision | 0.164 |
| Surrogate/exact discovery Spearman | 0.975 |

The important observation is that context conditioning removes the saturation seen in rule-conditioned
mode. Mean cell accuracy is high, but exact-grid completion is only 58%, and the hybrid scheduler recovers
some of that gap when a live source supplies selected true frames. The legacy hybrid computes the
full truth in the background. Its modeled observation cost cannot establish simulator savings.

### Medium ECA: rule-conditioned ablation

Rule-conditioned mode reaches effectively perfect metrics: teacher-forced accuracy 1.000, free-running
cell accuracy 1.000, and rollout completion 0.999. That result is useful as a sanity check and as an
ablation, but it is not evidence that the hard problem is solved.

## How the pipeline works

1. Build an exact automaton and a rule pool.
2. Split rules into train/validation/test. The main model sees only training rules.
3. Sample exact trajectories with random or structured initial conditions.
4. Train the surrogate with multi-step unrolling.
5. Evaluate every rule in the atlas on held-out initial conditions.
6. Train an ensemble on training rules and evaluate adaptive oracle scheduling on test rules.
7. Rank held-out rules with the surrogate. The benchmark scores all candidates exactly to audit
   the hypothetical top-k validation strategy.
8. Write JSON/CSV artifacts, plots, and an HTML/Markdown report.

## Repository layout

```text
neural_automata/
  ca/                 exact automata and observables
  models/             surrogate, ensembles, training, checkpoints
  analysis/           complexity, dynamics, metrics, atlas, hybrid, discovery, plots, report
  context.py          context-conditioned training, evaluation, hybrid, and discovery
  config.py           run configuration
  demo.py             orchestration
  cli.py              command line interface
tests/                unit and end-to-end tests
scripts/              convenience launchers
configs/              example run configurations
artifacts/            generated runs and reports
```

## Tests

```powershell
python -m pytest -q
```

The suite covers exact CA behaviour, observables, surrogate training, checkpoint round-trips, atlas and
discovery smoke tests, context rollout and metrics, all-exact hybrid behaviour, and tiny end-to-end runs
in both modes.

## Scientific caveats

- Finite toroidal grids are approximations of the infinite-grid systems that Wolfram classes describe.
- Wolfram classes are reported from a small known table plus a behavioural heuristic. They are not a proof.
- One architecture and one training budget cannot establish universal learnability limits.
- Context inference can be easy for some ECA rules because random initial conditions expose many local
  neighbourhood transitions. The atlas is designed to show where it is not easy.
- The hybrid cost model is abstract. Exact cellular automata are cheap; the scheduling policy matters when
  the scientific oracle is expensive.
- Discovery uses a proxy fitness. It is not a claim to have discovered self-replication or open-ended
  evolution.
- A surrogate cannot certify the exact behaviour of a fully specified automaton. The exact automaton
  remains the reference.

## License

Apache License 2.0. See [LICENSE](LICENSE).
