# What can the observations establish?

The study evaluates a saved context CNN on distinct test rules, excluding rules used for training
or validation. Each rule receives the same number of randomly sampled mixed starts. Starts may
repeat, especially for structured patterns. A seed controls sampling, random query times and
the intervention. Device-specific random streams can differ.

## Experimental protocol

1. Observe a short trajectory. Each sample has an independent table with eight entries for
   elementary automata or eighteen for Life-like rules. Record every local input and its successor.
   Conflicting labels invalidate the stationary deterministic assumption.
2. Branch from the last frame. In one branch flip one uniformly chosen cell. Keep the table from
   before the intervention. The CNN sees the altered last frame without an intervention marker.
   Both branches use the same random query schedule.
3. Roll the forecast forward autonomously. The pure CNN ignores the table. Lookup predicts zero
   on unknown keys. Constrained uses the CNN there and enforces known outputs everywhere else.
   Active adds a simulator query on encountering an unknown key, subject to the per-trial cap.
   Random queries at distinct uniformly sampled time steps with the same cap. Both update their
   tables only from queried transitions. A query advances the current estimate by one step.
   A query after a mistaken guess can learn a useful transition but cannot restore the true past.
4. Score against a separate exact rollout. Completion requires every future grid to match.
   Prefix counts correct steps before the first wrong grid. Density MAE averages absolute
   differences in live fraction over future frames. A certificate requires every output along
   the path to match an observed transition or a fresh oracle response. By induction from the
   known initial state these paths are exact under the assumed rule family. This argument
   breaks under noise, hidden state or rule changes. Predicted labels never enter the table.

Active queries each reveal at least one new entry. With enough budget, at most the number of
initially missing entries suffices for any horizon. This is a strong structural prior. A complete
table effectively implements the simulator. The CNN can only contribute on unresolved entries.
Comparing lookup, constrained and neural separates these effects.

## Reading the data

- `trials.csv` joins on rule, trial and scenario across policies. Flip is a zero-based row-major
  cell index or −1. Known counts distinct observed entries. Queries and inferences count sample
  transitions, even when executed in batches.
- `study.json` includes configuration, paired outcomes, per-policy timings and the ECA catalogue.
  Bootstrap intervals resample rule means with replacement 2,000 times. They describe variation
  across sampled rules conditional on this checkpoint and starts. They omit retraining variability.
- Context generation is shared across both scenarios. Scoring consumes one full reference per
  branch, shared by all policies. The exact timer measures that reference. Policy timers include
  scheduling and table updates, with GPU synchronization at timing boundaries on CUDA.
  Cold starts, order and batching affect these measurements. Report generation, training and
  metric calculation are excluded. Query counts alone cannot establish a wall-clock speedup.

## Exhaustive coarse dynamics

For width b in {2, 3}, enumerate every nonconstant binary block map up to output inversion
by fixing P(0)=0. This gives 7 and 127 maps respectively. For every one of the 2^(3b) input
words, evolve the microscopic rule b times, dropping the unsupported edges each step. Project
the central block. Compare that bit with applying a single coarse ECA rule to the three projected
input blocks. Choose each coarse output by majority, breaking ties toward zero. Zero mismatches
prove local commutation for every aligned grid tiled by whole blocks, hence also for repeated
coarse steps. This preserves the projected observable only. Constant coarse outputs can be
uninformative. Approximate errors weight input words uniformly and give no rollout guarantee.

## Research connections

- [Guo and Liu](https://arxiv.org/abs/2609.39604) motivate strict sequence scoring and retrieval
  of earlier neighborhood outcomes. This experiment uses explicit deterministic evidence.
- [AutomataGPT](https://arxiv.org/abs/2506.17333) distinguishes inference of hidden rules from
  future-state prediction. Table coverage measures partial identification directly.
- [Disselhoff and Wand, ICML 2026](https://proceedings.mlr.press/v306/disselhoff26a.html)
  investigate interaction degree and learnability. The existing atlas computes one-step Fourier
  features. The new protocol controls for missing rule evidence, a separate source of errors.
  It does not reproduce their multi-step complexity experiments.
- [Israeli and Goldenfeld](https://arxiv.org/abs/nlin/0508033) provide the block-projection
  construction behind the exhaustive catalogue. Failure at these widths leaves larger blocks
  and other representations open.

## Results from the medium ECA checkpoint

The [saved run](artifacts/study/index.html) used seed 42, 51 held-out rules, 12 starts each,
four observed frames and 24 future steps. Each column below covers 612 rollouts.

| Policy | Unchanged completion | One-cell flip completion |
|---|---:|---:|
| CNN | 52.45% | 7.03% |
| Lookup | 95.59% | 80.88% |
| Constrained CNN | 93.30% | 80.88% |
| Random, two queries | 93.95% | 82.35% |
| Active, one query maximum | 99.18% | 96.41% |
| Active, two queries maximum | 100% | 100% |

The last policy certified every trial using a mean of 0.080 extra calls on unchanged starts
and 0.325 after a flip. It never needed the CNN. This is evidence for explicit identification
on this small deterministic family. It gives no guarantee that a two-query cap suffices on
other starts. Across both branches on CUDA the policy took 4.17 seconds versus 2.24 seconds
for direct simulation, excluding shared setup. The exhaustive catalogue found an exact
projection for 151 rules, including 97 with at least one nonconstant coarse output rule.
