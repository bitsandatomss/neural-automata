# What does a dynamics model buy us?

[Paired search results](artifacts/discovery_v2/report.md) · [Selection ledger](artifacts/discovery_v2/benchmark.json) · [Damage results](artifacts/discovery_v2/recovery.md) · [Deletion ledger](artifacts/discovery_v2/recovery.json)

## Search protocol

The benchmark freezes candidate pools to separate selection from proposal generation.
Each pool mixes single-bit rule mutations, connected edits of known seeds and sparse
random rules. Seed shapes are canonical under rotations and reflections. The three pools
share controls and mutation neighborhoods. They provide paired exploratory comparisons,
with too little independent evidence for a general advantage.

Each trained arm sees 32 exact trajectories before selection. Search rules are excluded
from this initial set. A further 16 rules per pool are reserved for forecasting and are
absent from both initial training and selection. Each exact trajectory runs for twice
the maximum reproduction period. The known input rule is an 18-bit descriptor. A linear
layer learns conditional output probabilities for local contexts from transitions seen
during training. It has a strong structural prior and can learn an identity mapping.
This is a deliberately simple benchmark for a cheap simulator. A separate nonlinear
head uses the descriptor and starting neighborhood histogram to forecast log(1 + live
population) at every future step directly. Both heads are fitted on bootstrapped
trajectories. Only the local model guides selection.

| Arm | Selection |
|---|---|
| uniform | Same initial data cost and random selection |
| uniform_all | Spend the initial training allowance on more random evaluations instead |
| score | Refit a scalar ridge baseline using the original search features and fitness terms except the parent bonus |
| fixed | Keep the initial ensemble and rank simulated forecasts |
| adaptive | Refit on all queried observations before each batch |
| active | Refit, diversify predicted events and reserve roughly half the batch for high disagreement |

All dynamics arms roll the learned transition probabilities forward with hard thresholding.
They favor previously unseen predicted two-wave geometries outside the observed control
families. Further ranking uses control compatibility, clean splits and population variation.
The active policy uses the largest ensemble standard deviation across predicted visited
local inputs. Its diversity and uncertainty choices change together. The comparison
does not isolate their individual effects. Selection occurs before revealing each batch.
The first-hit count is a sequential position in that batch. Actual spend rounds up to
the batch boundary. Uniform selection with the full allowance is capped at pool size.

The exact validator uses [the original two-wave criterion](ALIFE.md). Displacements at
both waves are normalized under one common rotation or reflection, preserving the period.
This is a coarse behavior descriptor. It can merge different mechanisms. Compatibility
is tested only on visited inputs through the witness. Every candidate is independently
scored in a post-search census. One representative per qualifying geometry undergoes
seed edits, offspring removal, a 4T check and single-cell deletion at mid-cycle.
These interventions audit discoveries and do not train the search model.

The saved runs contain 521 pool evaluations across three seeds. All 11 qualifying
candidates repeat the same four-diagonal-copy behavior previously observed in uniform
specimen 342. Every tested representative failed all 11 connected edits and all six
mid-cycle deletions. **No new robust reproductive mechanism was established.**
The active arm hit all three pools, as did fixed and adaptive ranking. The full-budget
random arm hit two. Complete enumeration was faster than learned selection on this
machine. Timers include cold starts and search diagnostics. Pool design, reporting,
holdout checks and exhaustive audits are outside the search timer. Recorded first-hit
positions include the initial training trajectories. Evaluation uses the last deployed
ensemble, before incorporating the last selected batch.

## Counterfactual recovery

The recovery experiment hides the rule and observes an intact run through 2T.
Only stationary binary outer-totalistic rules with a quiescent background are admitted.
When over six local entries are missing, one fixed random calibration transition is
added. A complete intact trajectory is strong side information. This estimates the
effect of damage to a previously observed system.

For every live cell at each step before T, delete it and ask whether the entire grid
will rejoin the intact trajectory by 2T. Every compatible table makes a prediction.
The fraction agreeing on recovery is a uniform vote over tables. Unanimity certifies
the binary answer conditional on the model class. In case of disagreement, query the
most evenly split deletion, eliminate incompatible tables and repeat within budget.
A second implementation checks all cases and records first reunion times. The JSON
also includes 32 random selection replays using those audit labels.

In the saved four controls the tables were already unanimous on all 380 deletions.
The intervention scheduler therefore received no empirical test of its advantage.
The simulator still executes each hypothesized rule. Zero queries does not mean zero
computation. HighLife recovered in 27 of 280 deletions, all at phases 6 through 9.
The Life block also recovers without replicating. Reunion alone cannot establish a
specialized repair mechanism, inherited function or autonomous evolution.

The fifth run is a post hoc diagnostic. Using NumPy seed 185 and independent fair
rule bits except B0, we screened the T-shaped seed for a nonempty step 8, at most
16 consistent rules and at least four ambiguous deletions. Draw 211 met these
conditions. A single binary observation settled all four questions. This is an
exercise of the query path, excluded from any comparison of policy performance.
