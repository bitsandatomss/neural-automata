# Replication lab

[Interactive archive](artifacts/alife/index.html) · [Search log](artifacts/alife/evolution.json) · [Edit and removal tests](artifacts/alife/edits.json)

## What counts as reproduction?

An individual is a single eight-connected seed with at least three live cells. Rules are
Life-like B/S tables with no birth at zero neighbours. A dead border wider than the full
time horizon prevents boundary effects. The independent NumPy/SciPy simulator is tested against
the project's PyTorch implementation. The browser recomputes the selected trajectory and
checks its population against the saved series at every step.

For some T from 1 through the period limit, both T and 2T must contain at least two exact
translations of the seed. Every live cell must belong to a copy, copies must be separated by
a dead moat, and none may occupy the original displacement. The maximum Chebyshev displacement
must increase at 2T. Translation preserves orientation. Greedy tiling is exact here because
the first remaining live cell must be the first cell of some translated copy.

This strict test misses reproducing systems that rotate, leave debris, retain the parent,
or require external resources. It establishes a finite pattern-copying event. It does not
demonstrate self-construction, an internal genome, or unlimited reproduction.

For selected specimens the lab also checks for clean copies at 4T, removes one first-wave
copy at a time and counts second-wave targets missing at least one expected cell. Interactions
can complicate ancestry. Displacement vectors and disrupted targets are in the edit file.
Every translation-distinct connected one-cell insertion or deletion that retains at least three
cells is tested under the original rule. Viability permits a different period.

## Evolution and selection

The [MAP-Elites approach](https://arxiv.org/abs/1504.04909) motivates an archive of strong
individuals in different behavioral niches. Each run starts with the known
[HighLife replicator](https://ics.uci.edu/~eppstein/ca/replicators/b36s23.html), an additive
copying control, a Life glider and two additional starts. Each proposal flips one non-B0 rule
bit or edits one seed cell. Parents come from occupied niches. Duplicate rule and pattern
pairs are excluded within each arm. Rotations and reflections count separately.

Replicating niches use compatibility family, period, copy count and seed population. Other
niches use survival, seed population, log peak population and first clean split time. Scores
reward two waves, a clean split, survival, population variation and viable fixed-rule edits.
The guided arm refits a ridge model each generation using rule bits, shape statistics and rule
distances. It ranks proposals for half the slots and samples the rest uniformly. The uniform
arm samples its full batch. Only exact evaluations enter either archive. Proposal pools
diverge as the arms evolve. Candidate budgets match, actual simulation steps differ.

The search checkpoints every completed generation. Resume reuses the saved seed, batch and
period limit. Each generation draws from its own deterministic seed. A resumed search can
extend the archive until the mutation frontier runs short. The search is an experiment in
continued novelty. Evidence for open-ended evolution would require longer experiments,
independent seeds and stronger measures of complexity and ecological change, as discussed
in [MODES](https://pubmed.ncbi.nlm.nih.gov/30933626/).

## Results from seed 42

The saved run used 50 generations of 16 evaluations per arm and T up to 16. Counts exclude
five founders per arm. The exact step counts exclude founder runs and follow-up experiments.

| Measure | Guided | Uniform |
|---|---:|---:|
| Evaluated candidates | 800 | 800 |
| Simulation steps | 21,013 | 21,380 |
| Two-wave witnesses | 244 | 42 |
| Compatible with additive controls | 243 | 39 |
| Compatible with HighLife | 1 | 0 |
| Outside both control groups | 0 | 3 |
| Viable fixed-rule parent and mutant pairs | 225 | 35 |
| Occupied niches including failures and founders | 159 | 156 |

Compatibility means every visited local input agrees with a control over the measured
trajectory. It does not require full rule equality. The three other witnesses are all
horizontal three-cell lines under B1/S, B1/S8 and B14/S. They have the same observed
copying geometry. Uniform specimen 342 makes four diagonal copies at step 2, four farther
out at step 4 and four at step 8. These are candidate observations, with no claim of
historical novelty. The guided arm favored easy copying and missed this behavior.

## Serial passage

A verified first-wave daughter is eligible for one transfer. Sample daughters without
replacement up to the chamber capacity. Each transferred copy independently receives a
connected one-cell edit with the specified probability. Each chamber then starts alone.
Rules stay fixed. The experimental apparatus performs isolation, selection and mutation.
The stored ancestry records the source individual and displacement for every transfer.
The exact test is cached per shape within a run. Cycles count transfers, not CA time.

At 25% mutation, 24 chambers and 30 cycles, guided specimen 712 produced 175 distinct viable
shapes over all cycles. The longest surviving edit chain at cycle 30 contained 11 edits.
The original HighLife seed and uniform specimen 342 each retained only one viable shape.
All four zero-mutation controls retained a single shape. Additive copying transmits many
shapes easily. This result does not establish increasing functional complexity.

Reproduce the search in a fresh directory and compare a specimen with its control.

```powershell
python -m neural_automata.cli evolve --out artifacts/reproduction --generations 50 --batch 16 --horizon 16 --seed 42
python -m neural_automata.cli passage --out artifacts/reproduction --population uniform --specimen 342 --mutation 0
python -m neural_automata.cli passage --out artifacts/reproduction --population uniform --specimen 342 --mutation 0.25
```

The other saved passage trials use guided IDs 0, 1 and 712. The report updates after each
experiment. Search IDs refer to the population that generated them.
