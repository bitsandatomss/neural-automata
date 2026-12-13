# Neural Automata — Predictability-Aware Surrogate Science

## Atlas

- Rules evaluated: 16
- Teacher-forced accuracy: 0.685
- Free-running cell accuracy: 0.695
- Rollout completion: 0.031

### Best rules

| rule | final cell accuracy | completion | entropy |
|---|---:|---:|---:|
| rule 140 | 0.984 | 0.500 | 0.111 |
| rule 245 | 0.984 | 0.000 | 0.616 |
| rule 13 | 0.964 | 0.000 | 0.986 |
| rule 47 | 0.958 | 0.000 | 0.987 |
| rule 81 | 0.953 | 0.000 | 0.987 |
| rule 225 | 0.953 | 0.000 | 0.665 |
| rule 80 | 0.922 | 0.000 | 0.123 |
| rule 105 | 0.917 | 0.000 | 0.987 |

## Adaptive fidelity

- Hybrid at ≤50% exact cost: cost 0.080, completion 0.000, cell accuracy 0.490
- Pure surrogate completion: 0.000
- Exact completion: 1.000
- Uncertainty/error Spearman: n/a

## Discovery

- Fitness: entropy
- Precision@2: 0.500 (random 0.693)
- Surrogate/exact Spearman: 0.500
- Exact validations: 2 of 3

## Limitations

Finite toroidal grids; heuristic Wolfram classes; one architecture and budget; abstract oracle cost; a surrogate cannot certify exact automaton behaviour.
