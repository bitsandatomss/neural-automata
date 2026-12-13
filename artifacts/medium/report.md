# Neural Automata â€” Predictability-Aware Surrogate Science

## Atlas

- Rules evaluated: 256
- Teacher-forced accuracy: 1.000
- Free-running cell accuracy: 1.000
- Rollout completion: 0.999

### Best rules

| rule | final cell accuracy | completion | entropy |
|---|---:|---:|---:|
| rule 0 | 1.000 | 1.000 | 0.051 |
| rule 1 | 1.000 | 1.000 | 0.990 |
| rule 2 | 1.000 | 1.000 | 0.248 |
| rule 3 | 1.000 | 1.000 | 0.995 |
| rule 4 | 1.000 | 1.000 | 0.258 |
| rule 5 | 1.000 | 1.000 | 0.995 |
| rule 7 | 1.000 | 1.000 | 0.998 |
| rule 8 | 1.000 | 1.000 | 0.058 |

## Adaptive fidelity

- Hybrid at â‰¤50% exact cost: cost 6.800, completion 1.000, cell accuracy 1.000
- Pure surrogate completion: 1.000
- Exact completion: 1.000
- Uncertainty/error Spearman: n/a

## Discovery

- Fitness: entropy
- Precision@8: 1.000 (random 0.164)
- Surrogate/exact Spearman: 1.000
- Exact validations: 8 of 51

## Limitations

Finite toroidal grids; heuristic Wolfram classes; one architecture and budget; abstract oracle cost; a surrogate cannot certify exact automaton behaviour.
