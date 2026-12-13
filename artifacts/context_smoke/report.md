# Neural Automata â€” Predictability-Aware Surrogate Science

## Atlas

- Rules evaluated: 128
- Teacher-forced accuracy: 0.991
- Free-running cell accuracy: 0.983
- Rollout completion: 0.662

### Best rules

| rule | final cell accuracy | completion | entropy |
|---|---:|---:|---:|
| rule 0 | 1.000 | 1.000 | 0.033 |
| rule 1 | 1.000 | 1.000 | 0.999 |
| rule 2 | 1.000 | 1.000 | 0.137 |
| rule 3 | 1.000 | 1.000 | 1.000 |
| rule 5 | 1.000 | 1.000 | 1.000 |
| rule 7 | 1.000 | 1.000 | 1.000 |
| rule 8 | 1.000 | 1.000 | 0.036 |
| rule 10 | 1.000 | 1.000 | 0.165 |

## Adaptive fidelity

- Hybrid at â‰¤50% exact cost: cost 26.640, completion 0.875, cell accuracy 0.999
- Pure surrogate completion: 0.625
- Exact completion: 1.000
- Uncertainty/error Spearman: 0.769

## Discovery

- Fitness: entropy
- Precision@4: 0.750 (random 0.177)
- Surrogate/exact Spearman: 0.985
- Exact validations: 4 of 25

## Limitations

Finite toroidal grids; heuristic Wolfram classes; one architecture and budget; abstract oracle cost; a surrogate cannot certify exact automaton behaviour.
