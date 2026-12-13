# Neural Automata â€” Predictability-Aware Surrogate Science

## Atlas

- Rules evaluated: 256
- Teacher-forced accuracy: 0.976
- Free-running cell accuracy: 0.940
- Rollout completion: 0.584

### Best rules

| rule | final cell accuracy | completion | entropy |
|---|---:|---:|---:|
| rule 0 | 1.000 | 1.000 | 0.046 |
| rule 1 | 1.000 | 1.000 | 0.991 |
| rule 2 | 1.000 | 1.000 | 0.246 |
| rule 4 | 1.000 | 1.000 | 0.256 |
| rule 5 | 1.000 | 1.000 | 0.996 |
| rule 8 | 1.000 | 1.000 | 0.053 |
| rule 10 | 1.000 | 1.000 | 0.327 |
| rule 12 | 1.000 | 0.917 | 0.332 |

## Adaptive fidelity

- Hybrid at â‰¤50% exact cost: cost 48.800, completion 0.750, cell accuracy 0.969
- Pure surrogate completion: 0.667
- Exact completion: 1.000
- Uncertainty/error Spearman: 0.655

## Discovery

- Fitness: entropy
- Precision@8: 1.000 (random 0.164)
- Surrogate/exact Spearman: 0.975
- Exact validations: 8 of 51

## Limitations

Finite toroidal grids; heuristic Wolfram classes; one architecture and budget; abstract oracle cost; a surrogate cannot certify exact automaton behaviour.
