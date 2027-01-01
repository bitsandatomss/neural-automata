# Dynamics-guided discovery

3 paired pools, 32 search slots per trained policy, 24 steps per trajectory.
The first-hit column includes 32 training trajectories where applicable. A dash means no hit within budget.
Hits require two clean waves outside the additive and HighLife controls. The same geometry may already be known.

| Policy | Pools hit | First hit by seed | Distinct geometries summed over pools | Total exact calls | Fit s | Inference s | Search s |
|---|---:|---|---:|---:|---:|---:|---:|
| uniform | 0 | -, -, - | 0 | 192 | 0.00 | 0.00 | 1.00 |
| score | 2 | -, 34, 45 | 2 | 192 | 0.04 | 0.14 | 0.95 |
| fixed | 3 | 54, 33, 33 | 3 | 192 | 10.60 | 5.62 | 17.21 |
| adaptive | 3 | 41, 33, 33 | 3 | 192 | 6.95 | 5.34 | 13.26 |
| active | 3 | 49, 33, 33 | 3 | 192 | 6.73 | 5.37 | 13.09 |
| uniform_all | 2 | 62, -, 52 | 2 | 192 | 0.00 | 0.00 | 0.86 |

## Forecasts on separate unseen rules

Last model used for selection, before the last batch of labels. Lower log-population error is better. IoU aggregates live cells across time within each trajectory. Disagreement is an uncalibrated ranking signal.

| Model | Trials | Perfect trajectories | Live IoU | Rollout log MAE | Direct log MAE | Low disagreement IoU | High disagreement IoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 48 | 4 | 0.283 | 1.632 | 1.516 | 0.325 | 0.241 |
| adaptive | 48 | 4 | 0.343 | 1.190 | 1.093 | 0.379 | 0.308 |
| active | 48 | 5 | 0.341 | 1.190 | 1.054 | 0.405 | 0.278 |

## Exhaustive audit and follow-up experiments

Each pool is audited after selection. Only the first representative of each geometry receives intervention tests. The counts below are separate from search costs.

### Seed 11

5 outside-control hits among 174 exact evaluations in 0.64 s. 1 distinct geometries.

- `B16/S3` with `###` at T=2. First displacements [[-2, -2], [-2, 2], [2, -2], [2, 2]]. At 4T there were 4 clean copies. 0/11 connected edits reproduced. 0/6 deletions recovered the exact undamaged state by 2T.

Follow-up used 302 steps in 0.03 s. Held-out checks used 48 trajectories in 0.39 s.

### Seed 29

4 outside-control hits among 174 exact evaluations in 0.73 s. 1 distinct geometries.

- `B1/S47` with `###` at T=2. First displacements [[-2, -2], [-2, 2], [2, -2], [2, 2]]. At 4T there were 4 clean copies. 0/11 connected edits reproduced. 0/6 deletions recovered the exact undamaged state by 2T.

Follow-up used 302 steps in 0.06 s. Held-out checks used 48 trajectories in 0.39 s.

### Seed 47

2 outside-control hits among 173 exact evaluations in 1.04 s. 1 distinct geometries.

- `B157/S8` with `###` at T=2. First displacements [[-2, -2], [-2, 2], [2, -2], [2, 2]]. At 4T there were 4 clean copies. 0/11 connected edits reproduced. 0/6 deletions recovered the exact undamaged state by 2T.

Follow-up used 302 steps in 0.05 s. Held-out checks used 48 trajectories in 0.47 s.
