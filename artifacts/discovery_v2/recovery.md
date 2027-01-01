# Recovery after a single deletion

The final rule is a deliberately selected uncertainty stress test. It is excluded from the four reference controls.

A case recovers when the entire grid rejoins the intact trajectory by 2T. Coordinates are relative to the seed’s top left. The validation column counts all deletions, including queried cases.

Observation counts include one random calibration step for systems with over six unobserved entries after watching the intact run.

| Rule | Observed steps | Possible rules | Initially unresolved | Queries | Still unresolved | Recovered in validation |
|---|---:|---:|---:|---:|---:|---:|
| B36/S23 | 24 | 4 | 0 | 0 | 0 | 27/280 |
| B1357/S1357 | 8 | 4 | 0 | 0 | 0 | 0/75 |
| B1/S | 5 | 2 | 0 | 0 | 0 | 0/9 |
| B3/S23 | 9 | 2 | 0 | 0 | 0 | 16/16 |
| B267/S235678 | 8 | 8 | 4 | 1 | 0 | 6/41 |

## B36/S23 with `..###/.#..#/#...#/#..#./###..`

Prediction and queries took 1.664 s, including 0 exact intervention steps. The exhaustive audit took 1.096 s and 4741 exact steps.

| Deletion step | Live cells | Exact recoveries | Initially uncertain |
|---|---:|---:|---:|
| 0 | 12 | 0 | 0 |
| 1 | 20 | 0 | 0 |
| 2 | 17 | 0 | 0 |
| 3 | 30 | 0 | 0 |
| 4 | 20 | 0 | 0 |
| 5 | 28 | 0 | 0 |
| 6 | 34 | 2 | 0 |
| 7 | 38 | 12 | 0 |
| 8 | 26 | 8 | 0 |
| 9 | 17 | 5 | 0 |
| 10 | 16 | 0 | 0 |
| 11 | 22 | 0 | 0 |

## B1357/S1357 with `##/#.`

Prediction and queries took 0.033 s, including 0 exact intervention steps. The exhaustive audit took 0.069 s and 424 exact steps.

| Deletion step | Live cells | Exact recoveries | Initially uncertain |
|---|---:|---:|---:|
| 0 | 3 | 0 | 0 |
| 1 | 8 | 0 | 0 |
| 2 | 24 | 0 | 0 |
| 3 | 40 | 0 | 0 |

## B1/S with `###`

Prediction and queries took 0.005 s, including 0 exact intervention steps. The exhaustive audit took 0.005 s and 30 exact steps.

| Deletion step | Live cells | Exact recoveries | Initially uncertain |
|---|---:|---:|---:|
| 0 | 3 | 0 | 0 |
| 1 | 6 | 0 | 0 |

## B3/S23 with `##/##`

Prediction and queries took 0.007 s, including 0 exact intervention steps. The exhaustive audit took 0.003 s and 16 exact steps.

| Deletion step | Live cells | Exact recoveries | Initially uncertain |
|---|---:|---:|---:|
| 0 | 4 | 4 | 0 |
| 1 | 4 | 4 | 0 |
| 2 | 4 | 4 | 0 |
| 3 | 4 | 4 | 0 |

## B267/S235678 with `###/.#.`

Prediction and queries took 0.045 s, including 1 exact intervention steps. The exhaustive audit took 0.037 s and 216 exact steps.

| Deletion step | Live cells | Exact recoveries | Initially uncertain |
|---|---:|---:|---:|
| 0 | 4 | 0 | 0 |
| 1 | 6 | 0 | 0 |
| 2 | 11 | 0 | 0 |
| 3 | 20 | 6 | 4 |