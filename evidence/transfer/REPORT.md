# Does a useful change survive a different background?

Positive margins favor the edited lineage. Numbers are mean extra occupied sites at tick 320 with paired bootstrap intervals over world seeds. Each comparison averages both starting orientations.

| Program | Food | vs parent | vs founder | Edit alone vs founder | Interaction |
|---|---|---:|---:|---:|---:|
| HAFRWTF | normal | +28.00 [+27.53, +28.47] | -8.78 [-9.25, -8.28] | -48.41 [-49.00, -47.72] | +73.12 [+72.12, +74.09] |
| HAFRWTF | shortage | +19.56 [+17.66, +21.53] | -14.81 [-16.59, -13.31] | -44.91 [-46.81, -42.97] | +67.00 [+63.94, +70.19] |
| HAHRWTF | normal | +27.44 [+27.03, +27.84] | -9.12 [-9.59, -8.69] | -48.53 [-49.22, -47.72] | +72.91 [+71.91, +73.88] |
| HAHRWTF | shortage | +14.88 [+13.72, +16.00] | -19.00 [-21.13, -16.94] | -44.94 [-46.53, -43.22] | +62.84 [+60.28, +65.38] |

## Forecast errors across eight checkpoints

Mean absolute error in sites. The model and tie forecast use no new observations. Other baselines use matched parent or single-edit trajectories.

| Program | Food | Learned | Additive | Parent alone | Tie |
|---|---|---:|---:|---:|---:|
| HAFRWTF | normal | 2.87 | 28.61 | 9.90 | 4.14 |
| HAFRWTF | shortage | 2.65 | 20.72 | 6.17 | 5.34 |
| HAHRWTF | normal | 4.68 | 28.55 | 9.80 | 4.25 |
| HAHRWTF | shortage | 1.86 | 19.64 | 4.68 | 6.95 |

Training used 315 archived pairs. Testing used 448 worlds of 320 ticks. Fit and inference took 1.25 s. Exact tests took 7.14 s.

Interaction is the double edit’s margin against the founder minus the two single-edit margins against the same founder. The direct parent duel is a separate outcome. The two variants were selected for prior success. Intervals reflect environment variation only.