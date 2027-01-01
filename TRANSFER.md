# Does a useful change survive a different background?

[Interactive explorer](evidence/transfer/index.html) · [Estimates](evidence/transfer/REPORT.md) · [Machine-readable evidence](evidence/transfer/trials.json)

## Experimental design

The [shared habitat](ECOLOGY.md) produced two programs that consistently beat their
immediate parent. We selected both positive cases before testing in new environments.
The units of replication are 16 paired seeds (41000 through 41015), with all comparisons
sharing the same site-level random streams. Only two variants from one lineage were tested.

| Background | Original | Position 3 becomes F | Position 3 becomes H |
|---|---|---|---|
| Founder | HATRWJF | HAFRWJF | HAHRWJF |
| Parent | HATRWTF | HAFRWTF | HAHRWTF |

The first mutation replaces a loop instruction at position 6 with a turn.
The second replaces the turn at position 3 with release or harvest. Only the parent
background retains a turn after the second change. Other effects of these instructions
remain possible. The experiment does not isolate turning from loop timing.

Each 8×8 world starts with two individuals per competitor. Swapping starting positions
and averaging the focal lineage's occupancy margin cancels the fixed placement advantage.
Mutations are disabled. Each environment includes normal renewal and a temporary 75%
reduction at ticks 100–199. Each condition runs seven matchups twice. The parent
competes with the founder, each variant competes with both, and each transplanted edit
competes with the founder. We measure occupancy every 40 ticks through tick 320.
Confidence intervals resample paired seeds 5,000 times. They are descriptive and
unadjusted for multiple comparisons.

## What the surrogate knows

A bootstrap ensemble of 12 multi-output ridge regressions uses the original habitat
features to predict eight checkpoints in each condition. Training uses the first 40
candidates per original ecology trial, excluding all six focal programs as initial
candidates. The founder still appears as the opponent. Mutation was enabled in those
archived runs and placements were fixed. Training uses no data from the new duels.
The held-out tests change the starting programs, placement protocol and mutation regime.
The model predicts competition against the founder only. Its output does not establish
a causal mechanism or forecast the direct parent matchup.

The additive baseline sums two observed single-edit margins. Margins are bounded
and competitive interactions can saturate, so this sum can exceed physical limits.
Compare also against the tie and parent baselines. The recorded compute excludes
the cost of generating the archived training data. No end-to-end speedup is claimed.

## Reproduce and inspect

Run the command in the [README](README.md) from the repository root. Use a fresh output
directory to preserve the saved run. The model writes forecasts before starting the
test simulations. The manifest identifies the input archive by SHA-256 and lists
the output checksums. Exact trajectories should replay given the same Python random
implementation. Timing fields and numerical library differences can change file hashes.
The saved ecology archive is required. To rebuild it, use the eight seeds in ECOLOGY.md.
