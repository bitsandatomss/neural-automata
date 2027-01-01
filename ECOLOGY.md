# Shared digital habitat

[Replay the eight-seed study](artifacts/ecology/index.html) or inspect the [full data](artifacts/ecology/ecology.json).

## Where reproduction happens

Four programs begin on a periodic grid. At each tick a seeded random permutation of
sites determines update order. Resource renewal, write errors and replacement symbols
use a fixed stream per tick and site, shared across intervention conditions. Newborns
wait until the next tick. No offspring are isolated, sampled or restarted by a search
algorithm during a habitat run.

Each living program spends one energy unit per tick. Harvesting consumes one local
resource for seven energy units. Sites start with three units and hold up to five.
Renewal probability is 0.19. A shortage quarters this probability during ticks 100–199.
Death at zero energy or age 165 frees the site and any unfinished reservation.

The founder tape HATRWJF harvests, reserves a neighbor, turns, reads an instruction,
writes it to a buffer, loops while incomplete and releases the completed child.
X waits. Reads address the next unwritten position. Each write has a 1.8% chance
of substituting one of the other seven instructions. The tape length stays fixed
within a lineage. Programs inherit the parent's current orientation. The interpreter
supplies a new execution context and 22 energy units at release, costing the parent
five units. This is an abstract resource model without energy conservation.

The interpreter, founder, copying primitives and error distribution are engineered.
Reproduction requires executing the program. The interpreter itself is supplied.
These experiments cannot establish universal construction or unbounded evolution.

## What survived verification

Across eight 12×12 baseline runs, 3,418 births occurred in 800 ticks per run.
Disabling writes eliminated all births. Disabling mutation yielded 3,598 births and
one tape type per run. A temporary shortage yielded 3,226 births. Depth records the
deepest ancestry ever observed. The inherited-variant counter requires an individual
whose tape differs from its parent's and that produces at least one exact copy.

Fifteen distinct inherited variants generated 16 distinct parent–variant pairs.
Each pair competed with further mutation disabled in four fresh 8×8 worlds,
swapping starting positions in each world. The endpoint is the difference in
occupied sites at tick 320 averaged over both positions. HAFRWTF and HAHRWTF
held 28.25 and 27.125 more sites on average than HATRWTF. Both had positive
margins in every retest. Their common parent was itself a mutant. Superiority
to the original founder or a general increase in complexity remains unestablished.

## Forecasting and discovery

Each seed generates 48 distinct programs by rearranging, extending and editing
the founder. Two copies face two founder opponents. Programs can recur across seeds.
Each candidate is tested with and without shortage for 320 ticks on an 8×8 grid.
The first 40 form a search pool. Eight more are held out within the seed. The
habitat replay above shows separate control experiments on a larger grid.

Each policy sees the same eight initial pairs and chooses eight more. The archive
is exhaustively generated before replay. Only selected outcomes enter fitting.
A hit requires at least 16 sites occupied by the candidate lineage in both worlds
at the end. All hits, even missed ones, are checked in three new environments with
swapped starts. Confirmation requires passing at least four of these six paired
trials. The candidate lineage includes mutated descendants. The founder itself
can qualify. These counts represent program–seed results and include the warmup.

| Policy | Confirmed results across eight seeds |
|---|---:|
| Uniform | 11 |
| Fixed trajectory predictor | 23 |
| Adaptive trajectory predictor | 29 |
| Adaptive with uncertainty bonus | 26 |
| Adaptive scalar predictor | 29 |

The trajectory models use 12 bootstrap ridge fits on instruction counts, positions
and order. They directly predict lineage size, living population, tape diversity
and cumulative births every 40 ticks for both conditions. Selection uses the mean
of the smaller final lineage counts, with one ensemble standard deviation added
for the active arm. The scalar ablation fits only the smaller final count.
The last model used for acquisition predicts the held-out trajectories. Effect
error is the mean absolute error in the shortage-induced change in candidate
lineage size at each sampled tick. The active model scored 1.404 sites versus
1.643 for zero change. The search comparison cannot attribute a discovery advantage
to forecasting intermediate states. No runtime savings are claimed.

The archive includes all 768 initial exact worlds, 432 validation worlds, 32
long controls and 128 direct competitions. The 16-pair budget measures access
to labels during retrospective selection. The JSON records archive, validation
and policy timings separately. It excludes report generation from these timers.
