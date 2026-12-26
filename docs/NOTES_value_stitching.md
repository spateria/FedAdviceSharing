# Notes: federated value stitching in the shared channel (paper 1 ML piece)

Written 2026-12-22 02:40 SGT, 50-episode numbers added 11:30, hybrid numbers 12:32 from the JSON files in `subgoal_teaching/results/vstitch/`. Owner order of 2026-12-20 23:55: learned abstract value stitching in the hand-crafted channel first. Every number below is a reimplementation of ours; nothing is taken from a paper.

## Method in five lines

1. Each agent trains its own goal-conditioned value (HIQL, gamma 0.99) on its own region's data. The value is read as a step estimate: steps(s, g) = log(1 + (1 - gamma) V) / log(gamma).
2. The server samples channel points Z (positions in mazes, light boards in puzzle) and bridge points B that at least two agents cover. Each agent returns one-hop step estimates between the points it covers (the channel point is lifted to a full state from the agent's own data; the agent's data never leave it).
3. Chaining: the server runs min-plus shortest paths through the bridges, so a pair no agent covers end to end gets a sum of hops.
4. A global network is fitted to the table and sent back. Each agent hands its private low actor the candidate within reach that lowers the global estimate most (the readout).
5. Controls with the same readout: own value only (vlocal), Dijkstra over the local values (vgraph), the pooled agent's value (vcentral, the centralised reference), the pooled agent's table with the same chaining and network (vcstitch), the fitted network without chaining (vcfit), and the merged map of the paper.

## Results (success rate, mean over seeds, mean worst agent in brackets; 50 episodes per task unless stated)

| Domain | Centralised policy | Centralised value, same readout (vcentral) | Centralised table + same network (vcstitch) | Own value (vlocal) | Dijkstra over own values (vgraph) | Federated stitching (vstitch) | Merged map | | Hybrid (map within the value gate, else vstitch) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Point medium, 3 seeds, readout reach 0.7 and hop filter 30 | 0.93 | 0.71 (0.54) | 0.87 (0.75) | 0.28 (0.10)* | 0.51 (0.42)* | **0.87 (0.70)** | 0.93 (0.60) | not run |
| Ant medium, 3 seeds, readout reach 1.0, no hop filter | 0.83 | 0.71 (0.68) | 0.65 (0.63) | 0.24 (0.15) | 0.61 (0.58) | 0.70 (0.63) | 0.94 | not run |
| Puzzle-3x3, 3 seeds, XOR network | 0.62 | 0.79 (0.76) | 0.96 (0.93) | n/a | n/a | 0.89 (0.86) | 1.00 | **0.99 (0.99)**, map on 87 percent of picks |
| Puzzle-4x4, 3 seeds, XOR network | 0.00 | 0.72 (0.68) | 0.74 (0.68) | n/a | n/a | **0.92 (0.88)** | ceiling 0.00 by construction (`st/p44_map_ceiling.py`: no observed-transition path for any task; 4 goals never visited, task 2 start never visited); simulated eval relaunched 22 Dec 12:35 | **0.92 (0.87)**, map never taken |
| Giant ant (map benchmark, 3 seeds) | 0.06; with planner 0.81 | n/a | n/a | n/a | n/a | value arms stall (smoke 0.00) | 0.77 (0.66); alone 0.00 to 0.18 | not run |

\* point vlocal and vgraph are from the old readout (reach 1.0, no hop filter); not rerun.

Readout settings were chosen on seed 0 and then fixed: point, reach 0.7 x the hop radius and a 30-step hop filter (chosen on tasks 1 and 3 of seed 0; the old readout gave vstitch 0.69 and vcentral 0.55); ant, the old readout (the point settings collapse every arm on the ant: vcentral 0.26, vcstitch 0.12; the ant moves slowly, so the hop filter rejects every candidate that makes progress). Puzzle, candidates = boards reached by 1 to 5 observed press patterns, within reach 2 x the median press time, progress threshold 0.5 x the median press time.

Older puzzle-3x3 numbers with the first script (pair features on the chained table, nearest readout, 50 episodes, 4 seeds): vstitch 0.72 (0.64), vtable 0.68, vcentral 0.50 (0.43), vcstitch 0.50, vcfit 0.44, vlocal 0.18.

## What the results say

- Point: federated stitching equals centralised chaining (0.87 both) and beats the centralised value under the same readout by 0.16. The gain is in control, not in ranking (rank correlation with the true geodesic: centralised 0.89, chained network 0.88). Hypothesis, untested: a shortest-path target fitted by a smooth network has a cleaner gradient near walls than a TD value.
- Ant: federated 0.70 against centralised 0.71. No gain, no loss. The map is better on both bodies (0.93, 0.94).
- Puzzle-3x3: centralised chaining 0.96 beats federated 0.89; the map is 1.00; the hybrid is 0.99.
- Puzzle-4x4: the map cannot contain the goals (never visited). The centralised value reaches 0.69 to 0.75; federated 0.92; the hybrid falls back to the value and scores the same. This is the case the ML piece was built for.

## The 4x4 failure and its fix (2026-12-22, offline on dumped per-agent tables, seed 0)

The chained federated table ranked at 0.31 against the truth (press count), the pooled table at 0.74. Causes found: (a) step estimates saturate; median estimate by true presses 1 to 7 is 48 / 86 / 137 / 172 / 187 / 200 / 211 steps for the agents and 53 / 78 / 107 / 139 / 159 / 179 / 197 for the pooled agent, with one press taking 33 steps; (b) the agents' estimates are noisy (a quarter of the data each). Chaining variants did not help: bridge count 400 / 1000 / 2000, edge cap 70 / 100 / 130 steps, per-hop penalty 0 to 60, mean or max over agents, 16 lift exemplars instead of 4. Best full-coverage rank 0.37. An edge cap of 70 ranks 0.52 but leaves 40 percent of pairs unconnected.

Fix: fit the global network to the one-hop table with the XOR of the two boards as its only input (`--gfeat xor --fit_on onehop`). Rank 0.68 federated, 0.84 for the pooled table. Control: federated 0.92 against 0.00 with pair features (same table, same readout). On 3x3 the XOR network also lifts rank from 0.88 to 0.97.

**Statement for the paper (owner decision 2026-12-22 02:25).** In lights-out a press flips the same pattern in every board, so the cost from board A to board B depends only on which lights differ. We give this invariance to the global network of every arm, centralised and federated alike, as knowledge of the channel; the agents still learn which presses exist and what they cost from their own data. The reachability classes used to drop impossible one-hop entries are the same kind of knowledge (also from the observed press patterns). The maze channel has no such invariance (walls), and the maze results use no such prior. Ablation: pair features 0.00 on 4x4, 0.43 on 3x3.

## Open items

- Hybrid arm (`--arms vhybrid`, commit a158268): the server also merges the observed board transitions into a map; the agent follows the map path only when its length (presses x median press time) is at most the stitched value estimate plus one press, else the value readout. 50 episodes, seeds 0-2: 3x3 1.00 / 0.99 / 1.00 (worst 0.99 / 0.98 / 0.99), map on 87 percent of picks; 4x4 0.95 / 0.81 / 1.00 (worst 0.84 / 0.80 / 0.98), map never taken, so it equals vstitch. One arm beats or matches every control on both sizes. DONE.
- Seed 1 fails task 2 on both puzzle sizes with the federated network (the hybrid fixes it on 3x3 through the map, not on 4x4) (a value dead end 1 to 2 presses from the goal on 3x3; the start board on 4x4). Not tuned on; reported.
- The ant federated vstitch with the point readout is still running (expected to fail like the centralised arms); the ant row above stays with the old readout.
- Giant ant stitching: offline rank 0.89 federated against 0.79 pooled, but control 0.00 for every value arm (2 episodes, seed 0); the readout stalls the ant at giant scale. Not pursued yet.
- 8 seeds and Wilcoxon, as for the map tables.

## Where the gain lands (22 Dec, `st/region_split.py`, `results/vstitch/region_split.json`)
Goal inside / outside the agent's own region. 4x4: stitched 0.93 / 0.91 vs centralised value 0.74 / 0.71 (the XOR rule makes one agent's transitions a lesson for every band). 3x3: stitched 0.89 / 0.89, centralised 0.77 / 0.80, hybrid 0.99 / 0.99. Ant: own value 0.30 / 0.23, stitched 0.67 / 0.71; within-region route (task 3) own 0.89 vs stitched 0.75 (chain adds noise where the own value is good). Point: stitched 0.75 / 0.91 (the inside failures are agent-task dead ends listed in the 21 Dec 14:40 STATUS entry). 4x4 map eval DONE 18:51: 0.00 everywhere, matches the offline ceiling.
