# Paper outline: Federated abstract world model (FAWM)

Written 2026-12-18 03:50 from STATUS.md and the result JSON files under `subgoal_teaching/results/`. Every number is traceable to a file named in the table notes. Target: ICML 2027 (deadline 22 Jan 2027, to be confirmed). Owner decisions applied: one paper, no topic mixing; offline datasets only (OGBench); home carers and service robots as the running example; the reliability rule is the algorithmic piece; large point in the appendix; stage 4 as the negative result; scene as a limitation; cube pending.

Terms used throughout. Fleet: several agents, each with private data from one region. Situation channel: the coarse observation every agent reports in shared units (x-y position in mazes). Abstract map: nodes (channel points) and edges (observed transitions with step costs) built by an agent from its own data. Merged map: the server's union of the agents' maps. Bridge: the server's rule that joins disconnected parts of the merged map. Reliability rule: the server's test that drops a sender whose map contradicts the other senders. Alone: the agent's own hierarchical policy, no sharing. Centralised: one agent trained on all the data pooled. Worst agent: the lowest agent in a seed.

## 0. The one claim (rewritten 2026-12-22 13:30 after the value-stitching and hybrid results; the text in `docs/paper/main.tex` follows this)

Problem, named (owner 2026-12-22 14:00): **lesson sharing between agents too different to merge**. Agents with private bodies, private controllers and private data from one region each must reach goals anywhere, including regions they never saw, by exchanging through a server only lessons: knowledge another agent can act on without the sender's body, data or parameters. Approach (not the problem): compose the lessons in a shared situation channel; the result is a federated abstract world model. Research line name: lesson sharing.

Claim: a world model in the channel can be composed as structure (merged map) or as function (stitched value), and a coverage test says which. Where the data holds a path, the merged map lifts fleets from 0.00 to 0.16 alone to 0.77 to 1.00 (point 0.93, ant 0.92, large 0.85, giant 0.77, puzzle-3x3 1.00), within 0.91 to 1.00 of the centralised agent with the same planner. Where it does not (puzzle-4x4: 65536 boards, a third visited, no observed-transition path for any task, map ceiling 0.00), the stitched value reaches 0.92 against 0.72 for the centralised agent's own value under the same readout and 0.74 for the centralised value chained the same way: composition beats pooling because it uses structure pooling ignores (chaining through bridges, the channel's XOR invariance). The hybrid (map when its path is no longer than the value estimate plus one press, value otherwise) is the single arm: 0.99 on 3x3, 0.92 on 4x4, matches or beats every control.

Subclaims, each with its table:
1. Merged map necessary and sufficient where the data covers the path (Table 1, now with giant and 4x4 rows).
2. Bodies stay private (mixed fleet).
3. The merge is a server problem: bridge, faulty senders, reliability rule (Tables 2, 3).
4. The channel is given, not learnt (Appendix: 0.49 vs 0.89).
5. The map is needed where the channel has topology the controller cannot see (direct-goal control; cube; scene as the limit).
6. NEW. Where the map runs out, the stitched value composes function; same readout for every value arm; federated beats centralised on 4x4, equals it on point, loses by 0.07 to centralised chaining on 3x3, no gain on ant (Table "Value composition", `gen/table_stitch.tex`).
7. NEW. The hybrid is one arm for both regimes (same table).
8. NEW. Open problems section: learned channels, negative lessons and vetoes, growing fleets, object channels, a coverage theorem for composition vs pooling.

Honest weak spots stated in the paper: 3x3 centralised chaining 0.96 vs federated 0.89; ant no gain; seed-1 task-2 dead end; giant value arms stall (0.00 smoke); XOR invariance is declared channel knowledge; value tables are 3 seeds; 4x4 map eval still running (ceiling 0.00 by construction).

Benchmark: the region splits of six OGBench datasets, private bodies, arms, controls and reporting rules are released as the benchmark for the problem (`docs/paper/main.tex` Problem section, "Benchmark" paragraph; the protocol appendix names the scripts).

## 1. Introduction (1.5 pages)

- Setting. Home service robots, each deployed in one apartment or one wing of a care home. Each collects its own play data. Nobody may pool the raw data or the policies: different bodies, different sensors, privacy. Yet a task may require moving through a region a robot has never seen.
- Observation that drives the paper. Agents disagree on everything except a coarse situation channel. In a maze that is position; in a warehouse it is a zone; in a home it is the room. The channel is low dimensional and in shared units, so maps over it can be merged without aligning anything.
- Three failures of the obvious alternatives, with numbers from Table 1 and Appendix A: averaging the high-level policies (FedAvg-style, 0.25), averaging only the value head (0.07), sharing raw channel trajectories (0.41 at a thousand times the bytes), a shared subgoal pool (0.30). The merged map gives 0.89 on the same split.
- Contributions: (i) the problem statement and protocol (region split, private bodies, noise control, worst-agent reporting); (ii) the federated abstract world model: abstraction, message, merge, bridge, planner readout; (iii) the reliability-weighted merge; (iv) results on four maze settings with two bodies, plus the negative results that define the method's scope.

## 2. Problem and protocol (1 page)

- Fleet of N agents; agent j has an offline dataset D_j restricted to region R_j of the channel, widened by a margin (overlap). Bodies may differ (action permutations, point vs ant).
- Allowed communication: messages about the channel only (nodes, edges, costs, optionally one exemplar state per node). No data, no parameters.
- Evaluation: the standard OGBench tasks of the full environment, run by every agent, 10 episodes per task, 3 seeds. Report the centralised reference first, then the fleet mean, then the worst agent per seed. Noise control: the no-join or alone arm against the baseline with the same seeds.
- Datasets: pointmaze-medium-navigate, antmaze-medium-navigate, antmaze-large-navigate, pointmaze-large-navigate (appendix), 400 source trajectories split into four quadrants with margin 2.

## 3. Method (2 pages, one figure)

Figure 1 (one figure for the whole method, four panels): (a) four agents, four quadrants, private controllers; (b) each agent's abstract map in the channel: greedy cover with radius r = half the median 25-step displacement, edges from observed transitions, cost = steps; (c) the server merge: nodes within the mean radius are one node, edge costs min over senders, isolated parts joined by the bridge when the closest pair is within 3 r; (d) readout: Dijkstra from the current node to the goal node, the farthest path node within reach handed to the private low-level controller as a relative channel subgoal.

- 3.1 Private hierarchical controller. HIQL trained on D_j with a relative-channel low actor: the low actor sees body-local input and the channel displacement to the subgoal. One architecture for every body.
- 3.2 Abstraction. Node set, edges, costs; the horizon radius; the message (a few hundred nodes at most). Table 4 gives the bytes.
- 3.3 Server merge and bridge. Merge rule; the joining rule for disconnected parts with the receiver-side acceptance (owner decision 2026-12-16 pending: accept as the stage-3 item).
- 3.4 Reliability-weighted merge (the algorithmic piece). With several senders per region, an edge reported by one sender although another sender has nodes at both ends is unconfirmed; a sender whose share of unconfirmed edges and unsupported nodes exceeds tau = 0.35 is untrusted; the strict rule drops every edge that only untrusted senders report; multi-sender costs take the median. tau fixed from one smoke run before the experiment.
- 3.5 Readout and the paragraph on why the channel is given, not learnt (from `docs/NOTES_stage4_negative_result.md`, marked as an argument, unchecked by a person).

## 4. Experiments (3 pages)

### Table 1. Main result: success on the full task set, mean over agents and seeds (worst agent per seed)

| Setting | Centralised, own policy | Centralised + planner | Alone | Own map | Single-source map | Merged map | Merged + bridge |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Medium point, 100k | 0.63 | 1.00 | 0.10 (0.00) | 0.45 (0.24 to 0.40) | 0.41 (mean over the 4 sources) | 0.89 (0.56 to 0.80) | n/a (one part) |
| Medium ant, 300k | 0.83 | 0.93 | 0.15 (0.00) | 0.32 (0.12 to 0.18) | 0.28 (mean over the 4 sources; best source 0.39) | 0.94 (0.88 to 0.96) | n/a |
| Medium mixed (point q0, q1; ant q2, q3) | n/a | n/a | 0.12 (0.00) | 0.40 (0.22 to 0.34) | 0.31 (mean over the 4 sources; best source 0.38) | 0.86 (0.58 to 0.80) | n/a |
| Large ant, 300k | 0.57 to 0.60 | 0.93 | 0.00 (0.00) | 0.03 (0.00) | 0.00 (0.00) | 0.79 (0.68 to 0.80) | 0.87 (0.80 to 0.88) |
| Puzzle 3x3, light-count bands, 200k, seed 0 (seeds 1, 2 running) | 0.62 (unmasked own policy) | 1.00 | 0.00 (0.00) | 0.32 (0.00) | 0.00 (0.00) | 1.00 (1.00) | 1.00 (one part) |
| Large mixed | n/a | n/a | 0.00 (0.00) | 0.09 (0.00) | 0.07 (0.00) | 0.67 (0.30 to 0.68) | 0.72 (0.30 to 0.80) |

Sources: `region_rel/graph_agraph_v3_s*`, `graph_s*`, `graph_single_src*`, `graph_pooledgraph_s*`; `region_rel_ant/graph_ant_s*`, `graph_pooledgraph_s*`; `region_rel_mixed/graph_mixed_s*`; `large_rel_ant/graph_large_ant[_b3]_s*`, `graph_pooledgraph_s*`; `large_rel_mixed/graph_large_mixed[_b3]_s*`. Medium ant centralised 0.83 is the pooled agent at 300k; large ant 0.57 is the pooled run's own eval, 0.60 the graph-eval rerun of the same agent. Grid-cell maps (the hand-made abstraction) go in Appendix A: 0.93 medium point, 0.72 medium ant, 0.52 large ant.

Reading to write: the fleet reaches 0.93 to 0.95 of the centralised-with-planner ceiling on the medium mazes and 0.94 of it on the large ant maze, with no agent able to do any task alone on the large maze. The merged map beats the centralised agent's own policy on three of four settings because the planner, not the federation, carries the long horizon; the honest comparison is the centralised agent with the same planner, which the fleet nearly matches without pooling.

Single-source on medium ant landed 2026-12-18 (`region_rel_ant/graph_ant_single_src*`): sources 0.39, 0.13, 0.30, 0.29. Medium mixed landed 2026-12-18 20:35 (`region_rel_mixed/graph_mixed_single_src*`): sources 0.38, 0.18, 0.38, 0.30. Error bars: per-seed values in the appendix; 3 seeds, 10 episodes per task, state it.

### Table 2. The merge is a server problem: overlap, bridge, and merge rules (medium point unless stated)

| Condition | Merged map | Notes |
| --- | --- | --- |
| Margin 2 (main) | 0.89 | one part |
| Margin 1 | 0.84 | |
| Margin 0.5 | 0.75 | |
| Regions touch, margin 0 | 0.40 | 4 parts, no path on about 110k steps per run |
| Regions touch + bridge beta 3 | 0.71 | parts joined |
| Gap 1 unit | 0.37 | |
| Large ant, 2 to 3 parts, no bridge | 0.79 | |
| Large ant + bridge | 0.87 | 1 to 2 bridges per seed, parts to 1, no-path steps 0 |

Sources: `region_rel/graph_bnd_*`, `large_rel_ant/graph_large_ant_b3_s*`. Merge-rule ablations (radius min / max / own, cost min / hops / calibrated, a corrupted sender shifted 3 units, unequal data) from `region_rel_mixed/graph_{rmin,rmax,rown,chops,ccalib,corr2,uneq3}_s*` and STATUS.md 2026-12-16 02:55: fill from the JSON when writing.

### Table 3. Reliability-weighted merge (medium maze, 4 receivers + 6 map-only senders, 3 of 10 senders faulty)

Sweep over the number of faulty senders (false edges, as many as real; 3 seeds; mean over the 4 receivers, worst agent per seed in brackets; `region_rel/graph_point_fake{1,2}_*`, `region_rel_ant/graph_ant_fake{1,2}_*`, `graph_rel_fake*` for 3):

| Faulty senders of 10 | Point: plain | Point: strict | Ant: plain | Ant: strict | Flagged |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.89 | 0.93 | 0.93 | 0.94 | 0 |
| 1 | 0.28 (0.20 to 0.22) | 0.93 (0.74 to 0.98) | 0.21 (0.02 to 0.22) | 0.94 (0.84 to 0.92) | exactly the 1, every seed |
| 2 | 0.26 (0.00 to 0.28) | 0.93 (0.76 to 0.96) | 0.18 (0.02 to 0.22) | 0.94 (0.90 to 0.92) | exactly the 2, every seed |
| 3 | 0.02 (0.00) | 0.94 (0.74 to 0.98) | 0.02 (0.00) | 0.96 (0.90 to 0.94) | exactly the 3, every seed |

Merge-rule baselines (2026-12-19, `graph_rule_*`, 3 seeds, worst agent over seeds in brackets), point / ant at 1, 2, 3 faulty senders: majority vote per edge 0.76 (0.56), 0.78 (0.56), 0.72 (0.32) / 0.73, 0.60, 0.11; multi-Krum with f known 0.72 (0.24), 0.47 (0.18), 0.35 (0.20) / 0.93, 0.35, 0.23 (flags the wrong senders in every point seed); credibility weight (cost divided by the share of holders reporting) 0.48, 0.44, 0.05 / 0.43, 0.37, 0.01. Strict rule 0.93 to 0.96 throughout. None needs f except Krum; the rule needs neither f nor a per-edge majority (Propositions 1 and 2 in `docs/NOTES_reliability_theory.md`, unchecked).

Puzzle, 3 seeds (`puzzle_rel_ev_ol/graph_puzzle_rel_*_s{0,1,2}`, 2026-12-19): no fault 0.98 / 0.98 strict; 1 / 2 / 3 false-edge senders plain 0.30 / 0.01 / 0.01, strict 0.99 / 0.99 / 0.98 (worst agent 0.82 or above); the flagged set equals the faulty set in every seed and condition; wrong-cost sender 1.00 / 1.00. Same picture as the mazes in a manipulation channel.

Reading: a single false-edge sender takes the plain union from 0.89 to 0.28; the rule holds the clean level at every fault count. This is Figure 4.

| Fault | Point: plain union | Point: strict rule | Ant: plain union | Ant: strict rule | Senders flagged |
| --- | --- | --- | --- | --- | --- |
| None (10 clean senders) | 0.96 | 0.93 | 0.92 | 0.94 | 0 |
| False edges (as many as real) | 0.02 (0.00) | 0.94 (0.74 to 0.98) | 0.02 (0.00) | 0.96 (0.90 to 0.94) | exactly the 3 faulty, every seed |
| Node jitter sigma 1.5 | 0.70 | 0.83 | 0.73 | 0.93 | 3, 3, 2 (point); one clean sender also flagged in one ant seed, no harm |
| Costs x 0.2 | 0.88 | 0.83 | 0.94 | 0.93 | 0, as intended (no topology change) |

Base fleet of 4 receivers without extra senders: point 0.89, ant 0.93. Sources: `region_rel/graph_rel_*`, `region_rel_ant/graph_rel_*`; the first (non-strict) rule and its defect (two faulty senders confirming each other) go in the appendix with the numbers 0.58 point, 0.31 ant. Violation rates: clean senders 0.00 to 0.12, faulty 0.53 to 0.69, tau = 0.35.

Reading to write: one bad sender per region destroys the plain union; the rule restores the clean-fleet level using only the messages. Overlap, which the method needs for the merge, is also what makes the audit possible.

### Table 2b. Is the map needed? The direct-goal control (added 2026-12-18; `results/*/graph_direct_*`, `cube_rel/graph_cube_grasp_*`)

Direct = the goal's channel value handed to the private low actor as its relative subgoal, no map and no planner. Mean over agents and seeds (worst agent).

| Setting | Alone | Direct goal | Own map | Merged map (+ bridge) | Centralised: own policy / direct / planner |
| --- | --- | --- | --- | --- | --- |
| Medium point, 100k | 0.10 | 0.24 (0.00); the 3 cross-region tasks 0.0 in every agent and seed | 0.45 | 0.89 | 0.63 / 0.32 / 1.00 |
| Medium ant, 300k | 0.15 | 0.00 | 0.32 | 0.94 | 0.83 / n.a. / 0.93 |
| Large ant, 300k | 0.00 | 0.00 | 0.03 | 0.79 (0.87) | 0.57 / n.a. / 0.93 |
| Puzzle 3x3 (lights-out graph), light-count bands, 200k, seed 0 | 0.00 (0.00) | 0.00 (0.00) | 0.32 (0.00) | 1.00 (1.00) | 0.62 (unmasked own policy) / 0.00 / 1.00 |
| Puzzle, fleet trained without the object-local mask (invariance control) | 0.06 | 0.00 | 0.41 | 0.86 (0.50) | n.a. |
| Cube, strips, 200k, grasp gate, 3 seeds | 0.14 (0.00) | 0.31 (0.16 to 0.24) | 0.30 (0.08 to 0.24) | 0.31 (0.14 to 0.20) (0.33) | 0.19 / 0.61 / 0.59 |
| Cube without the grasp gate | 0.12 | 0.02 | 0.01 | 0.02 | 0.26 / 0.04 / 0.02 |

Reading to write: the merged map is what lifts the fleet where the channel has topology the controller cannot see (walls: direct 0.00 to 0.24 against 0.89 to 0.94). Where the channel is open (a table), a direct relative goal does the same as any map, and the map does no harm. On cube the gain over alone comes from the readout interface (relative channel goal plus the grasp gate), not from the merge; cube is a scope result, not a federation result. Puzzle (lights-out graph over the 9-light channel) is the manipulation domain with topology, and the preliminary read (50k checkpoint, seed 0) is the sharpest row of the paper: alone 0.00, direct 0.00, own map 0.30, merged map 1.00 for every band agent on every task; the reliability rule holds 1.00 under 3 false-edge senders of 6 against 0.00 for the plain union. Puzzle at 200k, 3 seeds, running 2026-12-18 night; if it holds, puzzle is the manipulation row of Table 1 and the paper has three domain types (spatial maze, open table, combinatorial puzzle) that map exactly onto the principle.

### Table 4. What crosses the server (per agent, one round), computed from node and edge counts in the JSON files

| Setting | Nodes, edges per agent | Map message (estimate) | Raw channel trajectories | Agent parameters |
| --- | --- | --- | --- | --- |
| Medium point | about 25, 43 | about 1 KB | about 1.2 MB (150k x-y pairs) | to compute from the msgpack size |
| Medium ant | 48 to 66, 105 to 149 | about 3 KB | about 120k to 140k transitions | to compute |
| Large ant | 53 to 70, 105 to 143 | about 3 KB | about 130k to 140k transitions | to compute |

Estimate rule: 12 bytes per node (2 floats and a count), 16 bytes per edge (two indices, cost, count). State it as an estimate; measure the serialised message once before submission (`AbstractGraph.message`).

### 4.5 Baselines (medium point, same split and seeds; all reimplementations, marked as such)

Published per-agent graph design, TTGS (Opryshko et al., ICML 2026; reimplementation from the paper, `st/ttgs.py`), each agent's own value over its own data, no server (`graph_ttgs_*`, 3 seeds): point fleet 0.39 (worst 0.26 to 0.30), ant 0.08 (worst 0.00), large ant 0.00; merged map 0.89 / 0.94 / 0.87. TTGS on the centralised agent: 0.95 / 0.61 / 0.33 against our planner 1.00 / 0.93 / 0.93. Reading: a single-agent graph on own data cannot cross regions by construction, and a value-weighted graph degrades with maze size where the channel map does not.

| Method | What crosses the server | Fleet mean | Worst agent |
| --- | --- | --- | --- |
| Alone | nothing | 0.10 | 0.00 |
| Alone, high level over the channel only | nothing | 0.09 | 0.00 |
| Average the high-level policies (FedAvg-style) | parameters | 0.25 | 0.08 to 0.20 |
| Average the value head only | parameters | 0.07 | 0.00 |
| Shared subgoal pool (situation, goal, subgoal triples) | triples | 0.30 | 0.00 to 0.30 |
| Share channel trajectories (state-only) | about 1.2 MB | 0.41 | 0.20 to 0.40 |
| Single agent's map for everyone (frozen, no merge) | one map | 0.41 | |
| Merged map (ours) | about 1 KB | 0.89 | 0.56 to 0.80 |
| Centralised, own policy | all data | 0.63 to 0.66 | |
| Centralised + planner | all data | 1.00 | |

Sources: `region_rel/{alone,alone_xy,fedavg_high,fedavg_high_xy,qavg,teach,share_states,pooled}_s*.json` (last eval), `graph_single_src*`, `graph_agraph_v3_s*`, `graph_pooledgraph_s*`. The design of Shi and Li 2026 (one agent's map handed to all) is run as the single-source row; the preprint is not cited unless accepted before camera-ready (owner decision).

### 4.6 Planner distillation (optional, one paragraph)

Planner targets distilled into the private high actor so that the agent needs no planner at run time: `region_rel/distill_v1_s*`. Fill the own_high vs distilled numbers from the JSON when writing; drop the section if the gain is small.

## 5. Related work (0.75 page; owner to check every citation)

Federated reinforcement learning (policy and value averaging); hierarchical RL with graph search over states (HIQL, SoRB-style search on replay buffers, SPTM, planning with learned landmark graphs); offline goal-conditioned RL benchmarks (OGBench); multi-robot mapping and map merging in robotics (the closest analogue: merging occupancy or topological maps across robots); privacy in federated learning (what the message reveals: the channel only). Position the paper as the first to merge abstract world models over a shared channel across heterogeneous bodies with no data or parameter exchange, and to audit senders from the maps alone. Shi and Li 2026 is run as a baseline, not cited (see 4.5).

## 6. Limitations and negative results (0.75 page, each with its number)

1. Position-like channel required. Scene manipulation with rooms defined by drawer and window state: the room agents score 0.00 to 0.04 with every map, although the same planner interface lifts the centralised agent from 0.50 to 0.70 at 100k. Cause: every task's path crosses rooms the executing agent never saw, and a controller whose goals all came from one object configuration cannot act on goals from another (STATUS.md 2026-12-18 00:24 and the path analysis). State the rule: the method needs a channel over which the private skill carries, which position gives and configuration does not.
2. Controller quality bounds the fleet. Large point maze: the point quadrant controllers cannot see walls (body-local input is velocity only), fleet 0.30 to 0.38 against 0.87 for the ant, and 2.5 x the data with 5 x the steps did not help (Appendix C).
3. The channel is given, not learnt (Appendix B, four designs, best 0.49 against 0.89).
4. Offline data only; 3 seeds and 10 episodes per task; faults are not adaptive; tau fixed once.
5. Cube manipulation: open at the time of writing (controller interface; see STATUS.md "Next step" 0000). If the cube fleet works it moves to Table 1 as the manipulation row; if not, it joins this section.

## 7. Conclusion (0.25 page)

One paragraph: the claim, the number, the scope.

## Appendices

- A. Grid-cell maps, per-seed tables for every row of Tables 1 to 3, episode lengths and no-path steps.
- B. Learned latent spaces (stage 4): `docs/NOTES_stage4_negative_result.md`, paragraph and tables as written.
- C. Large point maze, both budgets (400 trajectories at 200k; 1000 at 1M): fleet 0.30 to 0.38, centralised own policy 0.23 to 0.35, centralised + planner 0.75 to 1.00.
- D. Scene: the room split, the controller diagnostics (relative-channel low actor 0.04, full-state 0.24, hand channel 0.20 to 0.34, stock HIQL 0.29 to 0.76 across seeds), the planner reach diagnosis (2 radii fails, 4 radii works on the centralised agent), the fleet zero, the path analysis.
- E. Reliability rule details: the first rule and its defect, violation rates, dropped edges, the audit output format.
- F. Protocol and reproducibility: commands, commits, seeds, compute (hours per table).

## Three reviewer questions and the answer in the paper

1. "Is this not just sharing a map?" Yes, and that is the point: Table 1 shows that sharing the map does what sharing policies (0.25), values (0.07), subgoals (0.30) or trajectories (0.41) does not, at a thousandth of the bytes (Table 4), and Section 3.5 argues why a learnt shared space cannot replace it (Appendix B).
2. "Why not pool the data?" The centralised agent's own policy is below the fleet on three of four settings (Table 1); the centralised agent only wins with the same planner, and the fleet reaches 0.93 to 0.95 of that without pooling anything.
3. "What if a sender lies or is broken?" Table 3: one faulty sender per region takes the plain union to 0.02; the reliability rule restores 0.94 to 0.96 and names the faulty senders from the messages alone.

## Figures

1. Method (four panels, Section 3).
2. Maps: one agent's map, the merged map, the merged map with bridges, on the large ant maze (from `amerged_dump` in the JSON; `docs/deck_src/fig_*.svg` exist for the medium maze).
3. Success against overlap margin, with and without bridge (Table 2 as a plot).
4. Reliability: success against the number of faulty senders (needs one more run: 1, 2, 3 faulty senders; currently only 3).
5. Bytes against success for every method in 4.5 (log scale on bytes).

## Work still needed before submission, in order (revised 2026-12-18 21:10)

1. DONE 18 Dec: single-source on medium ant and mixed; reliability sweep 1, 2, 3 faulty senders; message bytes; direct-goal control on mazes and cube; cube grasp-aware handover (seed 0).
2. Cube seeds 1, 2 (running) for the Table 2b cube row with error bars.
3. Puzzle pilot (running): if pass marks A and B hold, seeds 1, 2 plus the reliability rule on puzzle (CPU), and puzzle becomes the manipulation row of Table 1. If it fails, the paper is mazes + the reliability rule + Table 2b (cube as the scope result) + scene as the limitation.
4. Stock HIQL reference on puzzle (main.py, 1 GPU, 1M steps) for the centralised scale.
5. Fill Table 2's merge-rule rows and 4.6 from the existing JSON (writing, no compute).
6. Related work: `docs/reports/related_work_synthesis_fawm.md` has the draft section, 30 must-cite papers and 16 conflicts to resolve; the owner checks every citation (rule 5).
7. Figures 2 to 5 (`docs/figures/`), then the new Table 2b figure (direct against merged across settings).
8. Writing: 8 pages main text at ICML length, appendices A to F.

## Work still needed after the 2026-12-22 rewrite, in order

1. DONE 22 Dec 18:51: 4x4 map eval (all map arms 0.00; tables regenerated). Was: 4x4 map eval (running since 12:35, `scripts/st_puzzle44_eval_e50.sh`): when done, rerun `make_stitch_tables.py` (it switches the 4x4 Table 1 row from the ceiling to the measured numbers automatically) and rebuild.
2. 8 seeds for the value-composition table (point, ant, 3x3, 4x4: about 5 GPU-hours per 3 seeds and setting; owner to approve), Wilcoxon against the merged map and against the centralised value.
3. Owner checks the six new citations (Dean and Lin 1995; Hauskrecht et al. 1998; Transitive RL 2026; VAST 2026; QRL 2023; Divide-and-Conquer RL 2018) and every claim in the "Value composition and region decomposition" paragraph.
4. Figure for the value section: 4x4 estimate saturation (median estimate by true presses, federated vs pooled) next to the per-task success; data in `results/vstitch/p44_holders_dump_s0.npz`.
5. Benchmark release: a README in `subgoal_teaching/` naming the splits, arms, controls and scripts (the paper promises it).
6. Giant value readout (open item; a paper-2 candidate, not for this submission).

## Added 2026-12-22 evening (owner: generalisable, benchmark with many methods, where the gain lands)
- `app:split` + `gen/table_split.tex` (`st/region_split.py`): map lessons place-bound; value lessons cross regions when the channel has a rule (puzzle XOR). Reporting rule 6 in BENCHMARK.md.
- `sec:inputs` + `tab:inputs`: what is fixed, what an environment supplies (channel, regions and overlap, reach and candidates, declared knowledge); one adapter file per environment.
- `tab:methods`: 21 method rows, what each sends, settings run. Gaps: sharing baselines (QAvg, PAvg, triples, trajectories) on medium point only; value arms 3 seeds; no channel-free method run.
- Owner decisions open: humanoidmaze-medium fleet as the zero-code-change generalisation test (~25 GPU-h per seed at 300k; HIQL humanoid weak below 1M steps, risk of a weak-controller result like large point); sharing baselines on ant and 3x3 (~2 to 5 GPU-h per seed per setting); 8 seeds for the value table (~5 GPU-h per setting).
