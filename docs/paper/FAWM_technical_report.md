# Federated Abstract World Models: Technical Report

Version 0.2, 19 December 2026. Self-contained: the method, the protocol, every experiment, the theory with its proofs, everything that failed, and a verification appendix with the per-agent, per-task values of every cited result file, so that another person or agent can recompute every number in this document without reading anything else. Companion to the ICML 2027 submission draft (`docs/paper/main.tex`), which contains a subset of this report. No page limit. Every number names the JSON file or STATUS.md entry it comes from (paths under `subgoal_teaching/results/` unless stated). Numbers marked **final protocol** are 8 seeds, 50 episodes per task; all others are 3 seeds, 10 episodes per task, unless stated. Baselines marked (reimpl.) were reimplemented from the papers' descriptions. Theory is unchecked by an independent reader. Nothing in this report was fabricated; where a run is still in progress the text says so.

Terms used throughout. **Fleet**: several agents, each with private offline data from one region. **Situation channel** (channel): the coarse observation every agent reports in shared units. **Abstract map** (map): an agent's graph over the channel: nodes, edges, step costs. **Merged map**: the server's union of the agents' maps. **Bridge**: the server's rule that joins disconnected parts. **Reliability rule**: the server's test that drops senders whose maps contradict the other senders. **Alone**: the agent's own hierarchical policy, no sharing. **Own map**: the planner on the agent's own map, no merge. **Single-source**: one agent's frozen map handed to every agent. **Direct**: the goal's channel value handed straight to the private low-level controller, no map. **Centralised**: one agent trained on the union of the regions' data. **Worst agent**: the lowest agent over agents and seeds (or per seed where stated).

## Contents

1. Problem, claim and principle
2. Protocol
3. Method in full
4. Main results (final protocol)
5. The direct-goal control: where the map is needed
6. The merge as a server problem: overlap, bridge, rules
7. Faulty senders and the reliability rule
8. What crosses the server
9. Fleet size
10. Baselines: federated, per-agent graph, stock OGBench
11. Negative results and scope
12. Theory (unchecked)
13. Everything that did not work, in order
14. Reproducibility: commands, commits, compute
15. Open items at the time of writing

---

## 1. Problem, claim and principle

**Problem.** A fleet of N agents, each with an offline dataset restricted to one region of a shared environment, private bodies (permuted action spaces, or different robots), private sensors, and data that may not be pooled. Tasks are the standard full-environment goal set, so most tasks start or end outside the executing agent's region. Communication is allowed about the channel only.

**Claim.** The fleet can plan across the whole space by sharing nothing but an abstract map of the channel. The merged map, read out by a shortest-path planner on top of each agent's private controller, lifts fleets that score near zero alone to 0.82 to 1.00 on mazes (two bodies, two sizes) and a combinatorial puzzle. The reference that matters is the centralised agent trained on all the data and given the same planner; the fleet reaches 0.91 to 1.00 of it (0.94 on the large maze with the bridge) and stays below it on every maze. A map built from everyone's pooled channel trajectories, at about a thousand times the bytes, and an oracle map of the true maze graph are reported next to it (section 7a). The centralised agent's own policy without a planner is reported too, but the fleet-with-planner against it is not a fair comparison and we draw no claim from it.

**Scope, stated first.** The channel is given, not learned: a common frame (x-y, or the light configuration) that every agent reports in. Section 11.3 and section 12.6 show what happens when one tries to learn it instead. The contribution is the message, the merge and the audit on top of a given channel, and the measurement of where they stop. The hard problem of aligning private representations without shared experience is out of scope and we say so.

**Principle (the one sentence the paper tests).** The map is needed exactly where the channel has topology the controller cannot see. Mazes and the puzzle have such topology (walls; the lights-out graph) and the map lifts the fleet from near 0.00 to 0.82 to 1.00. An open table (cube) has none, and handing the goal directly does what any map does.

**Running example.** Home service robots, one per apartment or wing of a care home. Each collects its own play data. Bodies and sensors differ. A task may require moving through a wing a robot has never seen. The only thing the robots agree on is where things are.

## 2. Protocol

| Item | Value |
| --- | --- |
| Environments | OGBench `pointmaze-medium-navigate-v0`, `antmaze-medium-navigate-v0`, `antmaze-large-navigate-v0`, `puzzle-3x3-play-v0`; `cube-single-play-v0` and `scene-play-v0` for the scope results; `pointmaze-large-navigate-v0` in the appendix |
| Source data | Mazes: 400 trajectories drawn by a seeded permutation of the dataset, shared by all arms of a seed. Puzzle and cube: 1000. Scene: 400 or 1000 (stated per run) |
| Region split | Mazes: four quadrants about the maze centre, widened by a margin of 2 units; an agent's data is every contiguous run of at least 20 steps that stays inside its widened quadrant. Puzzle: four bands by the number of lights on (0-3, 4, 5, 6-9), margin one light. Cube: four strips along the table, margin 0.3. Scene: four rooms by drawer and window state |
| Bodies | Each agent's action space is permuted by a signed permutation (a private body). Mixed fleet: point agents in quadrants 0, 1 and ant agents in quadrants 2, 3 |
| Controller | HIQL with a relative-channel low-level actor (HIQLXY); high and low alpha 3; subgoal steps 25 (mazes), 10 (puzzle, scene, cube); discount 0.99 |
| Training budget | 100k steps medium point; 300k ant (medium and large); 200k puzzle and cube; 200k or 1M scene (stated) |
| Evaluation | Five OGBench tasks of the full environment, every agent, from the final checkpoint. Final protocol: 50 episodes per task, 8 seeds (0-7). Earlier: 10 episodes, 3 seeds (0-2) |
| Reporting order | Centralised first (own policy, then with our planner); fleet mean; worst agent. Every sharing arm with its noise control on the same agents and seeds |
| Statistics | Per-seed fleet means; two-sided paired Wilcoxon signed-rank test against the merged map over seeds (`st/aggregate.py`) |
| Logging | Each run writes its command, git commit, seed, start time, arguments and per-agent, per-task results to JSON |

Why 50 episodes and 8 seeds: the OGBench protocol is 8 seeds, 5 goals, 50 rollouts. The 3-seed, 10-episode numbers of the first pass are kept in this report for the secondary tables and marked as such.

## 3. Method in full

### 3.1 Private hierarchical controller (HIQLXY)

HIQL (Park et al., 2023) trains a goal-conditioned value V(s, g) by implicit Q-learning on the agent's own data, a high-level actor that proposes a subgoal state k steps ahead, and a low-level actor that acts toward the subgoal. One change: the low-level actor receives its body-local observation and the channel displacement z(g) - z(o) to the subgoal, in place of a full subgoal state (`st/hiql_xy.py`, flag `--rel_low`). On the puzzle an additional object-local mask lets the low actor see the arm, the flip pattern and the entries of the named button only (`--obj_local all`), so that one skill serves every configuration. The relative input is what lets a controller act on a subgoal in a region it never visited.

Event goals (puzzle and cube): goals for the controller's training are sampled at steps where the channel moves by more than a threshold within a window (`--event_eps 0.5 --event_max 50`), so that the low actor trains on transitions that do something to the channel.

### 3.2 Abstraction and message (`st/abstract_graph.py`)

Input: the agent's channel trajectories (contiguous runs). The radius r is half the median displacement of the channel over the subgoal horizon (25 steps on mazes), measured on the agent's own data, so that one edge is about one controller call. On the puzzle the fraction is 0.4 of the median flip distance, giving r = 0.8, so two configurations one light apart (distance 1.0) are distinct nodes; the default 0.5 gave r = 1.0 and merged neighbouring configurations (259 nodes instead of 512), which was a bug found and fixed on 18 December.

Nodes: greedy cover. A situation farther than r from every existing node opens a new node; node centres are running means of their points. Edges: consecutive distinct nodes along a run, with the number of steps between them; the edge cost is the median step count; edges seen fewer than twice are dropped from the message. The message is (nodes, edges, costs, radius). Optional exemplars (one full observation per node) are used only for the stock-policy evaluation on scene.

Message sizes measured with msgpack (STATUS 2026-12-18 18:40): medium point 20 to 23 nodes, 28 to 42 edges, 763 to 1002 bytes (JSON 1.3 to 1.7 KB); large ant 52 to 70 nodes, 93 to 136 edges, 2.2 to 3.1 KB. For comparison, the saved agent is 12.7 MB (point) or 13.4 MB (ant); averaging the high actor alone moves 2.1 MB per round; one agent's channel trajectories are about 800 KB.

### 3.3 Server merge (`AbstractGraph.merge`)

The server re-covers the union of all senders' node centres with the mean radius over senders (`rmean`); nodes closer than r collapse into one. For each merged edge it keeps the minimum cost over senders after scaling each sender's costs by its steps per unit of channel (so that a slow body and a fast body report comparable costs). Alternatives tested: radius min, max, per receiver; cost hops, per-body calibrated; none matters on mazes (Section 6).

### 3.4 Bridge (`AbstractGraph.bridge`)

If the merged graph has more than one connected part, the server repeatedly adds an edge between the closest pair of nodes of two different parts when their distance is at most beta r (beta = 3), with cost beta times the mean edge cost, until one part remains or no pair qualifies. A bridge is a hypothesis that the controller can cross a short unobserved gap. On the large ant maze there are 2 to 3 parts before and 1 after, with 1 to 2 bridges per seed.

### 3.5 Readout (`AbstractGraph.planner`)

Given the current observation o and goal g: map z(o) and z(g) to their nearest nodes; run Dijkstra in step costs from the goal node; hand the low-level controller the farthest node on the path whose channel distance from z(o) is within the agent's reach (its median horizon displacement; on the puzzle `--reach_mult 0.5`, one press). The goal itself is handed when within reach. Re-planned every step. The agent's own high-level actor is not used in the map arms. A wrong reach was the second puzzle bug: the default reach of two radii handed goals one flip away that need five presses (pooled + planner 0.20); one press per step gives 1.00.

### 3.5a The whole method as pseudocode

```
Agent j (offline, private):
  train HIQLXY on D_j                      # value V_j, high actor (unused with the map), low actor pi_j(a | body-local obs, z(subgoal) - z(o))
  runs  <- contiguous channel runs of D_j (>= 20 steps)
  r_j   <- 0.5 * median_{runs} |z(t + horizon) - z(t)|          # horizon 25 on mazes, 10 on puzzle; 0.4 instead of 0.5 on puzzle
  V_j   <- greedy cover of all channel points with radius r_j   # centres = running means
  E_j   <- {(node(t), node(t')) : consecutive distinct nodes along a run}, c_j(e) = median steps, drop edges seen < 2 times
  send (V_j, E_j, c_j, r_j)                                     # about 1 to 3 KB

Server:
  r     <- mean_j r_j
  V     <- greedy cover of the union of all V_j with radius r    # nodes of different agents within r collapse
  E, c  <- union of edges mapped to merged nodes; c(e) = min over senders of (scaled cost)   # scale = sender's steps per channel unit
  [reliability rule, if several senders per region: compute holders, reporters, violation rates v_i; untrusted = {i : v_i > tau};
   drop edges with no trusted reporter; c(e) = median over reporters]
  while parts(V, E) > 1: (a, b) <- closest nodes in different parts; if |a - b| <= beta r: add (a, b) with cost beta * mean c; else break
  broadcast (V, E, c)

Agent j (test time, each step, goal g):
  a <- nearest node to z(o); b <- nearest node to z(g)
  path <- Dijkstra(V, E, c, a, b)
  w <- farthest node on path with |z(w) - z(o)| <= reach_j (reach_j = median horizon displacement; one press on puzzle); w <- g if |z(g) - z(o)| <= reach_j
  act with pi_j(a | body-local obs, z(w) - z(o))
```

### 3.6 Reliability-weighted merge (`--reliable 0.35 --reliable_strict`)

Definitions. A sender **holds** an edge (a, b) if it has nodes at both a and b after the merge. A sender **reports** an edge if its message contains it. An edge is **unconfirmed** if exactly one sender reports it while another sender holds it. A sender's **violation rate** is the share of its reported edges that are unconfirmed, plus the share touching nodes no other sender has (unsupported nodes). Senders with rate above tau = 0.35 are **untrusted**. **Strict rule**: every edge that only untrusted senders report is dropped; costs of multi-reporter edges are the median over reporters. The server also outputs an audit: per-sender rates, the flagged set, dropped and kept edges by type.

tau was fixed from one smoke run on 17 December before any of the experiments and never changed. Measured violation rates: clean senders 0.00 to 0.12 (point, ant), 0.00 to 0.01 (puzzle); false-edge senders 0.53 to 0.63 (point), 0.49 or above (puzzle); jittered senders 0.61 to 0.69. Any tau between 0.12 and 0.49 gives the same decisions.

First version (non-strict). Only the untrusted senders' unconfirmed edges were dropped, and an edge reported by two senders was trusted. With three faulty senders, two in one quadrant confirmed each other's false edges: 0.58 (point) and 0.31 (ant) against 0.94 and 0.96 strict. This is the empirical face of Proposition 2(a).

### 3.7 Merge-rule baselines (reimpl., `AbstractGraph.apply_rule`, `--merge_rule`)

- **Majority vote**: keep an edge only if more than half of its holders report it (the FedCDnv-vote analogue).
- **Multi-Krum**: score each sender by the sum of its distances (symmetric difference of edge sets over merged nodes) to its n - f - 2 nearest senders; drop the f highest and the edges only they report; f is given to the baseline and not to our rule.
- **Credibility weight**: multiply each edge's cost by holders over reporters; drop nothing (the Fed-CAW analogue).

### 3.8 TTGS baseline (reimpl., `st/ttgs.py`, arm `ttgs_own`)

From Opryshko et al. (ICML 2026) as described in the notes: M = 1000 random states of the agent's own dataset as nodes (paper: 4000); edge weight = predicted steps from the frozen agent's own value, d = log_gamma(1 + (1 - gamma) V(s, g)), gamma = 0.99; superlinear penalty d * 1000^((d - tau)/tau) beyond the trust region tau = 25 steps; Dijkstra; at each step the farthest waypoint on the path within the budget T = 50, the goal itself when within T; waypoint recomputed every 5 steps. The published method uses 4000 nodes, runs Dijkstra once per episode by default (a replanning variant exists), and selects tau and T per dataset; ours is a cheaper variant with one setting everywhere, not the tuned published numbers, and the paper's own manipulation gains are near zero, so it is a maze baseline here. Each agent builds its graph from its own data with its own value: the published per-agent graph design, no server. Graph construction takes 2 to 35 s.

### 3.9 Reference arms and receiver verification added after review (commit e053f67 and the next; `graph_eval.py`)

- **Pooled-channel map** (arm `agraph_pooledmap`): one AbstractGraph built from all 400 source trajectories of the environment (every agent's channel data in one place, nothing private), radius = mean of the agents' radii, median step costs, read out with the same planner and reach by each agent's own controller. Bytes: the 400 trajectories' x-y, about 800 KB per agent (section 8). This is the strongest "share the channel data" baseline: it asks whether the merge loses anything against pooling.
- **Oracle map** (arm `oracle`): the true maze layout from `st/maze_cells.json` (free cells of `pointmaze-medium`, which `antmaze-medium` shares, and `antmaze-large`). Nodes at free-cell centres and at the midpoints between adjacent free cells (2 units apart), edge cost 2 units times the agent's own steps-per-unit scale, same planner, same reach, same controller. This is the upper bound for "what can this controller do with a perfect map".
- **Receiver verification** (arm `agraph_verify`, `AbstractGraph.verifying_planner`): the merged map's planner plus one local check. At every step the planner computes the planned distance to the goal (Dijkstra cost from the agent's nearest node plus the distance to that node). If this distance has not improved for more than three times the cost of the first edge of the current plan (at least 40 steps), the agent drops that edge from its own copy of the map and replans. Dropped edges stay dropped for the rest of the agent's evaluation. Nothing is sent to the server. A dropped-edge list is saved per agent (`verify_pruned` in the JSON). It is the answer to the fault the server cannot see: a false edge the planner uses is an edge the controller fails to execute.
- **Channel noise** (`--chan_noise sigma`): Gaussian noise of sigma units added to every channel reading the map pipeline makes, independently per reading: the trajectories that build every receiver's and sender's map, and the position the planner reads at test time. The controller's own input is untouched (it reads the true relative displacement), so the experiment isolates the map pipeline's tolerance to localisation noise. Agent radii are 1.3 to 1.9 units on the medium mazes.

## 4. Main results (final protocol)

Source: `results/{region_rel,region_rel_ant,large_rel_ant,puzzle_rel_ev_ol}/graph_e50_*_s{0..7}_step*.json`; aggregated by `st/aggregate.py` and `docs/paper/make_tables.py`. {{SEEDS_NOTE}}

Mean over agents and seeds; worst agent over agents and seeds in brackets.

{{TABLE_MAIN}}

Per-seed values, standard deviations and Wilcoxon p-values: `docs/paper/gen/table_perseed.tex`. At 5 seeds every arm's p against the merged map is 0.0625 (the floor for n = 5); at 8 seeds the floor is 0.0078.

Earlier protocol (3 seeds, 10 episodes), for the record: point merged 0.89 (per seed 0.92, 0.79, 0.95; worst 0.72, 0.56, 0.80; `region_rel/graph_agraph_v3_s*`); ant 0.94 (0.88 to 0.96; `region_rel_ant/graph_ant_s*`); large ant 0.79 without and 0.87 with the bridge (`large_rel_ant/graph_large_ant[_b3]_s*`); puzzle 0.99 (`puzzle_rel_ev_ol/graph_puzzle_fleet_ev_ol_s*`). The 50-episode numbers agree within 0.06 on every row.

Mixed fleets (3 seeds, 10 episodes): medium (point q0, q1 at 100k; ant q2, q3 at 300k): alone 0.12 (0.00), own map 0.40 (0.22 to 0.34), single-source 0.31 (mean over sources; best source 0.38), merged 0.86 (worst per seed 0.58, 0.76, 0.80) (`region_rel_mixed/graph_mixed_s*`, `graph_mixed_single_src*`). Large mixed: alone 0.00, own map 0.09, single 0.07, merged 0.67 (0.64, 0.78, 0.58; worst 0.40, 0.68, 0.30), with bridge 0.72 (0.70, 0.87, 0.57) (`large_rel_mixed/graph_large_mixed[_b3]_s*`).

Reading. The fleet alone is near zero because most tasks start or end outside the agent's region. The own map helps only inside the region. A single agent's map handed to all fails because no agent has seen the whole space. The merged map lifts every fleet to 0.82 to 1.00 (Wilcoxon against every other arm p = 0.0078, the floor for 8 seeds). The fleet with the merged map reaches 0.91 to 1.00 of the centralised agent with the same planner (point 0.93 / 1.00, ant 0.92 / 0.94, large ant 0.82 / 0.90 and 0.85 / 0.90 with the bridge, puzzle 1.00 / 1.00) and never exceeds it. The centralised agent's own policy (0.69, 0.87, 0.59) is lower than the fleet only because it has no planner; a planner on top of it gives the ceiling row. For the puzzle the centralised flat reference is stock GCIQL, the best OGBench method on this task, at 0.88 with all the data; trained per band on a band agent's own data it reaches {{PUZZLE_STOCK_BAND}} (section 10), so with the best flat controller a band agent alone is not at zero, and the merged map's gain is measured against that.

## 5. The direct-goal control: where the map is needed

Source: `results/*/graph_direct_*`, `cube_rel/graph_cube_grasp_*`; the direct arm is also in the final-protocol table above. Direct = the goal's channel value handed to the private low-level actor as its relative subgoal, no map, no planner.

| Setting | Alone | Direct | Own map | Merged (+bridge) | Centralised own / direct / planner |
| --- | --- | --- | --- | --- | --- |
| Medium point | 0.10 | 0.24 (0.00); the 3 cross-region tasks 0.0 for every agent and seed | 0.45 | 0.89 | 0.63 / 0.32 / 1.00 |
| Medium ant | 0.15 | 0.00 | 0.32 | 0.94 | 0.83 / 0.00 / 0.93 |
| Large ant | 0.00 | 0.00 | 0.03 | 0.79 (0.87) | 0.57 / 0.00 / 0.93 |
| Puzzle (3 seeds) | 0.00 | 0.00 | 0.39 | 0.99 | 0.62 unmasked / 0.00 / 1.00 |
| Puzzle, fleet trained without the mask (seed 0) | 0.06 | 0.00 | 0.41 | 0.86 (one agent 0.50) | n/a |
| Cube, strips, grasp gate 0.5, 3 seeds | 0.14 (0.00) | 0.31 (0.16 to 0.24) | 0.30 (0.08 to 0.24) | 0.31 (0.14 to 0.20); bridge 0.33 | 0.19 / 0.61 / 0.59 |
| Cube, no grasp gate | 0.12 | 0.02 | 0.01 | 0.02 | 0.26 / 0.04 / 0.02 |

The grasp gate hands the cube's channel goal only while the cube is held (observation index 18 above 0.5); without it the controller is asked to move a cube it is not holding and fails at every reach, as the trace diagnosis of 18 December 02:00 showed (channel distance to the handed node constant for 200 steps). With the gate the handover works, and then direct = own map = merged map: on an open table there is nothing for the map to add. Cube is a scope result, not a federation result; the gain over alone (0.14 to 0.31) is the readout interface, not the merge.

## 6. The merge as a server problem: overlap, bridge, rules

Overlap (medium point, 3 seeds, 10 episodes; `region_rel/graph_bnd_*`): margin 2 (main) 0.89, one part; margin 1 0.84; margin 0.5 0.75; regions touch (margin 0) 0.40, four parts, no path on about 110k evaluation steps per run; touch + bridge beta 3 0.71, parts joined; gap 1 unit 0.37. Large ant: 0.79 with 2 to 3 parts, 0.87 with the bridge (1 to 2 bridges per seed, no-path steps 0).

Merge rules (mixed fleet, 3 seeds; STATUS 2026-12-16 02:55; `region_rel_mixed/graph_{rmin,rmax,rown,chops,ccalib,corr2,uneq3}_s*`): reference alone 0.12, own map 0.40 (0.22 to 0.34), merge at mean radius 0.86 (0.58, 0.76, 0.80). Radius min 0.87 (0.64, 0.78, 0.60); max 0.86 (0.62, 0.78, 0.80); per receiver 0.87 (0.70, 0.72, 0.80). Cost hops 0.90 (0.60, 0.78, 0.78); per-body calibrated 0.88 (0.56, 0.80, 0.78); point-only control min 0.89, hops 0.82, calibrated 0.89. Both bodies take 5.4 to 5.9 steps per unit along edges (the ant's smaller radius, 1.33 against 1.86, comes from wigglier paths). Unequal data: agent 3 with 100 instead of 400 trajectories, own 0.41, merged 0.88. Corrupted sender: agent 2 reports nodes shifted +3 units in x, merged 0.72 (0.40, 0.54, 0.40): the only case where the plain union breaks on its own.

Grid-cell maps (hand-made 2-unit cells in place of the learned cover; `region_rel/graph_s*`, `graph_merged`): medium point 0.93, medium ant 0.72, large ant 0.52, against 0.89 / 0.94 / 0.87 learned. The per-body radius matters for the ant.

Verdict recorded on 16 December: on mazes with a shared frame the merge itself is easy and a union suffices; the innovation is not in the merge rule but in the setting, the message and the audit.

## 7. Faulty senders and the reliability rule

Setup: 4 receivers (the quadrant agents) + 6 map-only senders (3, 3, 2, 2 per quadrant, disjoint slices of the region data) on each medium maze; on the puzzle 4 band receivers + 6 band senders. Faults applied to senders' messages. 3 seeds, 10 episodes, mean over the 4 receivers, worst agent per seed in brackets.

Sweep over the number of false-edge senders (as many invented edges as real ones; `region_rel/graph_point_fake{1,2}_*`, `region_rel_ant/graph_ant_fake{1,2}_*`, `graph_rel_fake*` for 3; puzzle `puzzle_rel_ev_ol/graph_puzzle_rel_*`):

| Faulty | Point plain | Point strict | Ant plain | Ant strict | Puzzle plain | Puzzle strict | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.89 | 0.93 | 0.93 | 0.94 | 0.98 | 0.98 | none |
| 1 | 0.28 (0.20 to 0.22) | 0.93 (0.74 to 0.98) | 0.21 (0.02 to 0.22) | 0.94 (0.84 to 0.92) | 0.30 | 0.99 (0.86) | exactly the 1, every seed |
| 2 | 0.26 (0.00 to 0.28) | 0.93 (0.76 to 0.96) | 0.18 (0.02 to 0.22) | 0.94 (0.90 to 0.92) | 0.01 | 0.99 (0.84) | exactly the 2 |
| 3 | 0.02 (0.00) | 0.94 (0.74 to 0.98) | 0.02 (0.00) | 0.96 (0.90 to 0.94) | 0.01 | 0.98 (0.82) | exactly the 3 |

Merge-rule baselines (reimpl.; `graph_rule_{point,ant}_fake{1,2,3}_{vote,krum,weight}_s*`), mean over seeds (worst agent over seeds):

| Faulty | Point vote | Point Krum (f given) | Point weight | Ant vote | Ant Krum | Ant weight |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.76 (0.56) | 0.72 (0.24) | 0.48 (0.18) | 0.73 (0.52) | 0.93 (0.86) | 0.43 (0.16) |
| 2 | 0.78 (0.56) | 0.47 (0.18) | 0.44 (0.18) | 0.60 (0.56) | 0.35 (0.12) | 0.37 (0.16) |
| 3 | 0.72 (0.32) | 0.35 (0.20) | 0.05 (0.00) | 0.11 (0.04) | 0.23 (0.02) | 0.01 (0.00) |

Audit (point, 3 faulty): vote drops 82 / 69 / 66 false edges and 7 / 12 / 9 real ones per seed and keeps 11 / 11 / 10 false ones (a false edge whose two holders are the faulty sender and one clean sender survives a strict-majority test only if the clean one happens to report it; a real edge reported by one of two holders is lost). Krum flags (6, 7, 8), (5, 7, 8), (4, 8, 9) against the faulty (4, 6, 8). Strict rule on the puzzle: 580 / 1467 / 2417 false edges dropped at 1 / 2 / 3 faulty, 1 kept.

Other faults (3 of 10 senders): node jitter sigma 1.5: plain 0.70 / strict 0.83 (point), 0.73 / 0.93 (ant); flagged 3, 3, 2 (point), and one clean sender also flagged in one ant seed, no harm. Costs x 0.2: plain 0.88 / strict 0.83 (point), 0.94 / 0.93 (ant), nobody flagged, as intended (no topology change). Puzzle wrong-cost sender: 1.00 / 1.00. Duplicate senders: no effect.

Clean-case cost (Yang et al., ICML 2025, make this row mandatory): 0 faulty, point 0.89 plain against 0.93 strict, ant 0.93 / 0.94, puzzle 0.98 / 0.98 (worst agent 0.84 / 0.78 in seed 2). No loss within noise.

## 7a. After review: reference points, the fault the rule does not catch, and channel noise

Setup: medium point (100k) and medium ant (300k), seeds 0 to 2, 10 episodes per task, 4 receivers; the fault runs add the 6 clean map-only senders of section 7 with one of them faulty. Commands and per-agent values are in the verification appendix under tags `bases_*`, `lowfake*`, `shift3_*`, `verify_*`, `noise*`. Mean over agents and seeds (worst agent over seeds in brackets).

{{TABLE_REV}}

Flagged senders under the strict rule (index 4 to 9 are the map-only senders; 4 and 5 serve quadrant 0, 4 is the faulty one in the low-volume rows; in the shift rows receiver 2 is the shifted sender): {{REV_FLAGS}}

Reading:

- **Pooled map and oracle.** Merged 0.89 / pooled 0.89 / oracle 0.88 on point; 0.96 / 0.94 / 0.96 on ant. The three are within seed noise (per-seed fleet means in the appendix). The merge loses nothing against pooling everyone's channel trajectories at about a thousandth of the bytes, and a perfect map does no better: the gap to 1.00 is the controller's. The worst agents are the same agents in all three rows (point quadrant 3 in seed 1: 0.60 merged, 0.46 pooled, 0.40 oracle), which says the same thing per agent.
- **Low-volume fault.** A sender that invents 5 percent extra edges (2 among about 40) has a violation rate under tau = 0.35 and is trusted in every seed on both mazes (flag list above: empty). Its edges enter the map and cost 0.2 to 0.3 (0.89 to 0.71 / 0.62 on point, 0.96 to 0.66 / 0.63 on ant); at 10 percent the cost is about 0.5, with or without the rule. One false edge across a wall sits on the shortest path of several tasks, and the controller runs at the wall until timeout. The server cannot catch this fault from the maps alone. The claim of section 7 is narrowed accordingly: the rule catches senders whose share of unsupported edges is large, when each region has at least two other senders.
- **Receiver verification.** On point it repairs the fleet: 0.95 (worst 0.66 and 0.76) under both faults, above the clean merged map's 0.89. On ant it hurts: 0.77 clean, 0.80 and 0.76 under the faults, against 0.96 merged. The per-agent pruned-edge counts explain it: point agents prune 0 to 17 edges, ant agents 5 to 46. The stall trigger (three times the first edge's cost, at least 40 steps) was fixed from one point smoke run and never tuned; the ant executes hops more slowly and its planned distance stalls on real edges, so real edges are dropped and paths are lost. It also costs on a clean point map (0.85, one agent at 0.14 after pruning 8 edges). This is a first repair that works for one body and not the other. A body-aware patience (scaled by the agent's measured hop time) is the obvious next step and is not done.
- **Shifted sender.** Receiver 2 reports its nodes 3 units off along x. The plain union glues its region to the wrong place (0.79 point, 0.78 ant). The strict rule flags receiver 2 in every seed on both mazes and recovers 0.84 (point, worst 0.34) and 0.94 (ant, worst 0.84); the shifted agent itself still has to plan on a map in which its own nodes are gone, which is the residual loss.
- **Channel noise.** Sigma 0.5 (about a third of the radius): 0.95 point, 0.86 ant, no loss. Sigma 1.0 (about the radius): 0.50 and 0.45. Sigma 2.0: 0.39 and 0.19. Nodes blur across walls and the planner's reading of its own position jumps between nodes. The method needs localisation agreement well under the cover radius; that is the quantitative form of the shared-frame assumption.

## 8. What crosses the server

Medium point, same split and seeds (3 seeds, 10 episodes); `region_rel/{alone,alone_xy,fedavg_high,fedavg_high_xy,qavg,teach,share_states,pooled}_s*.json` (last eval), `graph_single_src*`, `graph_agraph_v3_s*`, `graph_pooledgraph_s*`.

| Method | What crosses | Bytes per agent per round | Fleet | Worst agent |
| --- | --- | --- | --- | --- |
| Alone | nothing | 0 | 0.10 | 0.00 |
| Alone, high level over the channel only | nothing | 0 | 0.09 | 0.00 |
| Average the value head (QAvg-style, reimpl.) | parameters | 4.2 MB | 0.07 | 0.00 |
| Average the high-level policy (PAvg-style, reimpl.) | parameters | 2.1 MB | 0.25 | 0.08 to 0.20 |
| Shared subgoal pool (situation, goal, subgoal triples) | triples | about 100 KB | 0.30 | 0.00 to 0.30 |
| Share channel trajectories, state only (reimpl. of trajectory pooling) | x-y runs | 800 KB | 0.41 | 0.20 to 0.40 |
| One agent's map for everyone (single-source) | one map | 1 KB | 0.41 | |
| TTGS on own data (reimpl.) | nothing | 0 | 0.39 | 0.26 to 0.30 |
| **Merged map (ours)** | maps | **0.8 to 1.0 KB** | **0.89** | **0.56 to 0.80** |
| Centralised, own policy | all data | | 0.63 | |
| Centralised + planner | all data | | 1.00 | |

The share-states baseline trains each agent's value and high-level actor on every agent's x-y runs and the low actor on its own runs only (the only ones with actions); it is noisy between evaluations (per-agent means 0.26 to 0.58 over five evals).

## 9. Fleet size

Medium point, the same 400 source trajectories split into 2 (1x2 grid), 4 (quadrants) or 6 (2x3 grid) regions, seeds 0 to 2, 50 episodes; `results/region_rel_grid{1x2,2x3}/graph_e50_point_grid*_s*` and `results/region_rel/graph_e50_point_s{0,1,2}*`. Region boxes are cells over the 0.5 to 99.5 percentile extent of the data with the outer sides open. Steps per region: 1x2 226k / 254k; quadrants 161k / 160k / 123k / 151k; 2x3 72k to 164k. Trained with `--grid RxC --n_agents N`. Mean over agents and seeds (worst agent over agents and seeds); the 4-agent row is the first 3 seeds of the main table.

{{TABLE_FLEET}}

Reading. With 2 agents each region is half the maze and the own map already covers half the tasks (0.56); the merged map adds the other half (0.89, worst agent 0.76). With 6 agents each region is small, the own map is worth less (0.43) and the single-source map less still (0.32); the merged map is the only arm that works, at 0.81, and the merged graph has one component in every seed (37 to 40 nodes). The worst agent falls to 0.20 (seed 2, the fourth region, 0.60 and 0.76 in the other seeds): six smaller datasets train six weaker controllers, and the alone and direct rows fall too, so the loss at 6 is the controllers' and not the merge's. Per-agent values: seed 0: 0.80, 1.00, 0.80, 0.60, 0.99, 0.80; seed 1: 0.80, 1.00, 0.99, 0.76, 1.00, 0.60; seed 2: 0.60, 1.00, 0.78, 0.20, 1.00, 0.80. The trend is the expected one and the method does not break at 6; we have no run beyond 6 agents.

## 10. Baselines: federated, per-agent graph, stock OGBench

Federated (Section 8): PAvg / QAvg-style averaging (Jin et al., 2022, adapted; reimpl.), subgoal pool, trajectory sharing.

Per-agent graph (Section 3.8): TTGS on own data, point fleet 0.39 (0.40, 0.40, 0.37 per seed; worst 0.26 to 0.30), ant 0.08 (worst 0.00 to 0.02), large ant 0.00; final protocol 0.40 / 0.10 / 0.00. TTGS on the centralised agent: point 0.95 (0.90, 0.96, 1.00), ant 0.61 (0.56, 0.52, 0.76), large 0.33 (0.40, 0.24, 0.34); our planner on the same agents 1.00 / 0.93 / 0.93 (`graph_ttgs_*`).

Stock OGBench (public `impls/main.py`, default hyperparameters, 1M steps, 50 episodes; `results/puzzle_ref/OGBench/`): puzzle HIQL 0.16 at 1M (OGBench paper 0.17), GCIQL 0.88 (OGBench about 0.86). Stock GCIQL per band agent on the band's own data (seed 0 split; `scripts/st_puzzle_stock_bands.sh`, `st/stock_region.py`, transition counts 492k / 652k / 652k / 500k identical to the fleet agents) is running since 13:30 on 19 December and lands about 21:30. Scene: stock HIQL reference 0.55 at 100k decaying to 0.29 at 1M (seed 0; two more seeds in `logs/st/scene_ref_hiql_s{1,2}.log`). Cube: stock HIQL and GCIQL references at 500k in `logs/st/cube_ref_*`.

## 11. Negative results and scope

### 11.1 Scene: the private skill does not carry over a configuration channel

`scene-play-v0`, rooms by drawer and window state. Timeline: our room agents (HIQLXY, hand channel, 200k) 0.00 on everything (17 Dec 11:19). Stock HIQL per room and pooled, 1M (17 Dec 14:40 to 21:43), evaluated with the planner handing node exemplar states to the stock hierarchical policy: fleet 0.00 to 0.02 with every map at 100k and 1M; the centralised stock agent with the same planner at 100k 0.70 (seed 0) and 0.44 (seed 1) against 0.50 / 0.44 with its own policy, so the planner interface is sound (`scene_stock/graph_{fleet,fleet_b3,pooledgraph}[_hy]_r4_s*`). Reach of two radii fails, four works on the centralised agent. Object-local controllers (18 Dec): variant 'all' (every object hidden unless named) pooled masked 0.06 / 0.08 at 50k / 100k against 0.34 unmasked; variant 'rooms' (drawer and window hidden unless named) pooled 0.22 / 0.10; room agents alone at 200k: 0.00 to 0.04 in every variant; every fleet arm 0.00 (`scene_ol`, `scene_ol2`, `scene_ctl`). Path analysis: every task's shortest path on the merged map crosses rooms the executing agent never saw. Rule: the method needs a channel over which the private skill carries, which position and the puzzle's lights give and a configuration of distinct objects does not.

### 11.2 Large point maze: controller quality bounds the fleet

Section 4 and the appendix of the paper. Fleet 0.30 to 0.38 against 0.87 for the ant; stock budget (1000 trajectories, 1M steps) does not help: merged 0.37, with bridge 0.38, centralised own 0.35, centralised + grid planner 0.87 (`large_rel_point_1k/graph_large1k_*`). One quadrant agent scores 0.00 in two seeds of three. The point body's body-local input is velocity only, so its low actor cannot see walls.

### 11.3 Learned latent spaces do not replace the channel (stage 4)

`results/region_rep_*`. Medium point, 3 seeds, merged-map success (worst agent per seed): plain latent private phi d = 2: 0.03 (0.00 x3); plain averaged d = 2: 0.42 (0.40, 0.12, 0.00), d = 4: 0.13 (0.00 x3); metric latent d = 2, 4, 8: 0.10, 0.02, 0.09 (worst 0.00); isometry d = 2, 4: 0.02, 0.11 (worst 0.00); action-equivariance d = 2: 0.49 (0.42, 0.00, 0.60), d = 4: 0.28 (0.00, 0.04, 0.16). Reference channel map 0.89 (0.72, 0.56, 0.80). Noise controls of the same runs 0.01 to 0.21. No learned design has a worst agent above 0.60 in any seed. The argument for why this must fail is Section 12.6.

Protocol of the learned-latent runs, in full. Data: `pointmaze-medium-navigate-v0`, 400 source trajectories, four quadrant agents with margin 2 units; transitions per agent in seed 0: 161,290, 160,026, 122,754, 151,267. Training (`pilot.py`, arms `rep` = private encoder, nothing averaged; `rep_avg` = the server averages the encoder only, every 1000 steps; policies and values private): 100k gradient steps, eval every 20k, flags `--rep_dim d` plus `--metric`, `--iso 1.0` or `--equi 1.0`. The low-level actor sees the latent displacement phi(w) - phi(s) and the non-position part of the observation. Designs: plain (the encoder is trained through the value V(s, phi(g)); commits 942c08b, 6dd1f35); metric (V(s, g) = -scale * ||phi(s) - phi(g)||, so the latent is trained to be an isometry to temporal distance; commit 48142bd); isometry regulariser (MLP value kept, plus a local isometry term on phi: one step at most one latent unit, 25 steps at most 25 units, weight 1.0; commit ec24af2); action-equivariance regulariser (the one-step latent displacement is predicted from the agent's private action and proprioception, pushing phi toward a position-invariant direction field; weight 1.0; commit cd3c701). Evaluation (`graph_eval.py <dir> <seed> 100000 --rep_dim d [...] --arm_prefix rep_avg --arms own_high,agraph_local,agraph_merged`): greedy cover in the agent's own latent, radius fraction 0.5, min count 2, horizon 25, server merge radius mean, cost min, 5 tasks x 10 episodes per agent, episode cap 1000 steps. Diagnostics in the JSON: `merge_fold_nodes` (merged nodes that glue nodes of different agents more than 4 x-y units apart; x-y is used for this diagnostic only), `merge_shared_nodes`, `merge_node_xy_spread`, `agraph_merged_nopath_steps`. Findings per design: private phi, 30 / 23 / 24 of 31 / 25 / 24 shared merged nodes are folds with an x-y spread of 11.0 to 13.8 units; averaging phi removes the folds (0, 0, 2; spread 1.5 to 3.4) and lifts merged success from 0.15 (own map) to 0.42; the metric latent at d = 2 has folds 2, 1, 4 and the planner finds no path on 2,158 to 9,975 steps per agent at d = 4 and 8 (every other run has zero no-path steps); the isometry latent has folds 8, 6, 2 and spread 3.5 to 6.9 at d = 2; the equivariant latent has folds 0, 1, 0 and spread 1.4 to 1.6 at d = 2 and is the best design at 0.49, with one seed of three at 0.14 and worst agent 0.00. Files: `region_rep_d{2,4}`, `region_rep_metric_d{2,4,8}`, `region_rep_iso_d{2,4}`, `region_rep_equi_d{2,4}`, arms `rep` and `rep_avg`; the per-agent values are in the verification appendix.

### 11.4 Cube: open-table manipulation does not need the map

Section 5. Direct 0.31 = own map 0.30 = merged 0.31 with the grasp gate; centralised direct 0.61 against planner 0.59. Harmless and unnecessary.

### 11.5 Planner distillation: no gain

`region_rel/distill_v1_s*`: distilling planner targets into the private high actor (20k steps, 100k targets) gives 0.00 to 0.10 per agent against 0.00 to 0.18 undistilled. Omitted from the paper.

## 12. Theory, with proofs (unchecked by an independent reader)

Everything in this section was written by the author of the code and has not been checked by anyone else. The statements are elementary; the proofs are written in full so that a reader can check them line by line.

### 12.1 Setting and definitions for the reliability rule

- There are n senders. Each sender i sends a map M_i = (V_i, E_i, c_i): a finite set of channel points (nodes), a set of unordered node pairs (edges), and a cost per edge.
- The server merges nodes by radius: two nodes closer than r collapse into one merged node. After the merge, every sender's edge becomes an edge between merged nodes. A **merged edge** is an unordered pair (a, b) of merged nodes.
- Sender i **holds** (a, b) if it has at least one node in a and at least one node in b. Sender i **reports** (a, b) if some edge of E_i maps to (a, b). Reporting implies holding.
- A merged edge is **confirmed** if at least two senders report it, **unconfirmed** if exactly one sender reports it and at least one other sender holds it, and **single** if exactly one sender holds it.
- The **violation rate** of sender i is v_i = (number of unconfirmed edges reported by i + number of edges reported by i that touch a node held by no other sender) / (number of edges reported by i). Sender i is **untrusted** if v_i > tau, **trusted** otherwise.
- The **strict rule** outputs every merged edge that at least one trusted sender reports, with cost equal to the median of the reported costs over its reporters; it drops every edge whose reporters are all untrusted.
- A sender is **honest** if every edge it reports was traversed in its own data (a true edge). A sender is **faulty** if it may report edges it never traversed (false edges). Which senders are faulty is unknown to the server. f denotes their number.

The code implements these definitions in `AbstractGraph.merge` with `--reliable tau --reliable_strict` (commit 3283f7f and later); the audit it writes lists v_i, the untrusted set, and the dropped and kept edges by type.

### 12.2 Proposition 1 (sufficient condition)

**Assumptions.**
- (A1) Coverage: every true edge of the merged map is held by at least two honest senders and reported by at least one honest sender.
- (A2) Honest consistency: for every honest sender i, v_i <= tau.
- (A3) Faulty excess: for every faulty sender i, the number of its false edges exceeds tau times the number of edges it reports, and every false edge is held by at least one honest sender.
- (A4) No collusion: no false edge is reported by two different senders.

**Statement.** Under (A1) to (A4), the strict rule (i) marks every faulty sender untrusted and every honest sender trusted; (ii) drops every false edge; (iii) keeps every true edge; (iv) assigns to every edge reported by two or more senders a cost that lies between the minimum and the maximum of the honest reporters' costs whenever honest reporters are a majority of its reporters.

**Proof.** (i) Let i be honest. By (A2), v_i <= tau, so i is trusted. Let i be faulty and let F_i be its set of false edges. Each e in F_i is reported by i and by no other sender (A4), and is held by some honest sender (A3); hence e is unconfirmed and counts as a violation of i. So the numerator of v_i is at least |F_i|, and by (A3) |F_i| > tau times the denominator; hence v_i > tau and i is untrusted. (ii) Let e be a false edge, reported by faulty sender i. By (A4) i is its only reporter, and by (i) i is untrusted, so every reporter of e is untrusted and the strict rule drops e. (iii) Let e be a true edge. By (A1) some honest sender reports e, and by (i) that sender is trusted; the strict rule keeps every edge with a trusted reporter. (iv) The median of a multiset in which more than half of the values lie in an interval [lo, hi] lies in [lo, hi]. QED.

**Remarks on the assumptions, with the measured values that stand in for them.** (A2): measured v_i of clean senders is 0.00 to 0.12 on the point and ant mazes (10 senders, 3 seeds) and 0.00 to 0.01 on the puzzle, against tau = 0.35. (A3): measured v_i of false-edge senders at level 1.0 (as many false edges as real) is 0.53 to 0.63 (point), 0.49 or more (puzzle); of jittered senders 0.61 to 0.69. So the margin on each side of tau is at least 0.14. (A4): the first version of the rule did not enforce the equivalent of (A4) on the output side (it trusted any edge with two reporters), and two faulty senders in one quadrant confirmed each other: success 0.58 (point) and 0.31 (ant) against 0.94 and 0.96 strict. (A1) is the overlap the merge needs anyway; it is also the assumption Proposition 2 shows to be necessary.

### 12.3 Proposition 2 (impossibility)

**Statement.** Let the server's output be any deterministic function of the messages (M_1, ..., M_n). (a) Suppose an edge e is held by a set S of senders and the faulty senders among S number at least |S| / 2. Then there exist two worlds with identical messages in one of which e is true and reported by the honest holders, and in the other e is false and reported by the faulty holders; the output is the same in both worlds and wrong in one. (b) Suppose a true edge e is held by exactly one sender i. Then there is a world with identical messages in which e is false; any output that keeps e is wrong in that world and any output that drops e is wrong in this one. Consequently (A1) is necessary for any rule that is correct on every true edge, and no rule is correct when the faulty senders are at least half of the holders of some edge.

**Proof.** (a) Partition S into H (honest) and F (faulty) with |F| >= |H|. World 1: e is true; the senders in H report it; the senders in F do not report it. World 2: e is false; pick a subset F' of F with |F'| = |H|, let the senders in F' report e (a faulty sender may report any edge between its nodes) and relabel: swap the identities of the senders in F' with those in H. Both worlds produce the same multiset of messages (the same maps, up to the names of the senders, which carry no information because honesty is not observable). A deterministic function of the messages therefore gives the same output; in World 1 the correct output keeps e, in World 2 it drops e. (b) Let i be the only holder of e. World 1: e is true and i reports it. World 2: i is faulty and e is false; i reports it. Messages are identical. QED.

### 12.4 Proposition 3 (clean-case cost)

**Statement.** Suppose no sender is faulty and (A2) holds. Then the strict rule flags no sender, and the edges it drops are exactly the unconfirmed edges whose single reporter is untrusted, which under (A2) is the empty set; the only edges it can lose relative to the plain union are edges that honest senders disagree about, whose share of all reported edges is at most the maximum honest violation rate.

**Proof.** With no faulty sender every sender is honest, so by (A2) every v_i <= tau and every sender is trusted. The strict rule keeps every edge with a trusted reporter, that is, every reported edge. Costs change from the minimum over senders to the median over reporters. QED.

**Measured.** Zero faulty senders: point 0.89 plain against 0.93 strict; ant 0.93 against 0.94; puzzle 0.98 against 0.98 (`graph_rel_base*`, `graph_puzzle_rel_base*`). The median cost is the only change and it does not hurt.

### 12.5 The merge as the pooled-data estimate

**Setting.** Fix a common node set Z. Agent i observes n_i(z, z') transitions from node z to node z' with step counts s_i(z, z', k), k = 1..n_i(z, z'). The pooled estimate treats all agents' transitions as one data set.

**Statement.** (a) The pooled transition frequency P(z' | z) = sum_i n_i(z, z') / sum_i n_i(z) equals the count-weighted average of the local frequencies P_i(z' | z) = n_i(z, z') / n_i(z) with weights n_i(z) / sum_j n_j(z). (b) The pooled mean step cost of edge (z, z') equals the n_i(z, z')-weighted average of the local mean costs. (c) The pooled rule "an edge exists if seen at least m times" equals "the sum of the local counts is at least m"; a server that receives counts recovers it exactly, a server that receives only locally thresholded edge lists does not (an edge seen once by each of two agents is dropped by both).

**Proof.** (a) sum_i n_i(z) P_i(z' | z) / sum_j n_j(z) = sum_i n_i(z, z') / sum_j n_j(z) = P(z' | z). (b) The pooled mean is sum_i sum_k s_i(z, z', k) / sum_i n_i(z, z') = sum_i n_i(z, z') m_i(z, z') / sum_i n_i(z, z') where m_i is the local mean. (c) Immediate. QED.

**What the code does instead, and why it does not matter here.** The message carries the median local cost and the count per edge after a local threshold of two observations; the server keeps the minimum reported cost. This is a lower envelope of local medians, not the pooled mean. The merge tests of 16 December (Section 6) show that min, hops and per-body calibrated costs change success by at most 0.04, within seed noise. Node sets: each agent's greedy cover depends on the order of its points, and the server re-covers the union of centres, so the server's node set is not the cover the pooled data would build; but every pooled point lies within r of a local centre and every local centre within r of a server node, so the server node set is a 2r-cover of the pooled data. The radius tests (min, max, mean, per receiver) show the choice does not change success.

### 12.6 Why private encoders cannot be aligned without shared experience

**Setting.** Agent i has a private encoder phi_i from its own observations to a latent space Z. All agents share one transition model T on Z: T(z, w) predicts the next latent from the current latent z and a private input w (action or proprioception). Agent i's data constrains phi_i only through the loss of T on its own transitions, L_i(phi_i) = sum over its transitions (o, w, o') of loss(T(phi_i(o), w), phi_i(o')). Let G be the set of maps g on Z that commute with T: T(g z, w) = g T(z, w) for all z and the w that occur. For a displacement model (next latent = z + delta(w)) G contains every translation of Z; if the model is also direction-blind, every rigid motion.

**Statement (non-identifiability under disjoint experience).** If no observation occurs in two agents' data, and the agents share no anchor (no observation whose latent is fixed for two agents), then for every choice of g_1, ..., g_n in G the encoders g_i phi_i achieve exactly the same losses as phi_i, agent by agent, and the server receives maps M_i each equal to the true map moved by g_i. Nothing the server receives distinguishes the two cases, so the relative placement of the agents' regions in Z is not identifiable.

**Proof.** L_i(g_i phi_i) = sum loss(T(g_i phi_i(o), w), g_i phi_i(o')) = sum loss(g_i T(phi_i(o), w), g_i phi_i(o')). If the loss is invariant under G (true for a translation-invariant loss such as the squared distance between z and z' when G is the translations or rigid motions), this equals L_i(phi_i). Because no term of any L_j involves phi_i for j != i, the tuple (g_1 phi_1, ..., g_n phi_n) is optimal whenever (phi_1, ..., phi_n) is. The map M_i is built from phi_i's values on agent i's own data and transforms by g_i. QED.

**What breaks the symmetry.** An anchor shared by agents i and j forces g_i = g_j on that pair (for translations, one shared point; for rigid motions in d dimensions, d points in general position); a connected overlap graph then forces one common g, and one absolute anchor fixes it. A shared encoder applied by every agent to the same kind of observation is the strongest anchor: phi_i = phi_j on every input. That is why averaging the encoder across the four point agents (which all read the same sensor) removed the folds in the learned-latent experiment (Section 11.3), and why it cannot be done across bodies with different sensors. If T itself is not invariant under G (walls, one-way doors, absolute features), G is smaller and the local shape of a region can locate it; that is the asymmetric gridworld case of the project's earliest tabular study (alignment 99 percent), and the symmetric gridworld (chance) is the counterexample.

**Consequence for the method.** With disjoint regions, private sensors and no anchors, a learned shared latent cannot be aligned; a given channel is an anchor at every point. This is the argument for Section 3's design choice and the explanation of Section 11.3's numbers.

### 12.7 What the bridge assumes

The bridge adds an edge between the closest nodes of two disconnected parts when their channel distance is at most beta r, with cost beta times the mean edge cost. It assumes that the straight line between the two nodes is traversable by the controller. A bridge across a wall is a false edge of the server's own making: the planner issues a subgoal the controller cannot reach and the episode fails by timeout rather than by "no path". The overlap sweep (Section 6) measures the net effect: regions that only touch, 0.40 without and 0.71 with the bridge; large ant 0.79 and 0.87. No bridge in the large ant runs crossed a wall (no-path steps and episode lengths in the logged files; the two bridges of seed 0 are drawn in the paper's Figure 2).

## 13. Everything that did not work, in order

1. 14 to 15 Dec: tabular gridworld subgoal teaching (the project's origin): results depended on hierarchy, not federation; dropped.
2. 15 Dec: trajectory-end bug (OGBench marks the last two states terminal; `n_traj` was halved); fixed, all later runs correct.
3. 16 Dec: grid-cell maps on the ant (0.72) below the learned cover (0.94); learned cover adopted.
4. 16 Dec: merge-rule variants all within noise; "the merge is easy on mazes" recorded.
5. 16 to 17 Dec: four learned latent spaces fail (Section 11.3); stage 4 stopped by owner decision.
6. 17 Dec: first reliability rule fails with colluding senders (0.58 / 0.31); strict rule written.
7. 17 Dec: large point maze stays at 0.37 with 2.5x data and 5x steps; appendix.
8. 17 to 18 Dec: scene fails in every variant (Section 11.1); limitation.
9. 18 Dec: cube planner handover fails without a grasp gate; with the gate, direct = merged (Section 11.4); scope result.
10. 18 Dec: puzzle radius bug (259 nodes) and reach bug (0.20); fixed the same evening; puzzle passes both declared pass marks (centralised planner within 0.1 of 1.00; fleet merged above 0.8).
11. 18 Dec: masked pooled own policy on puzzle 0.00 (continuous predicted lights rarely cross the naming threshold); unmasked 0.62 reported as the centralised own-policy number.
12. 19 Dec: 8-seed queue started an hour early because its wait condition matched an older log line; no effect on results (verified), owner informed.

## 14. Reproducibility: commands, commits, compute

Repository `subgoal_teaching` (git). Key commits: 4075f55 subgoal graph; 114a72c merge tests; 4cc55f4 / 3283f7f reliability rule and strict variant; 964c109 grasp gate; 85cbcee puzzle; 4d5756b grid split and merge-rule baselines; f91c6fd TTGS and aggregation; stock_region.py (19 Dec). Scripts under `~/next_work/scripts/st_*.sh`; each log starts with the command, commit and start time.

Commands (from outside the data folders, `python3 -I`; the verification appendix prints the exact command of every cited file):
- Train region agents: `pilot.py alone <seed> --env <env> --split region --n_traj 400 --margin 2.0 --rel_low --steps <N> --save --out <dir>` (puzzle adds `--domain puzzle --n_traj 1000 --margin 1 --event_eps 0.5 --event_max 50 --obj_local all`); pooled: `pilot.py pooled <seed> ...`.
- Evaluate: `graph_eval.py <dir> <seed> <step> --rel_low --episodes 50 --env <env> --arms own_high,direct,agraph_local,agraph_single,ttgs_own,agraph_merged [--bridge 3.0] [--extra <fault spec> --reliable 0.35 --reliable_strict] [--merge_rule vote|krum|weight --krum_f k] [--grid RxC --n_agents N]`.
- Aggregate: `aggregate.py '<pattern with {s}>' --seeds 0-7 --ref agraph_merged`.
- Stock references: `ext/ogbench/impls/main.py` with `hyperparameters.sh` settings; per-band: `st/stock_region.py --band b -- <main.py flags>`.

Compute: 4 x RTX A5000. Training per agent: 50 min (medium point 100k), 3 to 5 h (ant 300k), 50 min to 2 h (puzzle 200k). Evaluation on CPU: 2 to 30 min per arm per fleet at 10 episodes, five times that at 50. The final-protocol pass: about 40 GPU-hours training (seeds 3 to 7 plus the fleet-size runs) and about 30 CPU-hours evaluation.

## 15. Open items at the time of writing (19 Dec 2026, evening SGT)

1. 50-episode evaluation: regenerated into section 4 and the per-seed table by `make_tables.py` when all 70 runs are in (the table states the seed count per row).
2. Stock GCIQL per band agent on the puzzle (section 10): the per-band number is inserted when the 1M-step evaluation lands.
3. Section 7a runs: 78 CPU evaluations (`scripts/st_reviewer_batch.sh`, `st_reviewer_batch2.sh`), inserted by `build_report.py` from `gen/table_rev.tex`.
4. Not done and not claimed: no result without a shared frame (section 12.6 says why we expect none without anchors); no fleet larger than 6 agents; no new environment beyond the four reported; the controller's generalisation is measured by the direct and own-map arms only, not degraded gradually.
5. Owner checks: the three propositions in section 12; every citation in `refs.bib`; the author list.
6. ICML 2027 style file: the draft uses the ICML 2026 kit; swap when the 2027 kit is released. The PDF is rendered through HTML (`tex2html.py`) because this machine has no TeX; compile with `latexmk -pdf main.tex` where TeX Live is available.

---

<!-- VERIFICATION APPENDIX (generated, gen/report_data.md) is appended here by build_report.py -->
