# OGFleet: the full protocol

`README.md` is the short version. The paper releases the following as a benchmark for the lesson sharing problem: agents with private bodies, private controllers and private data from one region each must reach goals anywhere, including regions they never saw, by exchanging through a server only messages another agent can act on without the sender's body, data or parameters. Composition in a shared situation channel (the federated abstract world model) is the approach the paper tests; the benchmark is open to methods that do not use a channel.

## Settings

| Setting | OGBench dataset | Channel | Split (4 agents) | Source trajectories | Training steps | Checkpoint dir |
| --- | --- | --- | --- | --- | --- | --- |
| Medium point | pointmaze-medium-navigate-v0 | x-y | quadrants, margin 2 units | 400 | 100k | `results/region_rel` |
| Medium ant | antmaze-medium-navigate-v0 | x-y | quadrants, margin 2 | 400 | 300k | `results/region_rel_ant` |
| Medium humanoid | humanoidmaze-medium-navigate-v0 | x-y | quadrants, margin 2 | 400 | 500k | `results/region_rel_humanoid` |
| Medium ant, stitch data | antmaze-medium-stitch-v0 | x-y | quadrants, margin 2 | 2000 | 300k | `results/region_rel_antstitch` |
| Medium humanoid, stitch data | humanoidmaze-medium-stitch-v0 | x-y | quadrants, margin 2 | 1996 | 500k | `results/region_rel_humstitch` |
| Large ant | antmaze-large-navigate-v0 | x-y | quadrants, margin 2 | 400 | 300k | `results/large_rel_ant` |
| Giant ant | antmaze-giant-navigate-v0 | x-y | quadrants, margin 2 | 400 | 300k | `results/giant_rel_ant` |
| Puzzle 3x3 | puzzle-3x3-play-v0 | 9 lights | bands by lights on (0-3, 4, 5, 6-9), margin one light | 1000 | 200k | `results/puzzle_rel_ev_ol` |
| Puzzle 4x4 | puzzle-4x4-play-v0 | 16 lights | bands by lights on, margin one light | 1000 | 200k | `results/puzzle44_rel_ev_ol` |
| Puzzle 4x5 | puzzle-4x5-play-v0 | 20 lights | bands by lights on, margin one light | 1000 | 200k | `results/puzzle45_rel_ev_ol` |
| Cube (scope) | cube-single-play-v0 | cube x-y-z | strips along the table | 1000 | 200k | `results/cube_rel_ev` |
| Scene (limitation) | scene-play-v0 | drawer and window state | rooms by configuration | 1000 | 200k | see `docs/HANDOVER_subgoal_teaching.md` |

Private bodies: the action space is permuted per agent (`regions.action_map`); the mixed fleet puts two point and two ant agents in one maze. The centralised agent is trained on the union of the four regions' source trajectories with the same recipe (`pooled_s<seed>_a0_step<step>.msgpack`).

## Stages and scripts

1. Training (private, per agent): `st/pilot.py` trains HIQL with the relative-channel low actor for each region and for the pooled agent. Run as `python3 -I st/pilot.py <results dir> <seed> ...`
2. Map composition and evaluation: `st/graph_eval.py <results dir> <seed> <step> --arms ...`. Arms: `own_high` (alone), `direct` (goal's channel value to the low actor, no map), `agraph_local` (own map), `agraph_single` (one agent's map for all), `agraph_merged` (merged map; `--bridge 3` adds the bridge), `ttgs_own` (reimplemented per-agent value graph), `agraph_pooledmap`, `oracle`, `agraph_verify`; faulty senders via `--extra`, the reliability rule via `--reliable --reliable_strict`; private coordinates via `--private_frame`.
3. Value composition and evaluation: `st/vstitch.py <seed> --arms ...` (mazes) and `st/vstitch_puzzle_n.py <seed> --arms ...` (puzzles). Arms: `vlocal` (own value), `vgraph` (Dijkstra over the fleet's one-hop table on the named points, no network; SoRB-style), `vstitch` (federated: one-hop tables chained through bridge points, one network), `vcentral` (pooled agent's value, same readout), `vcstitch` (pooled table chained the same way), `vcfit`, `vtable`, `vhybrid` (map within the value gate, else `vstitch`), `vmap` (value map: one-hop table where an agent covers both ends, else the one-hop network, edges within reach, Dijkstra readout; `--est value|data|both`; 2026-12-23, under test). Puzzle flags used in the paper: `--gfeat xor --fit_on onehop --cands flips`. Readout per body is in `docs/NOTES_value_stitching.md`.
4. Tables: `docs/paper/make_tables.py` (maps) and `docs/paper/make_stitch_tables.py` (values, giant, 4x4) read the JSON and write `docs/paper/gen/*.tex`.

Every run logs its command, git commit, seed and start time at the top of its log and writes JSON next to the checkpoints or under `results/vstitch/`.

## Reporting rules (a method enters the benchmark by following them)

1. Name what crosses the server, in bytes per agent per round.
2. Report the centralised agent first: its own policy, and its value or map under the same readout or planner as the fleet.
3. Evaluate every agent on the full task set of the environment (five OGBench tasks), 50 episodes per task; report the fleet mean and the worst agent over agents and seeds.
4. Pair every sharing arm with its noise control on the same agents and seeds: alone, and the agent's own map or own value without the server.
5. Mark reimplemented baselines as reimplementations. Report failures (seeds, tasks, bodies) as they are.
6. Report where the gain lands: success split by whether the task's goal (and start) lies in the agent's own region (`st/region_split.py`, writes `results/vstitch/region_split.json` and `docs/paper/gen/table_split.tex`). A method that only helps on routes through other regions and one that helps inside the agent's own region are different results.

## Known ceilings

Puzzle 4x4: the data visits 23400 of 65536 boards; four of the five evaluation goals and one start are never visited, so no map of observed transitions holds a path for any task (`st/p44_map_ceiling.py`, `results/vstitch/map_ceiling_4x4.json`). Any map arm scores 0.00 there by construction; the value arms are the test.

## Methods compared so far (paper, appendix table "Methods compared on the benchmark")

Settings: P medium point, A medium ant, H medium humanoid, L large ant, G giant ant, 3 puzzle 3x3, 4 puzzle 4x4, M mixed point and ant fleet. (r) = reimplementation.

| Group | Method | What crosses the server | Settings |
| --- | --- | --- | --- |
| No sharing | alone (own HIQL policy) | nothing | P A H L G 3 4 M |
| No sharing | direct goal (own controller, goal as subgoal) | nothing | P A H L 3 4 |
| No sharing | own map | nothing | P A H L G 3 4 M |
| No sharing | own value under the readout | nothing | P A |
| Sharing baselines | Dijkstra over the fleet's one-hop table, no network (SoRB-style) | one-hop estimates on named points | P A |
| No sharing | TTGS on own data (Opryshko et al. 2026) (r) | nothing | P A L |
| No sharing | stock GCIQL per region (OGBench code) | nothing | 3 |
| Centralised | pooled agent: own policy; with our planner; with TTGS (r) | all data | P A H L G 3 4 (TTGS P A L) |
| Centralised | pooled agent: own value; chained; fitted only | all data | P A 3 4 (fitted only P) |
| Centralised | map from pooled channel trajectories; oracle maze map | channel trajectories; the maze | P A |
| Centralised | stock HIQL and GCIQL (OGBench code) | all data | 3 |
| Sharing baselines | average the value head (QAvg-style) (r); average the high-level policy (PAvg-style) (r) | parameters | P |
| Sharing baselines | shared pool of (situation, goal, subgoal) triples | triples | P |
| Sharing baselines | share channel trajectories, state only | channel trajectories | P |
| Sharing baselines | one agent's map for all (single source) | one map | P A H L G 3 4 |
| Sharing baselines | planner distillation into the own policy | map, then nothing | P |
| Sharing baselines | merge by majority vote; Multi-Krum (r); credibility weight | maps | P A (faulty senders) |
| This paper | merged map; with bridge | maps, 1 to 3 KB | P A H L G 3 4 M |
| This paper | merged map with the reliability rule | maps | P A 3 (faulty senders) |
| This paper | merged map from private frames (alignment) | finer maps and probes | P A (L map only) |
| This paper | value map (value estimator, planner readout; proposed) | one-hop estimates on covered situations | 3 4 (P A running) |
| This paper | stitched value (global fit, greedy readout) | one-hop estimates on named points | P A 3 4 |
| This paper | hybrid (map by coverage test, else stitched value; ablation) | both | 3 4 |

Gaps a reviewer will see: the parameter-averaging, triple-pool and trajectory-sharing baselines are on the medium point maze only (3 seeds, 10 episodes); the value arms are 3 seeds; no method without a channel has been run.

## What a new environment needs

One adapter file next to `st/regions.py`, `st/puzzle_regions.py`, `st/cube_regions.py`, `st/scene_regions.py`, with: the channel function `channel(obs)` in shared units; the region split (`*_region_runs`: contiguous runs of the source trajectories inside region j widened by a margin); the controller's reach in the channel (a hop radius or one event), which also sets the readout's candidates; and any invariance of the channel the value may use, declared in the paper. Training (`pilot.py`), map merge and evaluation (`graph_eval.py`) and value composition (`vstitch*.py`) do not change. Done once as the generalisation check: humanoidmaze-medium (the maze adapter, no code change; 500k steps, 3 seeds, 50 episodes per task, 2026-12-23): centralised own policy 0.16, centralised with the planner 0.88; fleet alone 0.05, direct 0.00, own map 0.04, single map 0.01, merged map 0.77 (per seed 0.78 / 0.80 / 0.73, worst agent 0.67). Any other OGBench maze body would run the same way.
