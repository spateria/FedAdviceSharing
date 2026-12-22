# The lesson sharing benchmark (region splits of OGBench)

The paper (`~/next_work/docs/paper/main.tex`) releases the following as a benchmark for the lesson sharing problem: agents with private bodies, private controllers and private data from one region each must reach goals anywhere, including regions they never saw, by exchanging through a server only messages another agent can act on without the sender's body, data or parameters. Composition in a shared situation channel (the federated abstract world model) is the approach the paper tests; the benchmark is open to methods that do not use a channel.

## Settings

| Setting | OGBench dataset | Channel | Split (4 agents) | Source trajectories | Training steps | Checkpoint dir |
| --- | --- | --- | --- | --- | --- | --- |
| Medium point | pointmaze-medium-navigate-v0 | x-y | quadrants, margin 2 units | 400 | 100k | `results/region_rel` |
| Medium ant | antmaze-medium-navigate-v0 | x-y | quadrants, margin 2 | 400 | 300k | `results/region_rel_ant` |
| Large ant | antmaze-large-navigate-v0 | x-y | quadrants, margin 2 | 400 | 300k | `results/large_rel_ant` |
| Giant ant | antmaze-giant-navigate-v0 | x-y | quadrants, margin 2 | 1000 | 300k | `results/giant_rel_ant` |
| Puzzle 3x3 | puzzle-3x3-play-v0 | 9 lights | bands by lights on (0-3, 4, 5, 6-9), margin one light | 1000 | 200k | `results/puzzle_rel_ev_ol` |
| Puzzle 4x4 | puzzle-4x4-play-v0 | 16 lights | bands by lights on, margin one light | 1000 | 200k | `results/puzzle44_rel_ev_ol` |
| Cube (scope) | cube-single-play-v0 | cube x-y-z | strips along the table | 1000 | 200k | `results/cube_rel_ev` |
| Scene (limitation) | scene-play-v0 | drawer and window state | rooms by configuration | 1000 | 200k | see `docs/HANDOVER_subgoal_teaching.md` |

Private bodies: the action space is permuted per agent (`regions.action_map`); the mixed fleet puts two point and two ant agents in one maze. The centralised agent is trained on the union of the four regions' source trajectories with the same recipe (`pooled_s<seed>_a0_step<step>.msgpack`).

## Stages and scripts

1. Training (private, per agent): `st/pilot.py` trains HIQL with the relative-channel low actor for each region and for the pooled agent. Run as `python3 -I st/pilot.py <results dir> <seed> ...` from `~/next_work`.
2. Map composition and evaluation: `st/graph_eval.py <results dir> <seed> <step> --arms ...`. Arms: `own_high` (alone), `direct` (goal's channel value to the low actor, no map), `agraph_local` (own map), `agraph_single` (one agent's map for all), `agraph_merged` (merged map; `--bridge 3` adds the bridge), `ttgs_own` (reimplemented per-agent value graph), `agraph_pooledmap`, `oracle`, `agraph_verify`; faulty senders via `--extra`, the reliability rule via `--reliable --reliable_strict`; private coordinates via `--private_frame`.
3. Value composition and evaluation: `st/vstitch.py <seed> --arms ...` (mazes) and `st/vstitch_puzzle_n.py <seed> --arms ...` (puzzles). Arms: `vlocal` (own value), `vgraph` (Dijkstra over own one-hop table), `vstitch` (federated: one-hop tables chained through bridge points, one network), `vcentral` (pooled agent's value, same readout), `vcstitch` (pooled table chained the same way), `vcfit`, `vtable`, `vhybrid` (map within the value gate, else `vstitch`). Puzzle flags used in the paper: `--gfeat xor --fit_on onehop --cands flips`. Readout per body is in `docs/NOTES_value_stitching.md`.
4. Tables: `docs/paper/make_tables.py` (maps) and `docs/paper/make_stitch_tables.py` (values, giant, 4x4) read the JSON and write `docs/paper/gen/*.tex`.

Every run logs its command, git commit, seed and start time at the top of its log (`~/next_work/logs/st/`) and writes JSON next to the checkpoints or under `results/vstitch/`.

## Reporting rules (a method enters the benchmark by following them)

1. Name what crosses the server, in bytes per agent per round.
2. Report the centralised agent first: its own policy, and its value or map under the same readout or planner as the fleet.
3. Evaluate every agent on the full task set of the environment (five OGBench tasks), 50 episodes per task; report the fleet mean and the worst agent over agents and seeds.
4. Pair every sharing arm with its noise control on the same agents and seeds: alone, and the agent's own map or own value without the server.
5. Mark reimplemented baselines as reimplementations. Report failures (seeds, tasks, bodies) as they are.

## Known ceilings

Puzzle 4x4: the data visits 23400 of 65536 boards; four of the five evaluation goals and one start are never visited, so no map of observed transitions holds a path for any task (`st/p44_map_ceiling.py`, `results/vstitch/map_ceiling_4x4.json`). Any map arm scores 0.00 there by construction; the value arms are the test.
