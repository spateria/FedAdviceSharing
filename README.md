# FedAdviceSharing

Research record of a federated abstract world model: agents with different bodies share lessons as hop costs between abstract states, and a server composes them by shortest paths. Benchmark: OGFleet (ten OGBench fleets and two own two-door tasks). Paper target: ICML 2027.

Start with `STATUS.md` (newest entry first), then `docs/RESEARCH_DIRECTIONS_reasoning.md`, `docs/HANDOVER_subgoal_teaching.md`, `docs/HANDOVER_federation_growth.md`, `docs/DESIGN_learned_channel_2026-12-26.md`. The paper source is `docs/paper/`. A full progress page is in `docs/progress_artifact/`. `SETUP.md` says what a new machine needs beyond the repository (environments, OGBench code, datasets, 40 GB of checkpoints).

Layout: `subgoal_teaching/` (code `st/`, results JSON under `results/`; model checkpoints are not in the repo), `fed_growth/` (safe admission in a growing federation), `scripts/` (launchers; every run is logged in `logs/st/`), `cross_team/`. Branches `ogfleet`, `doors`, `possible-only`, `withhold` hold the code variants that ran from git worktrees; `ogfleet` is the current development branch of `subgoal_teaching/st/`. The two subfolders were merged in with their full commit history (subtree merge); to bring new commits from the nested repos, fetch `./subgoal_teaching master` and `git merge -s subtree`.

Run scripts as `python3 -I <script> <root> ...` from outside the data folders. Every number in `STATUS.md` comes from a logged JSON.
