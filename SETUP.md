# Setting up on a new machine

The repository holds code, launchers, logs, results (JSON, CSV), the paper and every design note. It does not hold the trained agents, the datasets or the Python environments. The list below is what a new machine needs, in order.

## 1. Clone

```
git clone https://github.com/spateria/FedAdviceSharing.git next_work
cd next_work
```

Code variants that ran from git worktrees live on branches: `ogfleet` (current development of `subgoal_teaching/st/`, the branch the launchers run), `doors`, `possible-only`, `withhold`. Recreate the worktrees the launchers expect:

```
git worktree add ogfleet ogfleet
git worktree add ogfleet_doors doors
```

Launchers run `ogfleet/st/<script>.py` with `OGFLEET_ROOT=$PWD/subgoal_teaching`, so data and results are read from `subgoal_teaching/` while the code comes from the worktree.

## 2. Python environments

`envs/fst_conda.yml` and `envs/fst_pip_freeze.txt` are exports of the `fst` environment used for every run (Python 3.10, jax 0.6.2 with CUDA 12, flax 0.10.7, optax 0.2.9, mujoco 3.17.0, ogbench 1.2.2, gymnasium 1.4.0). Driver on the old machine: NVIDIA 570, RTX A5000.

```
conda env create -n fst -f envs/fst_conda.yml
```

`envs/tex_conda.yml` is the `tex` environment (tectonic) for building the paper.

## 3. OGBench implementation code

`subgoal_teaching/ext/` is not in the repository. Clone upstream OGBench at the commit used, with no local changes:

```
git clone https://github.com/seohongpark/ogbench.git subgoal_teaching/ext/ogbench
git -C subgoal_teaching/ext/ogbench checkout 6eda274
```

`st/` imports `ext/ogbench/impls` (HIQL agent and dataset utilities).

## 4. Datasets

OGBench datasets (5.2 GB for the settings used: pointmaze and antmaze medium, large, giant, stitch, humanoidmaze, puzzle 3x3, 4x4, 4x5, cube, scene) are public and download on first use into `~/.ogbench/data`. On the old machine that path is a symlink to `subgoal_teaching/data/ogbench`; do the same or let them download.

Own recordings (not public, not in the repository): `subgoal_teaching/data/bodyworld/` (344 MB, the two-door world recordings behind the ball and ant door fleets). Copy them, or regenerate with `scripts/st_bodyworld_record.sh` (needs the pooled ant and ball agents of step 3 below, about 1 hour).

## 5. Trained agents (checkpoints), 40 GB, not in the repository

Every evaluation loads `results/<setting>/alone_s<seed>_a<agent>_step<steps>.msgpack` (one HIQL agent per fleet member) and `pooled_s<seed>_a0_step<steps>.msgpack` (the centralised reference). Two ways:

- Copy from the old machine: `rsync -a old:/home/shubhamp/next_work/subgoal_teaching/results/ subgoal_teaching/results/` (40 GB; the JSON results already in the repository are overwritten by identical files).
- Retrain: the job files `scripts/jobs_*.txt` list every training as `<name> pilot.py alone|pooled <seed> --env ... --split region --save --out results/<setting>`; run a job file with `scripts/st_queue_run_ogfleet.sh <jobfile> <slots> <logprefix>`. Point agents take about 1 hour each (100k steps), ant 3 hours (300k), humanoid longer. The main settings (`region_rel`, `region_rel_ant`) are about 40 GPU-hours for seeds 0 to 2.

## 6. Learned channels (new, 26 Dec 2026)

`results/chan/chan_<tag>_s<seed>.msgpack` are the learned channels (small, trained in 5 minutes each by `st/learn_channel.py`). They are ignored like the other checkpoints; retrain with `scripts/st_chan_gate.sh` or copy them.

## 7. Rules

Read `CLAUDE.md`, then `STATUS.md` (newest entry first). Run scripts as `python3 -I <script> <root> ...` from outside the data folders. Log every run (command, commit, seed, start time, JSON) and update `STATUS.md`. Never fabricate a result; mark reimplemented baselines.
