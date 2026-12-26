#!/bin/bash
# Puzzle-4x5 training (2026-12-23, owner: all benchmark results by 26 Dec): waits for the OGBench download, then runs scripts/jobs_p45_train.txt (alone + pooled, seeds 0-2, 200k, the 4x4 recipe) with 3 slots.
cd ~/next_work; until [ -f ~/.ogbench/data/puzzle-4x5-play-v0.npz ] && [ -f ~/.ogbench/data/puzzle-4x5-play-v0-val.npz ] && ! pgrep -f "make_env_and_datasets('puzzle-4x5" > /dev/null; do sleep 60; done
echo "dataset ready $(date -Is)"; mkdir -p subgoal_teaching/results/puzzle45_rel_ev_ol
bash scripts/st_queue_run.sh scripts/jobs_p45_train.txt 3 p45
