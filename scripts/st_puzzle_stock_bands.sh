#!/bin/bash
# Owner approval 2026-12-19 12:00: stock GCIQL (impls/main.py, alpha 1.0, the strongest OGBench method on puzzle: 0.88 with the full dataset) trained on each band
# agent's own region data (same split as the seed-0 fleet: split seed 0, 1000 source trajectories, margin 1), 1M steps, eval every 200k at 50 episodes, one band per GPU.
# Commit a6f216a. The fair flat baseline for the fleet row of Table 1.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
for b in 0 1 2 3; do log=logs/st/puzzle_stock_gciql_band${b}_s0.log; echo "start $(date -Is) commit a6f216a gpu $b: stock_region.py band $b gciql alpha 1.0 1M" > $log
  CUDA_VISIBLE_DEVICES=$b setsid nohup bash -c "$PY -I subgoal_teaching/st/stock_region.py --band $b --split_seed 0 --n_traj 1000 --margin 1 -- --env_name=puzzle-3x3-play-v0 --agent=agents/gciql.py --agent.alpha=1.0 --train_steps=1000000 --eval_interval=200000 --eval_episodes=50 --video_episodes=0 --seed=0 --run_group=puzzle_stock_gciql_band$b --save_dir=$HOME/next_work/$R/puzzle_stock_bands; echo end $(date -Is)" >> $log 2>&1 &
done; sleep 1; echo launched
