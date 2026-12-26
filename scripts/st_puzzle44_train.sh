#!/bin/bash
# Puzzle-4x4 band agents (subgoal_teaching commit 836c1b0): same recipe as puzzle-3x3 (event goals 0.5/50, object-local mask, region split, margin 1, 1000 trajectories, 200k, params saved).
# alone seeds 0-2 on GPUs 0-2, pooled seeds 0-2 on GPU 3 in sequence. Output results/puzzle44_rel_ev_ol.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results/puzzle44_rel_ev_ol
COMMON="--domain puzzle --env puzzle-4x4-play-v0 --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 100000 --episodes 10 --save --event_eps 0.5 --event_max 50 --obj_local all"
run() { gpu=$1; arm=$2; seed=$3; log=logs/st/puzzle44_${arm}_s${seed}.log; echo "start $(date -Is) commit 836c1b0 gpu $gpu: pilot.py $arm $seed $COMMON --out $R" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed $COMMON --out $R >> $log 2>&1; echo "end $(date -Is)" >> $log; }
run 0 alone 0 & run 1 alone 1 & run 2 alone 2 & ( run 3 pooled 0; run 3 pooled 1; run 3 pooled 2 ) & wait; echo "ALL DONE $(date -Is)"
