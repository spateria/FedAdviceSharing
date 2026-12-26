#!/bin/bash
# Giant ant maze controllers (new benchmark, paper 1; subgoal_teaching commit 88b976d): recipe of st_large_train.sh (quadrants at centre 26,18, margin 2,
# 400 source trajectories, 300k steps, eval every 100k, params saved), 2 agents per process. Seeds 0-2: alone on GPU = seed, pooled after on the same GPU.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; out=~/next_work/subgoal_teaching/results/giant_rel_ant; mkdir -p $out
run() { gpu=$1; arm=$2; seed=$3; extra=$4; tag=$(echo "$extra" | tr -d ' -,'); log=logs/st/giant_ant_${arm}_s${seed}${tag:+_$tag}.log
        echo "start $(date -Is) commit 88b976d gpu $gpu: pilot.py $arm $seed --env antmaze-giant-navigate-v0 --split region --n_traj 400 --margin 2.0 --rel_low --steps 300000 --eval_every 100000 --save --out $out $extra" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed --env antmaze-giant-navigate-v0 --split region --n_traj 400 --margin 2.0 --rel_low --steps 300000 --eval_every 100000 --save --out $out $extra >> $log 2>&1; echo "end $(date -Is)" >> $log; }
for s in 0 1 2; do ( run $s alone $s '--quadrants 0,1' & run $s alone $s '--quadrants 2,3' & wait; run $s pooled $s '' ) & done; wait; echo "ALL DONE $(date -Is)"
