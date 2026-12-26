#!/bin/bash
# Scene event-goal test (owner-free gate, small): does the relative-channel low actor work once its goals are object events?
# Pooled reference, seed 0, 100k steps, eps/max = 0.5/50 (GPU 0), 1.0/100 (GPU 1), 0.25/30 (GPU 2); alone (room split) eps 0.5/50, 200k on GPU 3.
# Compare with pooled rel_low 0.00-0.04 (200k and 1M) and pooled without rel_low 0.20/0.24 at 50k/100k. Usage: scripts/st_scene_event.sh
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); mkdir -p logs/st
run() { gpu=$1; arm=$2; seed=$3; eps=$4; mx=$5; steps=$6; out=~/next_work/subgoal_teaching/results/scene_event_e$eps; mkdir -p $out; log=logs/st/scene_ev${eps}_${arm}_s${seed}.log
        cmd="pilot.py $arm $seed --domain scene --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low --event_eps $eps --event_max $mx --steps $steps --eval_every 50000 --episodes 10 --save --out $out"
        echo "start $(date -Is) commit $C gpu $gpu: $cmd" > $log; CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/$cmd >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C
setsid nohup bash -c "run 0 pooled 0 0.5 50 100000" > /dev/null 2>&1 &
setsid nohup bash -c "run 1 pooled 0 1.0 100 100000" > /dev/null 2>&1 &
setsid nohup bash -c "run 2 pooled 0 0.25 30 100000" > /dev/null 2>&1 &
setsid nohup bash -c "run 3 alone 0 0.5 50 200000" > /dev/null 2>&1 &
sleep 1; echo "launched $(date -Is)"
