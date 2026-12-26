#!/bin/bash
# Scene hand-channel test: channel = effector xyz + objects (10-d). Pooled reference, 200k steps, eval every 50k.
# GPU 0: seed 0, HIQL goals; GPU 1: seed 0, event goals 0.5/50; GPU 2: seed 0, event goals 1.0/100 (100k); GPU 3: seed 1, HIQL goals.
# Compare with the object channel: rel_low 0.00-0.04, event goals 0.06-0.12, full-state low actor 0.20-0.24. Usage: scripts/st_scene_hand.sh
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); mkdir -p logs/st
run() { gpu=$1; arm=$2; seed=$3; ev=$4; steps=$5; sfx=""; [ -n "$ev" ] && sfx=_e$(echo $ev | cut -d/ -f1); out=~/next_work/subgoal_teaching/results/scene_hand$sfx; mkdir -p $out; log=logs/st/scene_hand${sfx}_${arm}_s${seed}.log
        evargs=""; [ -n "$ev" ] && evargs="--event_eps $(echo $ev | cut -d/ -f1) --event_max $(echo $ev | cut -d/ -f2)"
        cmd="pilot.py $arm $seed --domain scene --chan hand --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low $evargs --steps $steps --eval_every 50000 --episodes 10 --save --out $out"
        echo "start $(date -Is) commit $C gpu $gpu: $cmd" > $log; CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/$cmd >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C
setsid nohup bash -c "run 0 pooled 0 '' 200000" > /dev/null 2>&1 &
setsid nohup bash -c "run 1 pooled 0 0.5/50 200000" > /dev/null 2>&1 &
setsid nohup bash -c "run 2 pooled 0 1.0/100 100000" > /dev/null 2>&1 &
setsid nohup bash -c "run 3 pooled 1 '' 200000" > /dev/null 2>&1 &
sleep 1; echo "launched $(date -Is)"
