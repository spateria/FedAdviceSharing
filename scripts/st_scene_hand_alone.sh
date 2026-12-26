#!/bin/bash
# Scene alone agents with the hand channel (room split, 4 agents, margin 0.5, 200k steps), seeds 0-2 on GPUs 0-2, and the pooled
# reference seed 2 on GPU 3; each waits for the pilot run now on its GPU to exit. Usage: scripts/st_scene_hand_alone.sh
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); mkdir -p logs/st
run() { gpu=$1; arm=$2; seed=$3; waitpid=$4; while kill -0 $waitpid 2>/dev/null; do sleep 30; done
        out=~/next_work/subgoal_teaching/results/scene_hand; mkdir -p $out; log=logs/st/scene_hand_${arm}_s${seed}.log
        cmd="pilot.py $arm $seed --domain scene --chan hand --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save --out $out"
        echo "start $(date -Is) commit $C gpu $gpu: $cmd" > $log; CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/$cmd >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C
setsid nohup bash -c "run 0 alone 0 1627942" > /dev/null 2>&1 &
setsid nohup bash -c "run 1 alone 1 1627961" > /dev/null 2>&1 &
setsid nohup bash -c "run 2 alone 2 1627960" > /dev/null 2>&1 &
setsid nohup bash -c "run 3 pooled 2 1627954" > /dev/null 2>&1 &
sleep 1; echo "queued $(date -Is)"
