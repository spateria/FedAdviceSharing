#!/bin/bash
# Scene controller done properly (owner go 2026-12-17 14:30: "spend compute"). Stock OGBench HIQL recipe (hyperparameters.sh scene-play-v0: subgoal_steps 10,
# alphas 3.0, 1M steps, batch 1024), nothing of ours in the agent. (A) stock impls/main.py reference, seeds 1, 2, eval_episodes 50 (seed 0 ran 2026-12-17 02:17,
# decayed 0.55 -> 0.29). (B) st/scene_stock.py: rooms 0-3 and pooled (union of the rooms' data), seeds 0, 1, all 1000 trajectories, margin 0.5, evals every 100k
# with 20 episodes, params saved at every eval. Two jobs per GPU. Usage: scripts/st_scene_stock.sh
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); OUT=subgoal_teaching/results/scene_stock; mkdir -p $OUT logs/st
ref() { seed=$1; log=logs/st/scene_ref_hiql_s${seed}.log; echo "start $(date -Is) ogbench impls main.py HIQL scene-play-v0 seed $seed (stock reference, eval_episodes 50, video_episodes 0)" > $log
        (cd subgoal_teaching/ext/ogbench/impls && $PY main.py --env_name=scene-play-v0 --eval_episodes=50 --video_episodes=0 --agent=agents/hiql.py --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=10 --seed=$seed --run_group=scene_ref --save_dir=$HOME/next_work/subgoal_teaching/results/scene_ref) >> $log 2>&1; echo "end $(date -Is)" >> $log; }
room() { arm=$1; seed=$2; log=logs/st/scene_stock_${arm}_s${seed}.log; echo "start $(date -Is) commit $C: scene_stock.py $arm $seed" > $log
         $PY -I subgoal_teaching/st/scene_stock.py $arm $seed --steps 1000000 --eval_every 100000 --episodes 20 --margin 0.5 --out $OUT >> $log 2>&1; echo "end $(date -Is)" >> $log; }
job() { case $1 in ref) ref $2;; *) room $1 $2;; esac; }
export -f ref room job; export PY C OUT
gpu() { g=$1; shift; printf '%s\n' "$@" | CUDA_VISIBLE_DEVICES=$g xargs -P 2 -L 1 bash -c 'job $0 $1'; echo "GPU $g DONE $(date -Is)"; }
gpu 0 "ref 1" "room0 0" "room0 1" &
gpu 1 "ref 2" "room1 0" "room1 1" &
gpu 2 "room2 0" "room3 0" "room2 1" &
gpu 3 "pooled 0" "room3 1" "pooled 1" &
wait; echo "ALL DONE $(date -Is)"
