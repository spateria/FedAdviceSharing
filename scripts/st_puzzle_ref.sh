#!/bin/bash
# Stock OGBench references on puzzle-3x3-play-v0 (impls/main.py, hyperparameters.sh settings), seed 0, 1M steps, eval every 100k, 50 episodes, GPU 0: HIQL then GCIQL. Centralised scale for the puzzle rows (rule 3).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-3x3-play-v0
ref() { agent=$1; shift; log=logs/st/puzzle_ref_${agent}_1M_s0.log; echo "start $(date -Is) main.py $agent $ENV seed 0 1M: $*" > $log
        (cd subgoal_teaching/ext/ogbench/impls && $PY main.py --env_name=$ENV --train_steps=1000000 --eval_interval=100000 --eval_episodes=50 --video_episodes=0 --agent=agents/$agent.py "$@" --seed=0 --run_group=puzzle_ref_$agent --save_dir=$HOME/next_work/$R/puzzle_ref) >> $log 2>&1; echo "end $(date -Is)" >> $log; }
ref hiql --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=10
ref gciql --agent.alpha=1.0
echo "ALL DONE $(date -Is)"
