#!/bin/bash
# Times the reference HIQL on pointmaze-medium-navigate-v0 (command from impls/hyperparameters.sh line 12), 20k steps.
cd ~/next_work/subgoal_teaching/ext/ogbench/impls
export CUDA_VISIBLE_DEVICES=2 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
echo "start $(date -Is) commit $(git rev-parse --short HEAD)"
/usr/bin/time -v ~/anaconda3/envs/fst/bin/python main.py --env_name=pointmaze-medium-navigate-v0 --eval_episodes=10 --agent=agents/hiql.py \
  --agent.high_alpha=3.0 --agent.low_alpha=3.0 --train_steps=20000 --log_interval=5000 --eval_interval=10000 --video_episodes=0 \
  --save_dir=$HOME/fl_work/subgoal_teaching/results/timing/ --run_group=timing
echo "end $(date -Is)"
