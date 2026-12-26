#!/bin/bash
# Rerun of the pooled merged-map arms, seeds 1-2, giant (GPU 0) and puzzle-4x4 (GPU 1): the first run passed the seed as the agent slot in --agents (file not found).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; C=$(git -C subgoal_teaching rev-parse --short HEAD)
for s in 1 2; do
  L=logs/st/giant_graph_pooled_s$s.log; echo "start $(date -Is) commit $C seed $s (rerun)" > $L
  CUDA_VISIBLE_DEVICES=0 $PY -I subgoal_teaching/st/graph_eval.py $R/giant_rel_ant $s 300000 --env antmaze-giant-navigate-v0 --rel_low --agents $R/giant_rel_ant:antmaze-giant-navigate-v0:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local --tag _giant_pooled >> $L 2>&1 &
  L=logs/st/p44_graph_pooled_s$s.log; echo "start $(date -Is) commit $C seed $s (rerun)" > $L
  CUDA_VISIBLE_DEVICES=1 $PY -I subgoal_teaching/st/graph_eval.py $R/puzzle44_rel_ev_ol $s 200000 --domain puzzle --env puzzle-4x4-play-v0 --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --rel_low --obj_local all --episodes 10 --agents $R/puzzle44_rel_ev_ol:puzzle-4x4-play-v0:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local --tag _p44_pooled >> $L 2>&1 &
done; wait; echo "ALL DONE $(date -Is)"
