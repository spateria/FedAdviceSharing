#!/bin/bash
# Rerun of the Gate L1 point reference evals (given x-y in private frames, margin 6) after the private-frame subgoal fix (commit 97e8ef0).
cd ~/next_work; PY=~/anaconda3/envs/fst/bin/python; export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu WANDB_MODE=offline MUJOCO_GL=egl
for s in 0 1 2; do ( log=logs/st/lgate_point_given_m6_eval2_s$s.log; echo "start $(date -Is) commit 97e8ef0" > $log
  $PY -I subgoal_teaching/st/graph_eval.py subgoal_teaching/results/lgate_point_given_m6 $s 100000 --env pointmaze-medium-navigate-v0 --margin 6 --private_frame similarity --episodes 50 --rel_low --arm_prefix alone --private similarity --arms own_high,agraph_privlocal,agraph_private,agraph_aligned,agraph_truealign --tag _lgate >> $log 2>&1; echo "END $(date -Is)" >> $log ) & done; wait
