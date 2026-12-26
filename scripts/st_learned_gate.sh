#!/bin/bash
# Gate L1 (owner approved 4 GPUs x 2 days, 2026-12-20): learned "how far" spaces in private frames + server alignment.
# Each agent: HIQLRep (st/hiql_rep.py), metric value V = -scale*||phi(s)-phi(g)|| (HILP-style), d = 2, observations in its own private similarity frame.
# Variants: point medium (100k) metric at margin 2 and 6, metric+iso 1.0 at margin 6; ant medium (300k) metric at margin 2 and 6.
# Reference: given x-y channel in private frames (arm alone, --private_frame) at margin 6, evaluated with the x-y alignment arms.
# Seeds 0-2. Code commit e3cdb36. Outputs results/lgate_<variant>/, logs logs/st/lgate_*.log, driver logs/st/lgate_driver.out ends ALL DONE.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
job() { gpu=$1; v=$2; env=$3; steps=$4; arm=$5; margin=$6; seed=$7; shift 7; X="$*"; out=$R/lgate_$v; mkdir -p $out; log=logs/st/lgate_${v}_s$seed.log
  echo "start $(date -Is) commit e3cdb36 gpu $gpu: pilot.py $arm $seed --env $env --split region --n_traj 400 --margin $margin --private_frame similarity --steps $steps --eval_every $steps --episodes 10 --save $X --out $out" > $log
  CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed --env $env --split region --n_traj 400 --margin $margin --private_frame similarity --steps $steps --eval_every $steps --episodes 10 --save $X --out $out >> $log 2>&1
  echo "train end $(date -Is)" >> $log
  if [ "$arm" = rep ]; then A="--rep_dim 2 $X --arm_prefix rep --arms own_high,lgraph_local,lgraph_union,lgraph_aligned"; else A="--rel_low --arm_prefix alone --private similarity --arms own_high,agraph_privlocal,agraph_private,agraph_aligned,agraph_truealign"; fi
  echo "eval start $(date -Is): graph_eval.py $out $seed $steps --env $env --margin $margin --private_frame similarity --episodes 50 $A --tag _lgate" >> $log
  CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu $PY -I subgoal_teaching/st/graph_eval.py $out $seed $steps --env $env --margin $margin --private_frame similarity --episodes 50 $A --tag _lgate >> $log 2>&1
  echo "END $(date -Is)" >> $log; }
export -f job; export PY R
for s in 0 1 2; do
  job 0 ant_metric_m6 antmaze-medium-navigate-v0 300000 rep 6 $s --rep_dim 2 --metric &
  job 1 ant_metric_m2 antmaze-medium-navigate-v0 300000 rep 2 $s --rep_dim 2 --metric &
  job 2 ant_given_m6 antmaze-medium-navigate-v0 300000 alone 6 $s --rel_low &
  job 0 point_metric_m2 pointmaze-medium-navigate-v0 100000 rep 2 $s --rep_dim 2 --metric &
  job 1 point_metric_m6 pointmaze-medium-navigate-v0 100000 rep 6 $s --rep_dim 2 --metric &
  job 2 point_metriciso_m6 pointmaze-medium-navigate-v0 100000 rep 6 $s --rep_dim 2 --metric --iso 1.0 &
  job 3 point_given_m6 pointmaze-medium-navigate-v0 100000 alone 6 $s --rel_low &
done
wait; echo "ALL DONE $(date -Is)"
