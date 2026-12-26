#!/bin/bash
# Direct-goal control (commit 1d7ab07, arm 'direct'): the goal's channel value is handed to the private low actor as its relative subgoal, no map.
# Prediction declared before the run (2026-12-18 20:45 SGT): on cube (open table, no obstacles) direct with the grasp gate matches the map arms
# (0.28 to 0.34 fleet, about 0.5 pooled), so the map is not what cube tests; on the mazes direct fails on cross-region tasks (walls between the
# agent and the goal), near the alone / own-map level, so the map is what the mazes test. CPU.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=cube-single-play-v0; CUBE="--domain cube --env $ENV --regions strips --n_traj 1000 --margin 0.3 --moving 0.1 --rel_low --episodes 10"
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/direct_${tag}_s${seed}.log; echo "start $(date -Is) commit 1d7ab07: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --arms direct --tag _direct_$tag "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV CUBE
{ echo "cube_pooled_g0.5 cube_rel 0 200000 $CUBE --agents $R/cube_rel:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --grasp_gate 0.5"
  echo "cube_pooled_nogate cube_rel 0 200000 $CUBE --agents $R/cube_rel:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100"
  echo "cube_fleet_g0.5 cube_rel 0 200000 $CUBE --grasp_gate 0.5"
  echo "cube_fleet_nogate cube_rel 0 200000 $CUBE"
  for s in 0 1 2; do
    echo "point region_rel $s 100000 --rel_low --episodes 10 --env pointmaze-medium-navigate-v0"
    echo "point_pooled region_rel $s 100000 --rel_low --episodes 10 --env pointmaze-medium-navigate-v0 --agents $R/region_rel:pointmaze-medium-navigate-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100"
    echo "ant region_rel_ant $s 300000 --rel_low --episodes 10 --env antmaze-medium-navigate-v0"
    echo "large_ant large_rel_ant $s 300000 --rel_low --episodes 10 --env antmaze-large-navigate-v0 --margin 2"
  done; } | xargs -P 10 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
