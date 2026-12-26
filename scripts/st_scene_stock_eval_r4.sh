#!/bin/bash
# Scene graph eval on the stock-recipe agents, planner reach fixed to 4 radii (diagnosis 2026-12-17 22:50: at 2 radii the exemplar goal is too close, the
# stock policy dithers and switches goals 25 to 130 times per episode, centralised + planner 0.08 to 0.10 against 0.50 plain; at 4 radii 0.70 exemplar, 0.74 hybrid).
# Declared before the fleet results: primary = exemplar goal, reach 4, checkpoint 1M; secondary = 100k and the hybrid goal (true goal with the node's object entries).
# Seeds 0, 1. Fleet arms own_high, agraph_local, agraph_merged, agraph_single; agraph_merged + bridge 3.0; control: pooled agent plain and with the planner (margin 100).
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/scene_stock; C=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; seed=$2; step=$3; shift 3; log=logs/st/scenestock_${tag}_s${seed}_${step}.log; echo "start $(date -Is) commit $C seed $seed step $step: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $D $seed $step --stock --domain scene --env scene-play-v0 --n_traj 1000 --margin 0.5 --moving 0.1 --episodes 10 --reach_mult 4 "$@" --tag _${tag} >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C
{ for gm in exemplar hybrid; do h=""; [ $gm = hybrid ] && h="_hy"; for st in 1000000 100000; do for s in 0 1; do
    echo "fleet${h}_r4 $s $st --goal_mode $gm --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet${h}_b3_r4 $s $st --goal_mode $gm --arms agraph_merged --bridge 3.0"
    echo "pooledgraph${h}_r4 $s $st --goal_mode $gm --agents $D:scene-play-v0:0:$st --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  done; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
