#!/bin/bash
# Scene graph eval on the stock-recipe agents (waits for scripts/st_scene_stock.sh to print ALL DONE). Declared before the results:
# primary checkpoint 1M (stock protocol), secondary 100k. Seeds 0, 1. Object channel, --moving 0.1, margin 0.5, 1000 trajectories, 10 episodes per task.
# Fleet arms: own_high (alone), agraph_local, agraph_merged, agraph_single; with and without bridge 3.0. Control: pooled agent plain (own_high) and with the planner on its own whole-data map (margin 100).
# Usage: scripts/st_scene_stock_eval.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/scene_stock
while ! grep -q "ALL DONE" logs/st/scene_stock_driver.out 2>/dev/null || [ ! -f $D/pooled_s0_step1000000.msgpack ] || [ ! -f $D/pooled_s1_step1000000.msgpack ]; do sleep 120; done  # pooled s0, s1 were relaunched outside the driver
C=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; seed=$2; step=$3; shift 3; log=logs/st/scenestock_${tag}_s${seed}_${step}.log; echo "start $(date -Is) commit $C seed $seed step $step: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $D $seed $step --stock --domain scene --env scene-play-v0 --n_traj 1000 --margin 0.5 --moving 0.1 --episodes 10 "$@" --tag _${tag} >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C
{ for s in 0 1; do for st in 1000000 100000; do
    echo "fleet $s $st --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet_b3 $s $st --arms agraph_merged --bridge 3.0"
    echo "pooledgraph $s $st --agents $D:scene-play-v0:0:$st --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
