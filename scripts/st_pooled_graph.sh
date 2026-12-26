#!/bin/bash
# Control the deck lacked: the centralised agent (pooled data, same 400 trajectories) given the same graph planner, graph built from all
# its data (margin 100 = whole maze). Arms own_high (plain HIQL), graph_local (grid), agraph_local (learned) on the pooled agent.
# Medium point (100k), medium ant (300k), large ant (300k), large point (200k); seeds 0-2; CPU. Usage: scripts/st_pooled_graph.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results
one() { tag=$1; seed=$2; dir=$3; env=$4; step=$5; log=logs/st/pooledgraph_${tag}_s${seed}.log; echo "start $(date -Is) commit $C: pooled + graph $dir $env $step" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --env $env --agents $R/$dir:$env:0:$step --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,graph_local,agraph_local --tag _pooledgraph >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R
{ for s in 0 1 2; do echo "medpoint $s region_rel pointmaze-medium-navigate-v0 100000"; echo "medant $s region_rel_ant antmaze-medium-navigate-v0 300000"
  echo "largeant $s large_rel_ant antmaze-large-navigate-v0 300000"; echo "largepoint $s large_rel_point pointmaze-large-navigate-v0 200000"; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
