#!/bin/bash
# Large maze: the merged learned graph has 2 to 3 parts on the ant and mixed fleets (nopath steps 9k to 26k). Bridge rule beta = 3 on
# agraph_merged, all-ant and mixed fleets, seeds 0-2 (CPU). Usage: scripts/st_large_bridge.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results
one() { tag=$1; seed=$2; shift 2; log=logs/st/large_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py "$@" --rel_low --arms agraph_merged --bridge 3.0 --tag _large_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R
{ for s in 0 1 2; do echo "ant_b3 $s $R/large_rel_ant $s 300000 --env antmaze-large-navigate-v0"
  echo "mixed_b3 $s $R/large_rel_mixed $s 300000 --agents $R/large_rel_point:pointmaze-large-navigate-v0:0:200000,$R/large_rel_point:pointmaze-large-navigate-v0:1:200000,$R/large_rel_ant:antmaze-large-navigate-v0:2:300000,$R/large_rel_ant:antmaze-large-navigate-v0:3:300000"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
