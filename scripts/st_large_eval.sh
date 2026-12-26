#!/bin/bash
# Large maze graph evaluation (CPU): all-point (200k), all-ant (300k) and the mixed fleet (point q0,q1 at 200k; ant q2,q3 at 300k),
# arms own_high, graph_local, graph_merged, agraph_local, agraph_merged, agraph_single; seeds 0-2. Usage: scripts/st_large_eval.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results
ARMS=own_high,graph_local,graph_merged,agraph_local,agraph_merged,agraph_single
one() { tag=$1; seed=$2; shift 2; log=logs/st/large_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py "$@" --rel_low --tag _large_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R ARMS
{ for s in 0 1 2; do echo "point $s $R/large_rel_point $s 200000 --env pointmaze-large-navigate-v0 --arms $ARMS"
  echo "ant $s $R/large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --arms $ARMS"
  echo "mixed $s $R/large_rel_mixed $s 300000 --arms $ARMS --agents $R/large_rel_point:pointmaze-large-navigate-v0:0:200000,$R/large_rel_point:pointmaze-large-navigate-v0:1:200000,$R/large_rel_ant:antmaze-large-navigate-v0:2:300000,$R/large_rel_ant:antmaze-large-navigate-v0:3:300000"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
