#!/bin/bash
# Boundary-overlap sweep (gap 'joining regions'): rebuild the graphs from runs restricted to each quadrant widened by <margin> units
# (negative = a gap between regions), controllers fixed (region_rel point agents at 100k), evaluate graph_merged and agraph_merged;
# with --bridge the server joins parts of the merged graph through their closest nodes. CPU only. Usage: scripts/st_boundary.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/region_rel; C=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; seed=$2; shift 2; log=logs/st/${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py $D $seed 100000 --rel_low "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C
{ for s in 0 1 2; do for m in 1.0 0.5 0.0 -0.5 -1.0; do echo "bnd_m$m $s --margin $m --arms agraph_merged,graph_merged"; done
  for m in 0.0 -0.5 -1.0; do echo "bnd_m${m}_b3 $s --margin $m --arms agraph_merged --bridge 3.0"; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
