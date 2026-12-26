#!/bin/bash
# Relaunch of the mixed-fleet single-source baseline (paper batch 18:37 failed: the --agents spec lacked the results prefix).
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; mkdir -p logs/st
MIXED="--agents $R/region_rel:pointmaze-medium-navigate-v0:0:100000,$R/region_rel:pointmaze-medium-navigate-v0:1:100000,$R/region_rel_ant:antmaze-medium-navigate-v0:2:300000,$R/region_rel_ant:antmaze-medium-navigate-v0:3:300000"
one() { tag=$1; seed=$2; src=$3; log=logs/st/paper_${tag}_s${seed}.log; echo "start $(date -Is) commit $C: mixed source $src seed $seed" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/region_rel_mixed $seed 300000 --rel_low --episodes 10 $MIXED --source $src --arms agraph_single --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R MIXED
{ for s in 0 1 2; do for src in 0 1 2 3; do echo "mixed_single_src$src $s $src"; done; done; } | xargs -P 12 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
