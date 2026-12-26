#!/bin/bash
# Single-source frozen-graph baseline (Shi and Li 2026 design, reimplemented in our setting): the graph of one agent (its own quarter,
# default margin 2) is frozen and handed to every receiver; no server merge. Compared in the same run with the merged graph.
# region_rel point agents at 100k, CPU only. Usage: scripts/st_single_source.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/region_rel; C=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; seed=$2; shift 2; log=logs/st/${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py $D $seed 100000 --rel_low "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C
{ for s in 0 1 2; do for src in 0 1 2 3; do echo "single_src$src $s --source $src --arms agraph_single,graph_single"; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
