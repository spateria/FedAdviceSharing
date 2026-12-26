#!/bin/bash
# 2026-12-25: dump the value-map graph (nodes, edges, task endpoints) of every maze fleet and seed, no control episodes. One job per GPU.
# Usage: setsid nohup bash scripts/st_vmap_dumps.sh > logs/st/dumps/driver.out 2>&1 &
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2 VMAP_DUMP_EXIT=1
PY=~/anaconda3/envs/fst/bin/python; COMMIT=$(git -C subgoal_teaching rev-parse --short HEAD); export PY COMMIT
one() { gpu=$1; shift; name=$1; shift; out=subgoal_teaching/results/vmap_dumps/$name.npz; [ -f $out ] && return
  log=logs/st/dumps/$name.log; echo "start $(date -Is) commit $COMMIT gpu $gpu: $*" > $log
  script=$1; shift; CUDA_VISIBLE_DEVICES=$gpu VMAP_DUMP=$out $PY -I subgoal_teaching/st/$script "$@" --tag _dump_$name >> $log 2>&1; echo "end $(date -Is) rc $?" >> $log; }
cat scripts/jobs_vmap_maze.txt scripts/jobs_vmap_ant.txt scripts/jobs_mixed_vmap.txt <(grep vmap scripts/jobs_stitch_value_all.txt) | sed 's/#.*//; /^\s*$/d; /^attach/d; s/--tag [^ ]*//' > logs/st/dumps/jobs.txt
for g in 0 1 2 3; do ( awk -v g=$g 'NR%4==g' logs/st/dumps/jobs.txt | while read -r l; do one $g $l < /dev/null; done ) & done; wait; echo "ALL DONE $(date -Is)"
