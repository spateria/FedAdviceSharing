#!/bin/bash
# Pinned parallel runner (2026-12-24): st_run_pinned.sh <jobfile> <logprefix> <gpu,gpu,...>. Same job-line format and log layout as st_queue_run.sh
# ("<name> <script.py> <args...>", skipped if its log exists), but every job starts at once, pinned round-robin to the listed GPUs: no pick_gpu race.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; COMMIT=$(git -C subgoal_teaching rev-parse --short HEAD); IFS=, read -ra G <<< "$3"; i=0
while read -r name script args; do
  [ -z "$name" ] && continue; case "$name" in \#*) continue;; esac
  log=logs/st/$2_${name}.log; [ -f "$log" ] && { echo "skip $name (log exists)"; continue; }
  gpu=${G[$((i % ${#G[@]}))]}; i=$((i + 1))
  ( echo "start $(date -Is) commit $COMMIT gpu $gpu: $script $args" > "$log"; CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/$script $args >> "$log" 2>&1; echo "end $(date -Is)" >> "$log" ) &
  sleep 2
done < "$1"; wait; echo "PINNED DONE $(date -Is)"
