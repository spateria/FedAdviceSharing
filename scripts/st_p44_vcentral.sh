#!/bin/bash
# Puzzle-4x4: pooled value + nearest-progress readout (vcentral) with data-derived candidates (--cands flips) and class-aware tables (--classes, nz 3000, nb 4000), 10 episodes per task per agent, seeds 0-2 on GPUs 1-3. Commit 88b976d + uncommitted vstitch_puzzle_n.py (cands, classes, edge_max, dump, padded batches).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl; PY=~/anaconda3/envs/fst/bin/python
for s in 0 1 2; do L=logs/st/vstitch_p44_vcentral_s$s.log; echo "start $(date -Is) seed $s" > $L
  CUDA_VISIBLE_DEVICES=$((s+1)) $PY -I subgoal_teaching/st/vstitch_puzzle_n.py $s --cands flips --classes --nz 3000 --nb 4000 --episodes 10 --arms vcentral --tag _p44_vcentral >> $L 2>&1 & done; wait; echo "ALL DONE $(date -Is)"
