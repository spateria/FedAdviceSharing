#!/bin/bash
# Value stitching on puzzle-3x3 (subgoal_teaching commit db325ea): seeds given as arguments, one process per seed on GPU (i mod 4), 50 episodes per task,
# readout nearest, reach 2.0 x median press time (chosen on seed 0's offline pick check, 21 Dec), arms vstitch, vtable, vcentral, vcstitch, vcfit, vlocal.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; i=0
for s in "$@"; do log=logs/st/vstitch_puzzle_e50_s$s.log; echo "start $(date -Is) commit db325ea seed $s gpu $((i % 4))" > $log
  CUDA_VISIBLE_DEVICES=$((i % 4)) $PY -I subgoal_teaching/st/vstitch_puzzle.py $s --readout nearest --reach_mult 2.0 --episodes 50 --arms vstitch,vtable,vcentral,vcstitch,vcfit,vlocal --tag _e50 >> $log 2>&1 &
  i=$((i + 1)); sleep 20; done; wait; echo "ALL DONE $(date -Is)"
