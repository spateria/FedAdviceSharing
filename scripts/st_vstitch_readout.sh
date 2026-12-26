#!/bin/bash
# Point medium, new readout (reach 0.7 x the 25-step displacement, value hop filter 30 steps; chosen on seed 0 tasks 1 and 3, 21 Dec), subgoal_teaching commit 0d9fe59.
# Arms vstitch, vcentral, vcstitch; seeds 0-2; 50 episodes per task; one process per (arm, seed), GPU i mod 4.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; i=0
for s in 0 1 2; do for a in vstitch vcentral vcstitch; do log=logs/st/vstitch_ro_${a}_s$s.log; echo "start $(date -Is) commit 0d9fe59 gpu $((i % 4))" > $log
  CUDA_VISIBLE_DEVICES=$((i % 4)) $PY -I subgoal_teaching/st/vstitch.py $s --nz 1500 --nb 300 --arms $a --episodes 50 --hop_max 30 --reach_mult 0.7 --skip_diag --tag _ro_$a >> $log 2>&1 &
  i=$((i + 1)); sleep 20; done; done; wait; echo "ALL DONE $(date -Is)"
