#!/bin/bash
# Ant medium, new readout (reach 0.7, hop filter 30 steps, as point), subgoal_teaching commit 88b976d; ant table settings of round 2 (Fourier 256 scale 12, lift_k 4, 60k fit).
# Arms vstitch, vcentral, vcstitch; seeds 0-2; 50 episodes; one process per (arm, seed), GPU i mod 4.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results; i=0
for s in 0 1 2; do for a in vstitch vcentral vcstitch; do log=logs/st/vstitch_roant_${a}_s$s.log; echo "start $(date -Is) commit 88b976d gpu $((i % 4))" > $log
  CUDA_VISIBLE_DEVICES=$((i % 4)) $PY -I subgoal_teaching/st/vstitch.py $s --env antmaze-medium-navigate-v0 --dir $R/region_rel_ant --step 300000 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000 --arms $a --episodes 50 --hop_max 30 --reach_mult 0.7 --skip_diag --tag _roant_$a >> $log 2>&1 &
  i=$((i + 1)); sleep 20; done; done; wait; echo "ALL DONE $(date -Is)"
