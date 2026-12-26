#!/bin/bash
# 2026-12-25 share only which hops are possible. Arms vmap_bit (one bit per hop, cost = length) and vmap_len (control: no bit, only coverage). Compare with vmap_node (full costs) of
# scripts/st_ask.sh, same seeds and episodes. Code: worktree ogfleet_bit. Predictions, written before any run: vmap_bit within 0.05 of vmap_node on point (0.98) and on the mixed fleet;
# vmap_len at least 0.1 below vmap_bit on each. If vmap_len is as good as vmap_bit, the bits carry nothing and agents need only share where they have been.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet_bit rev-parse --short HEAD); T="--episodes 10 --skip_diag --arms vmap_bit,vmap_len"
run() { g=$1; l=logs/st/bit_$2.log; shift 2; echo "start $(date -Is) commit $C (possible-only) gpu $g: vstitch.py $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet_bit/st/vstitch.py "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
mix() { grep "^mixed_vmap_s$1 " scripts/jobs_mixed_vmap.txt | cut -d' ' -f3- | sed "s/--tag [^ ]*//; s/--episodes [0-9]*//; s/--arms [^ ]*//; s/--skip_diag//"; }
( for s in 0 1 2; do run 0 point_s$s $s --nz 1500 --nb 300 --hop_max 30 --reach_mult 0.7 --fit_steps 1000 $T --tag _bit_point; done; run 0 mixed_s0 $(mix 0) $T --tag _bit_mixed ) &
( run 3 mixed_s2 $(mix 2) $T --tag _bit_mixed; run 3 mixed_s1 $(mix 1) $T --tag _bit_mixed ) & wait; echo "ALL DONE $(date -Is)"
