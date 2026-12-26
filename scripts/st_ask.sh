#!/bin/bash
# 2026-12-25 request version of the value map (owner: "Do it"). Arms: vmap_ask (hops asked only when on the best route), vmap_node (control: same map and readout, every hop known).
# 10 episodes per task, seeds 0-2: point medium, mixed fleet (raw costs), ant medium. The design was debugged on point seed 0 (tasks 1, 2, 4, one episode) and frozen before these runs.
# Prediction, written before any of these scores: (1) vmap_ask is within 0.05 of vmap_node on each fleet's mean; (2) fleet-wide it sends under 10 percent of the hop costs the full
# value map reports; (3) on mixed seeds 1 and 2 both beat the value map's 0.56 and 0.33 by at least 0.1.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet rev-parse --short HEAD); T="--episodes 10 --skip_diag --arms vmap_ask,vmap_node"
run() { g=$1; l=logs/st/ask_$2.log; shift 2; echo "start $(date -Is) commit $C (ogfleet) gpu $g: vstitch.py $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/vstitch.py "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
mix() { grep "^mixed_vmap_s$1 " scripts/jobs_mixed_vmap.txt | cut -d' ' -f3- | sed "s/--tag [^ ]*//; s/--episodes [0-9]*//; s/--arms [^ ]*//; s/--skip_diag//"; }
for s in 0 1 2; do ( run $((s+1)) point_s$s $s --nz 1500 --nb 300 --hop_max 30 --reach_mult 0.7 --fit_steps 1000 $T --tag _ask_point
  run $((s+1)) mixed_s$s $(mix $s) $T --tag _ask_mixed
  run $((s+1)) ant_s$s $s --env antmaze-medium-navigate-v0 --dir $OGFLEET_ROOT/results/region_rel_ant --step 300000 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 1000 $T --tag _ask_ant ) & done; wait; echo "ALL DONE $(date -Is)"
