#!/bin/bash
# 2026-12-25 two-door world, first scores (owner: "Train now"). 10 episodes per task (screening; 50 episodes after the reboot of 27 Dec). Predictions: docs/OGFLEET_bodyworld_design_2026-12-25.md,
# written before training. Raw costs. For each seed, wait for its checkpoints, then: own-body fleets with the centralised reference (paired, same body only), all eight agents, the single fleet,
# the single fleet's same-body pairs, and broken promises on the single fleet. Code: worktree ogfleet_doors. Runs are skipped if their log exists.
N=/home/shubhamp/next_work; cd $N; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$N/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; R=$N/subgoal_teaching/results; C=$(git -C ogfleet_doors rev-parse --short HEAD); BE=balldoors-medium-stitch-v0; AE=antdoors-medium-stitch-v0
b() { echo "$R/region_rel_balldoors:$BE:$1:100000"; }; a() { echo "$R/region_rel_antdoors:$AE:$1:300000"; }
K="--n_traj 2000 --n_traj_for balldoors=5358 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000 --cutoff 50 --skip_diag --episodes 10"
have() { for f in "$@"; do until [ -f $f ]; do sleep 60; done; done; sleep 20; }
run() { g=$1; n=$2; shift 2; l=logs/st/doorev_$n.log; [ -f $l ] && return; echo "start $(date -Is) commit $C (doors) gpu $g: vstitch.py $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet_doors/st/vstitch.py "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
B() { for q in 0 1 2 3; do echo $R/region_rel_balldoors/alone_s$1_a${q}_step100000.msgpack; done; echo $R/region_rel_balldoors/pooled_s$1_a0_step100000.msgpack; }
A() { for q in 0 1 2 3; do echo $R/region_rel_antdoors/alone_s$1_a${q}_step300000.msgpack; done; }
( for s in 0 1 2; do have $(B $s); run 1 ball_s$s $s --env $BE --dir $R/region_rel_balldoors --step 100000 --reach_mult 0.7 --hop_max 30 $K --n_traj 5358 --arms vlocal,vcentral,vmap,vmap_node --tag _doors_ball
  have $(A $s) $R/region_rel_antdoors/pooled_s${s}_a0_step300000.msgpack; run 1 ant_s$s $s --env $AE --dir $R/region_rel_antdoors --step 300000 $K --arms vlocal,vcentral,vmap,vmap_node --tag _doors_ant; done ) &
( for s in 0 1 2; do have $(B $s) $(A $s)
  run 2 single_s$s $s --agents $(b 0),$(a 1),$(a 2),$(b 3) --reach_per_agent 0.7,1.0,1.0,0.7 --hop_max_per_agent 30,0,0,30 $K --arms vmap,vmap_node --tag _doors_single
  run 2 promise_s$s $s --agents $(b 0),$(a 1),$(a 2),$(b 3) --reach_per_agent 0.7,1.0,1.0,0.7 --hop_max_per_agent 30,0,0,30 $K --arms vmap --promise 5 --promise_modes none,own,body,fleet,random --tag _doors_promise
  run 2 paired_s$s $s --agents $(b 0),$(b 1),$(b 2),$(b 3),$(a 0),$(a 1),$(a 2),$(a 3) --reach_per_agent 0.7,0.7,0.7,0.7,1.0,1.0,1.0,1.0 --hop_max_per_agent 30,30,30,30,0,0,0,0 $K --arms vmap,vmap_node --tag _doors_paired
  done ) &
wait; echo "ALL DONE $(date -Is)"
