#!/bin/bash
# 2026-12-26 10:30: the two chains of st_doors_eval.sh cannot finish before the 22:00 kill (paired s0 alone takes about 11 h), and GPUs 0 and 3 are idle.
# Same definitions and flags as st_doors_eval.sh; runs skip themselves if their log exists, so the two scripts never run one job twice.
# GPU 0: single s1 + promise s1, in parallel single s2 + promise s2. GPU 3: ball s2 (own-body fleet), in parallel paired s1 (may not end by 22:00; its log still holds per-agent lines).
N=/home/shubhamp/next_work; cd $N; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$N/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; R=$N/subgoal_teaching/results; C=$(git -C ogfleet_doors rev-parse --short HEAD); BE=balldoors-medium-stitch-v0; AE=antdoors-medium-stitch-v0
b() { echo "$R/region_rel_balldoors:$BE:$1:100000"; }; a() { echo "$R/region_rel_antdoors:$AE:$1:300000"; }
K="--n_traj 2000 --n_traj_for balldoors=5358 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000 --cutoff 50 --skip_diag --episodes 10"
run() { g=$1; n=$2; shift 2; l=logs/st/doorev_$n.log; [ -f $l ] && { echo "skip $n"; return; }; echo "start $(date -Is) commit $C (doors) gpu $g: vstitch.py $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet_doors/st/vstitch.py "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
SP() { s=$1; g=$2
  run $g single_s$s $s --agents $(b 0),$(a 1),$(a 2),$(b 3) --reach_per_agent 0.7,1.0,1.0,0.7 --hop_max_per_agent 30,0,0,30 $K --arms vmap,vmap_node --tag _doors_single
  run $g promise_s$s $s --agents $(b 0),$(a 1),$(a 2),$(b 3) --reach_per_agent 0.7,1.0,1.0,0.7 --hop_max_per_agent 30,0,0,30 $K --arms vmap --promise 5 --promise_modes none,own,body,fleet,random --tag _doors_promise; }
PA() { s=$1; g=$2; run $g paired_s$s $s --agents $(b 0),$(b 1),$(b 2),$(b 3),$(a 0),$(a 1),$(a 2),$(a 3) --reach_per_agent 0.7,0.7,0.7,0.7,1.0,1.0,1.0,1.0 --hop_max_per_agent 30,30,30,30,0,0,0,0 $K --arms vmap,vmap_node --tag _doors_paired; }
SP 1 0 & SP 2 0 &
( run 3 ball_s2 2 --env $BE --dir $R/region_rel_balldoors --step 100000 --reach_mult 0.7 --hop_max 30 $K --n_traj 5358 --arms vlocal,vcentral,vmap,vmap_node --tag _doors_ball ) &
PA 1 3 &
wait; echo "ALL DONE $(date -Is)"
