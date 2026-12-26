#!/bin/bash
# 2026-12-25 control: the centralised value read with the hop term (arm vcentral_hop), point and ant medium, seeds 0-2, 50 episodes. Code: worktree ogfleet; results go to subgoal_teaching/results/vstitch.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet rev-parse --short HEAD); until grep -q "ALL DONE" logs/st/dumps/driver.out; do sleep 20; done
one() { g=$1; n=$2; shift 2; l=logs/st/ch_$n.log; echo "start $(date -Is) commit $C (ogfleet) gpu $g: vstitch.py $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/vstitch.py "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
A="--env antmaze-medium-navigate-v0 --dir $OGFLEET_ROOT/results/region_rel_ant --step 300000 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 1000 --episodes 50 --skip_diag --arms vcentral_hop"
P="--nz 1500 --nb 300 --episodes 50 --hop_max 30 --reach_mult 0.7 --fit_steps 1000 --skip_diag --arms vcentral_hop"
for s in 0 1 2; do ( one $s point_s$s $s $P --tag _ro_vcentral_hop ) & ( one $((s+1)) ant_s$s $s $A --tag _ant_e50_vcentral_hop ) & done; wait; echo "ALL DONE $(date -Is)"
