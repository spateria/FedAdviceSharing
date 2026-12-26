#!/bin/bash
# Server-merge tests on the saved agents (no training). Mixed fleet: points at 100k (region_rel), ants at 300k (region_rel_ant).
# Usage: scripts/st_merge_tests.sh <gpu> <seed>
set -u; gpu=$1; seed=$2; cd ~/next_work
export CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results
MIX="--agents $D/region_rel:pointmaze-medium-navigate-v0:0:100000,$D/region_rel:pointmaze-medium-navigate-v0:1:100000,$D/region_rel_ant:antmaze-medium-navigate-v0:2:300000,$D/region_rel_ant:antmaze-medium-navigate-v0:3:300000"
run() { tag=$1; shift; log=logs/st/merge_${tag}_s${seed}.log; echo "start $(date -Is) commit $(git -C subgoal_teaching rev-parse --short HEAD) seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py "$@" --tag _$tag >> $log 2>&1; }
run rmin   $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --merge_radius min &
run rmax   $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --merge_radius max &
run rown   $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --merge_radius own &
wait
run chops  $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --cost hops &
run ccalib $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --cost calib &
run corr2  $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_merged --corrupt 2:3.0 &
wait
run uneq3  $D/region_rel_mixed $seed 300000 --rel_low $MIX --arms agraph_local,agraph_merged --n_traj_agents 400,400,400,100 &
run pt_chops  $D/region_rel $seed 100000 --rel_low --arms agraph_merged --cost hops &
run pt_ccalib $D/region_rel $seed 100000 --rel_low --arms agraph_merged --cost calib &
wait
echo "ALL DONE $(date -Is)"
