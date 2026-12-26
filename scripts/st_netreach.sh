#!/bin/bash
# 2026-12-25 intervention: network edges held to one controller reach (--net_max reach). Prediction, written before the runs: tasks the value map failed (< 0.5) recover to >= 0.5,
# and the mean over the other tasks does not fall by more than 0.1. 10 episodes per task. Seeds: mixed raw and scaled 1 and 2, ant stitch 0-2. 4 at a time, one per GPU. Code: worktree ogfleet.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet rev-parse --short HEAD)
one() { g=$1; n=$2; l=logs/st/nr_$n.log; line=$(cat scripts/jobs_mixed_vmap.txt scripts/jobs_stitch_value_all.txt | grep "^$n " | cut -d' ' -f2- | sed "s/--tag [^ ]*//; s/--episodes 50/--episodes 10/"); set -- $line; shift
  tag=_nr_$(echo $n | sed 's/_s[0-9]$//'); echo "start $(date -Is) commit $C (ogfleet) gpu $g: vstitch.py $* --net_max reach --tag $tag" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/vstitch.py "$@" --net_max reach --tag $tag >> $l 2>&1; echo "end $(date -Is)" >> $l; }
( one 0 mixed_vmap_s2; one 0 antstitch_e50_vmap_s0 ) & ( one 1 mixed_vmap_s1; one 1 antstitch_e50_vmap_s2 ) & ( one 2 mixed_vmaps_s1 ) & ( one 3 mixed_vmaps_s2 ) & ( one 3 antstitch_e50_vmap_s1 ) & wait; echo "ALL DONE $(date -Is)"
