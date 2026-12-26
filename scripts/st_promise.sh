#!/bin/bash
# 2026-12-25 broken promises (owner: "Yes both"). Mixed fleet (2 point, 2 ant), raw costs, the unchanged value map graph. Seeds 1 and 2 are the bad seeds, seed 0 the good one (harm check).
# 8 rounds; one trip per agent and task per round (160 trips per arm). Arms: none, own, fleet, random (noise control). Frozen after a smoke test on seed 2, tasks 1 and 2, in which only
# the arms none and own had been seen (none 0.00, own round 0 0.12).
# Predictions, written before any run: on seeds 1 and 2, (1) fleet reaches 0.8 success in fewer trips than own; (2) mean success over the last 4 rounds: fleet >= own + 0.05 and
# fleet >= none + 0.2; (3) random does not beat none by more than 0.05; (4) on seed 0 fleet is not below none by more than 0.05.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet rev-parse --short HEAD)
run() { s=$1; g=$2; l=logs/st/prom_mixed_s$s.log; a="$(grep "^mixed_vmap_s$s " scripts/jobs_mixed_vmap.txt | cut -d' ' -f3- | sed "s/--tag [^ ]*//; s/--episodes [0-9]*//; s/--arms [^ ]*//; s/--skip_diag//") --episodes 1 --skip_diag --arms vmap --promise 8 --tag _promise_mixed"
  echo "start $(date -Is) commit $C (ogfleet) gpu $g: vstitch.py $a" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/vstitch.py $a >> $l 2>&1; echo "end $(date -Is)" >> $l; }
( run 1 0; run 0 0 ) & run 2 1 & wait; echo "ALL DONE $(date -Is)"
