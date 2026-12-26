#!/bin/bash
# Sharing baselines of the bytes table on two more settings (owner approved 2026-12-22 20:20; commit f07b914): fedavg_high (PAvg-style), qavg (QAvg-style),
# share_states (channel trajectories, state only), teach (shared subgoal pool) on the medium ant maze (300k, same recipe as region_rel_ant) and the 3x3 puzzle
# (200k, same recipe as puzzle_rel_ev_ol), seeds 0-2, final evaluation only, 50 episodes per task. Queue of 3 slots, GPU = job index mod 4. Light arms first.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results
AN="--env antmaze-medium-navigate-v0 --split region --n_traj 400 --rel_low --steps 300000 --eval_every 300000 --episodes 50 --save --out $R/region_rel_ant"
PZ="--domain puzzle --env puzzle-3x3-play-v0 --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 200000 --episodes 50 --save --event_eps 0.5 --event_max 50 --obj_local all --out $R/puzzle_rel_ev_ol"
job() { idx=$1; name=$2; shift 2; gpu=$((idx % 4)); log=logs/st/bl_${name}.log; echo "start $(date -Is) commit f07b914 gpu $gpu: pilot.py $*" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f job; export PY R
{ i=0
  for arm in fedavg_high qavg share_states teach; do for s in 0 1 2; do
    echo "$i puzzle_${arm}_s$s $arm $s $PZ"; i=$((i+1)); echo "$i ant_${arm}_s$s $arm $s $AN"; i=$((i+1)); done; done
} | xargs -P 3 -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date -Is)"
