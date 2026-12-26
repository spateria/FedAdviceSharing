#!/bin/bash
# Launches one pilot run detached. Optional env TAG suffixes the log name. Usage: st_pilot.sh <gpu> <arm> <seed> [extra args]
G=$1; ARM=$2; S=$3; shift 3
cd ~/next_work/subgoal_teaching
CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl \
  setsid nohup ~/anaconda3/envs/fst/bin/python st/pilot.py $ARM $S "$@" > ~/next_work/logs/st/pilot${TAG}_${ARM}_s$S.log 2>&1 < /dev/null &
