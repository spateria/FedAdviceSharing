#!/bin/bash
# Ant body, region split, body-local controller: alone agents for quadrant pairs and the pooled ceiling, one seed. Usage: st_ant.sh <gpu_alone> <gpu_pooled> <seed>
GA=$1; GP=$2; S=$3; D=~/next_work/subgoal_teaching/results/region_rel_ant; L=~/next_work/logs/st; P=~/anaconda3/envs/fst/bin/python
cd ~/next_work/subgoal_teaching
export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
X="--env antmaze-medium-navigate-v0 --split region --n_traj 400 --rel_low --steps 300000 --eval_every 100000 --save --out $D"
for Q in 0,1 2,3; do CUDA_VISIBLE_DEVICES=$GA setsid nohup $P st/pilot.py alone $S $X --quadrants $Q > $L/ant_alone_s${S}_q${Q/,/}.log 2>&1 < /dev/null & done
CUDA_VISIBLE_DEVICES=$GP setsid nohup $P st/pilot.py pooled $S $X > $L/ant_pooled_s$S.log 2>&1 < /dev/null &
