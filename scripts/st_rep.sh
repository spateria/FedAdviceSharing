#!/bin/bash
# No-shared-frame runs: learned situation space phi of dimension D, point region split, 4 agents, 400 trajectories, 100k steps.
# Usage: st_rep.sh <gpu> <seed> <arm: rep|rep_avg> <D> [variant: metric | iso]  (iso = --iso 1.0)
G=$1; S=$2; ARM=$3; D=$4; M=${5:-}; OUT=~/next_work/subgoal_teaching/results/region_rep${M:+_$M}_d$D; FLAG=; [ "$M" = metric ] && FLAG=--metric; [ "$M" = iso ] && FLAG='--iso 1.0'; L=~/next_work/logs/st; P=~/anaconda3/envs/fst/bin/python
cd ~/next_work; export CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
echo "start $(date -Is) commit $(git -C subgoal_teaching rev-parse --short HEAD)" > $L/rep_${ARM}${M:+_$M}_d${D}_s$S.log
$P -I subgoal_teaching/st/pilot.py $ARM $S --split region --n_traj 400 --rep_dim $D $FLAG --steps 100000 --eval_every 20000 --save --out $OUT >> $L/rep_${ARM}${M:+_$M}_d${D}_s$S.log 2>&1
