#!/bin/bash
# vgate against guard_clip and gem_clip (plain always runs), honest joining, one dataset, one seed, one GPU. Usage: fg_vgate.sh <gpu> <pad|cifar> <seed> [split]
# Bearings use the tuned schedule (lr 0.2, 1500 rounds). Base models are cached under results/cache after the first run per (dataset, split, seed).
G=$1; DS=$2; S=$3; SP=$4
cd ~/next_work/fed_growth
if [ "$DS" = pad ]; then export FG_LR=0.2 FG_R1=1500 FG_TAG=_tuned; fi
FG_ARMS=guard_clip,gem_clip,vgate CUDA_VISIBLE_DEVICES=$G setsid nohup ~/anaconda3/envs/flg/bin/python -I fgt/exp_join.py /home/shubhamp/next_work/fed_growth $DS honest $S $SP --extra \
  > ~/next_work/logs/fg/vgate_${DS}_s${S}_${SP:-all}.log 2>&1 < /dev/null &
