#!/bin/bash
# Waits for the no-frame training runs of one seed, then evaluates the latent abstraction: own_high (alone with latent), agraph_local, agraph_merged.
# Usage: st_rep_eval.sh <gpu> <seed> [variant: metric | iso]
G=$1; S=$2; M=${3:-}; L=~/next_work/logs/st; P=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results
cd ~/next_work; export CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
JOBS=("rep 2" "rep_avg 2" "rep_avg 4"); [ "$M" = metric ] && JOBS=("rep_avg 2" "rep_avg 4" "rep_avg 8"); [ "$M" = iso ] && JOBS=("rep_avg 2" "rep_avg 4")
FLAG=; [ "$M" = metric ] && FLAG=--metric; [ "$M" = iso ] && FLAG='--iso 1.0'
for job in "${JOBS[@]}"; do set -- $job; arm=$1; d=$2
  until grep -q "^DONE" $L/rep_${arm}${M:+_$M}_d${d}_s$S.log 2>/dev/null; do sleep 60; done
  echo "start $(date -Is) commit $(git -C subgoal_teaching rev-parse --short HEAD)" > $L/repgraph_${arm}${M:+_$M}_d${d}_s$S.log
  $P -I subgoal_teaching/st/graph_eval.py $R/region_rep${M:+_$M}_d$d $S 100000 --rep_dim $d $FLAG --arm_prefix $arm --arms own_high,agraph_local,agraph_merged --tag _$arm >> $L/repgraph_${arm}${M:+_$M}_d${d}_s$S.log 2>&1
done
echo "EVAL DONE $(date -Is)"
