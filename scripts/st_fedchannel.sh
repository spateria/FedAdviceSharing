#!/bin/bash
# 2026-12-25 baseline asked for by the owner: a channel-only value averaged across agents, read like the value map. Mazes: point, ant medium; seeds 0-2.
# Prediction, written before any score: named10 (foreign goals, averaging every 10 steps) is the strongest federated variant and comes close to pool; own1000 stays below 0.4;
# the value map stays ahead of every averaged value by at least 0.1 on both mazes. If it does not, the paper's main claim changes and we say so.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet rev-parse --short HEAD); R=$OGFLEET_ROOT/results; ARMS=fedv_own1000_hop,fedv_own1000,fedv_named1000_hop,fedv_named1000,fedv_named10_hop,fedv_named10,fedv_pool_hop,fedv_pool
log() { echo "start $(date -Is) commit $C (ogfleet) gpu $1: $3" > $2; }
work() { m=$1; s=$2; g=$3; if [ $m = point ]; then T="--env pointmaze-medium-navigate-v0 --steps 100000"; X="--hop_max 30 --reach_mult 0.7"; else T="--env antmaze-medium-navigate-v0 --steps 300000"; X="--env antmaze-medium-navigate-v0 --dir $R/region_rel_ant --step 300000 --lift_k 4"; fi
  for v in named10 own1000 named1000 pool; do l=logs/st/fcv_train_${m}_${v}_s$s.log; a="$s $T --variant $v --out $R/fed_channel_value/$m"; log $g $l "fed_channel_value.py $a"; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/fed_channel_value.py $a >> $l 2>&1; done
  l=logs/st/fcv_eval_${m}_s$s.log; a="$s $X --nz 1500 --nb 300 --episodes 10 --fit_steps 1000 --skip_diag --fedv $R/fed_channel_value/$m --arms $ARMS --tag _fedchannel_$m"; log $g $l "vstitch.py $a"; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/vstitch.py $a >> $l 2>&1; }
for s in 0 1 2; do ( work point $s $((s+1)); work ant $s $((s+1)) ) & done; wait; echo "ALL DONE $(date -Is)"
