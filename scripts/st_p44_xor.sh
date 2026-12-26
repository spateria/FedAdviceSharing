#!/bin/bash
# Puzzle-4x4 federated value stitching with the XOR global network fitted to the one-hop tables (st/vstitch_puzzle_n.py), 10 episodes per task, seeds 0-2 (GPU = 1 + seed % 3).
# Arms: vstitch (federated), vcstitch (pooled agent's one-hop table, same network: centralised chaining control). vcentral (pooled value, same readout) ran 21 Dec 22:31 (_p44_vcentral).
# Ablation on seed 0: pair features on the one-hop table (_pair10).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl; PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD)
run() { s=$1; gpu=$2; tag=$3; shift 3; L=logs/st/vstitch_p44${tag}_s$s.log; echo "start $(date -Is) commit $C gpu $gpu: vstitch_puzzle_n.py $s --cands flips --classes --fit_on onehop --episodes 10 $*" > $L
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/vstitch_puzzle_n.py $s --cands flips --classes --fit_on onehop --episodes 10 "$@" --tag $tag >> $L 2>&1; echo "end $(date -Is)" >> $L; }
for s in 0 1 2; do run $s $((1 + s % 3)) _xor10 --gfeat xor --arms vstitch,vcstitch & done
run 0 2 _pair10 --gfeat pair --arms vstitch &
wait; echo "ALL DONE $(date -Is)"
