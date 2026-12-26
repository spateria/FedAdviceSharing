#!/bin/bash
# Paper protocol (50 episodes per task) for the puzzle value-stitching arms, owner approval 22 Dec 02:25. st/vstitch_puzzle_n.py, commit deb9926: --cands flips --classes --fit_on onehop --gfeat xor; arms vstitch (federated), vcstitch (pooled one-hop table, same network), vcentral (pooled value, same readout).
# 4x4 (results/puzzle44_rel_ev_ol) and 3x3 (results/puzzle_rel_ev_ol), seeds 0-2, GPU = 1 + seed % 3. Tags _p44_e50 / _p33_e50 (distinct JSON names).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl; PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=~/next_work/subgoal_teaching/results
run() { s=$1; gpu=$2; tag=$3; shift 3; L=logs/st/vstitch${tag}_s$s.log; echo "start $(date -Is) commit $C gpu $gpu: vstitch_puzzle_n.py $s $* --cands flips --classes --fit_on onehop --gfeat xor --episodes 50 --arms vstitch,vcstitch,vcentral --tag $tag" > $L
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/vstitch_puzzle_n.py $s "$@" --cands flips --classes --fit_on onehop --gfeat xor --episodes 50 --arms vstitch,vcstitch,vcentral --tag $tag >> $L 2>&1; echo "end $(date -Is)" >> $L; }
for s in 0 1 2; do
  run $s $((1 + s % 3)) _p44_e50 --env puzzle-4x4-play-v0 --dir $R/puzzle44_rel_ev_ol &
  run $s $((1 + s % 3)) _p33_e50 --env puzzle-3x3-play-v0 --dir $R/puzzle_rel_ev_ol &
done
wait; echo "ALL DONE $(date -Is)"
