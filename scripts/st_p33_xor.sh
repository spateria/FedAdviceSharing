#!/bin/bash
# Puzzle-3x3 with the scalable stitching script (st/vstitch_puzzle_n.py), for consistency with the 4x4 runs: XOR network on the one-hop tables (arms vstitch, vcstitch, vcentral) and the pair-feature ablation (vstitch), 10 episodes per task, seeds 0-2, GPUs 1-3. Commit deb9926.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl; PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); D=~/next_work/subgoal_teaching/results/puzzle_rel_ev_ol
run() { s=$1; gpu=$2; tag=$3; shift 3; L=logs/st/vstitch_p33${tag}_s$s.log; echo "start $(date -Is) commit $C gpu $gpu: vstitch_puzzle_n.py $s --env puzzle-3x3-play-v0 --dir $D --cands flips --classes --fit_on onehop --episodes 10 $*" > $L
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/vstitch_puzzle_n.py $s --env puzzle-3x3-play-v0 --dir $D --cands flips --classes --fit_on onehop --episodes 10 "$@" --tag $tag >> $L 2>&1; echo "end $(date -Is)" >> $L; }
for s in 0 1 2; do run $s $((1 + s % 3)) _xor10 --gfeat xor --arms vstitch,vcstitch,vcentral & run $s $((1 + s % 3)) _pair10 --gfeat pair --arms vstitch & done
wait; echo "ALL DONE $(date -Is)"
