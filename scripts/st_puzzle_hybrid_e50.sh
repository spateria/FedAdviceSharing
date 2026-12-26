#!/bin/bash
# Hybrid arm (owner approval 22 Dec 02:50): merged map where it has a path, stitched value elsewhere (st/vstitch_puzzle_n.py --arms vhybrid), 50 episodes per task, 4x4 and 3x3, seeds 0-2, GPUs 1-3.
# Waits for the puzzle 50-episode driver (scripts/st_puzzle_xor_e50.sh) to finish. Same flags as that run.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl; PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results
while ! grep -q 'ALL DONE' logs/st/puzzle_xor_e50_driver.out 2>/dev/null; do sleep 120; done; echo "wait over $(date -Is)"
C=$(git -C subgoal_teaching rev-parse --short HEAD)
run() { s=$1; gpu=$2; tag=$3; shift 3; L=logs/st/vstitch${tag}_s$s.log; echo "start $(date -Is) commit $C gpu $gpu: vstitch_puzzle_n.py $s $* --cands flips --classes --fit_on onehop --gfeat xor --episodes 50 --arms vhybrid --tag $tag" > $L
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/vstitch_puzzle_n.py $s "$@" --cands flips --classes --fit_on onehop --gfeat xor --episodes 50 --arms vhybrid --tag $tag >> $L 2>&1; echo "end $(date -Is)" >> $L; }
for s in 0 1 2; do
  run $s $((1 + s % 3)) _p44_hyb50 --env puzzle-4x4-play-v0 --dir $R/puzzle44_rel_ev_ol &
  run $s $((1 + s % 3)) _p33_hyb50 --env puzzle-3x3-play-v0 --dir $R/puzzle_rel_ev_ol &
done
wait; echo "ALL DONE $(date -Is)"
