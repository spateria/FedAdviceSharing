#!/bin/bash
# Bottleneck test for one seed: train alone + pooled (100 traj/agent, saving params), then swap the pooled high actor into
# each alone agent at steps 60k and 100k. Usage: st_swap.sh <gpu> <seed>
G=$1; S=$2; D=~/next_work/subgoal_teaching/results/swap; L=~/next_work/logs/st; P=~/anaconda3/envs/fst/bin/python
cd ~/next_work/subgoal_teaching
export CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
X="--n_traj 100 --steps 100000 --eval_every 20000 --save --out $D"
$P st/pilot.py alone $S $X > $L/swap_alone_s$S.log 2>&1 &
$P st/pilot.py pooled $S $X > $L/swap_pooled_s$S.log 2>&1 &
wait
for st in 60000 100000; do $P st/swap_eval.py $D $S $st > $L/swap_eval_s${S}_$st.log 2>&1; done
echo SWAP_DONE
