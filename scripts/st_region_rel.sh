#!/bin/bash
# Region experiment with the relative (body-local) controller for one seed: alone, teach, teach_nofilter, pooled in parallel,
# then swap the pooled high actor into each alone agent at 60k and 100k. Usage: st_region_rel.sh <gpu> <seed>
G=$1; S=$2; D=~/next_work/subgoal_teaching/results/region_rel; L=~/next_work/logs/st; P=~/anaconda3/envs/fst/bin/python
cd ~/next_work/subgoal_teaching
export CUDA_VISIBLE_DEVICES=$G XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
X="--split region --n_traj 400 --rel_low --steps 100000 --eval_every 20000 --save --out $D"
$P st/pilot.py alone $S $X > $L/rel_alone_s$S.log 2>&1 & A=$!
$P st/pilot.py pooled $S $X > $L/rel_pooled_s$S.log 2>&1 & B=$!
$P st/pilot.py teach $S $X > $L/rel_teach_s$S.log 2>&1 &
$P st/pilot.py teach_nofilter $S $X > $L/rel_teach_nofilter_s$S.log 2>&1 &
wait $A $B
for st in 60000 100000; do $P st/swap_eval.py $D $S $st --rel_low > $L/rel_swap_s${S}_$st.log 2>&1; done
wait; echo REL_DONE
