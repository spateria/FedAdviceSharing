#!/bin/bash
# Humanoid medium maze fleet: the zero-code-change generalisation test (owner approved 2026-12-22 20:20; commit f07b914). New body (humanoidmaze-medium-navigate-v0,
# 69-d observation, 21-d action, x-y at obs[:2]), same channel, same quadrant split as the ant (centre 10,10, margin 2, 400 source trajectories), 500k steps
# (checkpoints every 100k so 300k can be evaluated too), 5 episodes per training eval. Seeds 0-2 on GPU = seed: alone quadrants 0,1 and 2,3 in parallel, then pooled.
# After training: graph_eval at 50 episodes (CPU) with the ant arms, fleet and pooled, at step 500000.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results; out=$R/region_rel_humanoid; ENV=humanoidmaze-medium-navigate-v0
X="--env $ENV --split region --n_traj 400 --margin 2.0 --rel_low --steps 500000 --eval_every 100000 --episodes 5 --save --out $out"
run() { gpu=$1; arm=$2; seed=$3; extra=$4; tag=$(echo "$extra" | tr -d ' -,'); log=logs/st/humanoid_${arm}_s${seed}${tag:+_$tag}.log
        echo "start $(date -Is) commit f07b914 gpu $gpu: pilot.py $arm $seed $X $extra" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed $X $extra >> $log 2>&1; echo "end $(date -Is)" >> $log; }
for s in 0 1 2; do ( run $s alone $s '--quadrants 0,1' & run $s alone $s '--quadrants 2,3' & wait; run $s pooled $s '' ) & done; wait; echo "TRAINING DONE $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
ev() { tag=$1; seed=$2; shift 2; log=logs/st/humanoid_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit f07b914: graph_eval.py $R/region_rel_humanoid $seed 500000 --rel_low --episodes 50 $*" > $log
       $PY -I subgoal_teaching/st/graph_eval.py $R/region_rel_humanoid $seed 500000 --env $ENV --rel_low --episodes 50 "$@" --tag _hum_e50_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
for s in 0 1 2; do ev fleet $s --arms own_high,direct,agraph_local,agraph_merged,agraph_single & ev pooled $s --agents $R/region_rel_humanoid:$ENV:0:500000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local & done; wait
echo "ALL DONE $(date -Is)"
