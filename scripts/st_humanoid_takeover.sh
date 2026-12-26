#!/bin/bash
# Takeover of st_humanoid_train.sh (2026-12-22 23:10): the alone runs (seeds 0-2, GPU = seed, started 20:18) keep running; pooled seeds 0-2 start now on the idle GPU 3
# instead of after the alone runs; graph_eval per seed starts as soon as that seed's alone pair and pooled are done. Same recipe and arms as st_humanoid_train.sh.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results; out=$R/region_rel_humanoid; ENV=humanoidmaze-medium-navigate-v0
X="--env $ENV --split region --n_traj 400 --margin 2.0 --rel_low --steps 500000 --eval_every 100000 --episodes 5 --save --out $out"
declare -A ALONE=([0]="3174891 3174895" [1]="3174892 3174893" [2]="3174896 3174898")
waitpids() { for p in $*; do while kill -0 $p 2>/dev/null; do sleep 60; done; done; }
ev() { tag=$1; seed=$2; shift 2; log=logs/st/humanoid_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit f07b914: graph_eval.py $R/region_rel_humanoid $seed 500000 --rel_low --episodes 50 $*" > $log
       CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu $PY -I subgoal_teaching/st/graph_eval.py $R/region_rel_humanoid $seed 500000 --env $ENV --rel_low --episodes 50 "$@" --tag _hum_e50_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
for s in 0 1 2; do
  ( log=logs/st/humanoid_pooled_s$s.log; echo "start $(date -Is) commit f07b914 gpu 3: pilot.py pooled $s $X" > $log
    CUDA_VISIBLE_DEVICES=3 $PY -I subgoal_teaching/st/pilot.py pooled $s $X >> $log 2>&1; echo "end $(date -Is)" >> $log
    waitpids ${ALONE[$s]}; echo "seed $s training done $(date -Is)"
    ev fleet $s --arms own_high,direct,agraph_local,agraph_merged,agraph_single & ev pooled $s --agents $R/region_rel_humanoid:$ENV:0:500000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local & wait
    echo "seed $s eval done $(date -Is)" ) &
done; wait; echo "ALL DONE $(date -Is)"
