#!/bin/bash
# ICML-ready reruns (owner 2026-12-20 "make the current paper icml ready"); reviewer panel items 1 and 2, evaluation only, CPU.
# (a) pooled-channel map and oracle maze graph next to the merged map, seeds 0-7, 50 episodes (was 3 seeds x 10 episodes in Table rev).
# (b) mixed fleet (two point agents, two ant agents, medium maze) at seeds 0-7, 50 episodes, every Table 1 arm plus same-body map, pooled map, oracle.
#     Ant controllers at 300k steps (Table 1 budget); the earlier 3-seed mixed rows used ant 200k.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; C=$(cd subgoal_teaching && git rev-parse --short HEAD)
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/e50_${tag}_s${seed}.log; echo "start $(date -Is) commit $C: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 50 "$@" --tag _e50_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R C
MIX="--agents $R/region_rel:pointmaze-medium-navigate-v0:0:100000,$R/region_rel:pointmaze-medium-navigate-v0:1:100000,$R/region_rel_ant:antmaze-medium-navigate-v0:2:300000,$R/region_rel_ant:antmaze-medium-navigate-v0:3:300000"
{ for s in 0 1 2 3 4 5 6 7; do
    echo "bases_point region_rel $s 100000 --env pointmaze-medium-navigate-v0 --arms agraph_pooledmap,oracle"
    echo "bases_ant region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --arms agraph_pooledmap,oracle"
    echo "mixed region_rel_mixed $s 300000 $MIX --arms own_high,direct,agraph_local,agraph_single,agraph_samebody,agraph_merged,agraph_pooledmap,oracle"
  done; } | xargs -P 12 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
