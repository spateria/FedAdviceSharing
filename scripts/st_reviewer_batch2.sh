#!/bin/bash
# Receiver-side verification (agraph_verify) against the low-volume adversary and on the clean map. Point/ant, seeds 0-2, 10 episodes. Commit 54ec5d6. CPU, 6 parallel.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/rv_${tag}_s${seed}.log; echo "start $(date -Is) commit 54ec5d6: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 10 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R
{ for s in 0 1 2; do for spec in "point:region_rel:100000:pointmaze-medium-navigate-v0" "ant:region_rel_ant:300000:antmaze-medium-navigate-v0"; do IFS=: read n d st env <<< "$spec"
    echo "verify_clean_$n $d $s $st --env $env --arms agraph_verify"
    for lv in 0.05 0.1; do echo "verify_lowfake${lv}_$n $d $s $st --env $env --arms agraph_verify --extra 0:fake:$lv,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"; done
  done; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
