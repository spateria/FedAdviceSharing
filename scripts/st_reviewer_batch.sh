#!/bin/bash
# Reviewer items (owner 2026-12-19 16:00 "dont ask me"): (a) pooled-channel map and oracle map baselines; (b) low-volume adversary: one sender adds 5% or 10% false edges
# (2 to 4 edges), plain and strict; (c) shifted sender (+3 units) with 6 clean extra senders, plain and strict; (d) channel noise sigma 0.5 / 1 / 2 units on the map pipeline.
# Point (region_rel, 100k) and ant (region_rel_ant, 300k), seeds 0-2, 10 episodes. Commit e053f67. CPU, 10 parallel.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/rv_${tag}_s${seed}.log; echo "start $(date -Is) commit e053f67: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 10 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R
CL="0:clean:0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
{ for s in 0 1 2; do for spec in "point:region_rel:100000:pointmaze-medium-navigate-v0" "ant:region_rel_ant:300000:antmaze-medium-navigate-v0"; do IFS=: read n d st env <<< "$spec"
    echo "bases_$n $d $s $st --env $env --arms agraph_pooledmap,oracle,agraph_merged"
    for lv in 0.05 0.1; do f="0:fake:$lv,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
      echo "lowfake${lv}_plain_$n $d $s $st --env $env --arms agraph_merged --extra $f"
      echo "lowfake${lv}_strict_$n $d $s $st --env $env --arms agraph_merged --extra $f --reliable 0.35 --reliable_strict"; done
    echo "shift3_plain_$n $d $s $st --env $env --arms agraph_merged --extra $CL --corrupt 2:3"
    echo "shift3_strict_$n $d $s $st --env $env --arms agraph_merged --extra $CL --corrupt 2:3 --reliable 0.35 --reliable_strict"
    for sg in 0.5 1.0 2.0; do echo "noise${sg}_$n $d $s $st --env $env --arms agraph_local,agraph_merged --chan_noise $sg"; done
  done; done; } | xargs -P 10 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
