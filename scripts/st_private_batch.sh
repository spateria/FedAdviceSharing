#!/bin/bash
# Gap 1 step 1 (owner 2026-12-20 "go"): agents describe places in private coordinates (rotation, mirror, scale, shift; st/align.py), maps are sent
# in those coordinates, the server aligns them from map shape and exit points only. Arms per agent: own map (private frame), plain union of
# private-frame maps, aligned merge (the method), merge with the true alignment (control), shared x-y merge at the controllers' margin (today's method).
# Medium point (100k) and ant (300k) mazes; map overlap margin 2 (controllers' margin), 4, 6 units; seeds 0-7; 50 episodes. CPU only.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; C=$(cd subgoal_teaching && git rev-parse --short HEAD)
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/pv_${tag}_s${seed}.log; echo "start $(date -Is) commit $C: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 50 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R C
ARMS=agraph_privlocal,agraph_private,agraph_aligned,agraph_truealign,agraph_merged
{ for m in 6 4 2; do for s in 0 1 2 3 4 5 6 7; do
    echo "priv_m${m}_point region_rel $s 100000 --env pointmaze-medium-navigate-v0 --private similarity --map_margin $m --arms $ARMS"
    echo "priv_m${m}_ant region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --private similarity --map_margin $m --arms $ARMS"
  done; done; } | xargs -P 12 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
