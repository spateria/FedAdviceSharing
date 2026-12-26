#!/bin/bash
# Scene graph evaluation (CPU): own high level vs own graph vs merged graph vs single-source frozen graph, room split margin 0.5;
# then the margin sweep with and without the bridge. Usage: scripts/st_scene_eval.sh [step=200000]
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/scene_rel; C=$(git -C subgoal_teaching rev-parse --short HEAD); STEP=${1:-200000}
one() { tag=$1; seed=$2; shift 2; log=logs/st/${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py $D $seed $STEP --rel_low --domain scene --env scene-play-v0 --n_traj 400 --moving 0.1 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C STEP
{ for s in 0 1 2; do echo "scene_main $s --margin 0.5 --arms own_high,agraph_local,agraph_merged,agraph_single"
  for m in 0.0 -0.3; do echo "scene_m$m $s --margin $m --arms agraph_merged"; echo "scene_m${m}_b3 $s --margin $m --arms agraph_merged --bridge 3.0"; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
