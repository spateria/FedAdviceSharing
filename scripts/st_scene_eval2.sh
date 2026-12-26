#!/bin/bash
# Scene graph evaluation, second design (CPU): hand-channel controllers (results/scene_hand, alone agents at 200k), shared abstract
# graph in the object channel (--graph_chan objects, radius from moving windows), private grounding of each node into a hand target.
# Arms own_high, agraph_local, agraph_merged, agraph_single at margin 0.5; agraph_merged at margin 0 and a 0.3 gap with and without
# --bridge 3.0; seeds 0-2. Waits for the three alone runs to print DONE. Usage: scripts/st_scene_eval2.sh [step=200000]
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; D=subgoal_teaching/results/scene_hand; STEP=${1:-200000}
for s in 0 1 2; do while ! grep -q "^DONE" logs/st/scene_hand_alone_s$s.log 2>/dev/null; do sleep 60; done; done
C=$(git -C subgoal_teaching rev-parse --short HEAD); echo "alone runs done, eval starts $(date -Is) commit $C"
one() { tag=$1; seed=$2; shift 2; log=logs/st/${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py $D $seed $STEP --rel_low --domain scene --env scene-play-v0 --n_traj 400 --chan hand --graph_chan objects --moving 0.1 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY D C STEP
{ for s in 0 1 2; do echo "scene2_main $s --margin 0.5 --arms own_high,agraph_local,agraph_merged,agraph_single"
  for m in 0.0 -0.3; do echo "scene2_m$m $s --margin $m --arms agraph_merged"; echo "scene2_m${m}_b3 $s --margin $m --arms agraph_merged --bridge 3.0"; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
