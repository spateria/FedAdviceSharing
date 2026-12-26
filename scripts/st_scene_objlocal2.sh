#!/bin/bash
# Object-local controller test on scene, variant 2 ('rooms': only drawer and window hidden unless the step names them; cube and buttons stay
# visible) plus the evaluation of every arm. Variant 1 ('all', scripts/st_scene_objlocal.sh) fell at pass mark A: pooled 0.08 at 100k against
# 0.34 unmasked, cube tasks collapsed, so the controller needs the cube in view while reaching. Same recipe otherwise: hand channel, event goals
# 1.0/100, 400 trajectories, margin 0.5, seed 0. GPU 1: pooled rooms 100k then alone rooms q2,3 200k; GPU 2: alone rooms q0,1 200k. The old
# driver was killed (its flag syntax changed); its remaining control trainings (alone ctl q2,3 on GPU 0, pooled ctl on GPU 3) are waited for.
# Then CPU graph evals: ol (all), ol2 (rooms), ctl (no mask) fleets at 200k and 100k; pooled + planner controls at 100k.
# Pass marks: (A) pooled rooms >= 0.15 at 100k; (B) room agents with the merged map > alone and >= 0.10 mean, worst agent reported; (C) ctl about 0.00.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; mkdir -p logs/st $R/scene_ol2
BASE="--domain scene --chan hand --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low --event_eps 1.0 --event_max 100 --eval_every 50000 --episodes 10 --save --obj_local rooms"
run() { gpu=$1; arm=$2; steps=$3; qs=$4; tag=$(echo "$qs" | tr -d ' -,'); log=logs/st/scene_ol2_${arm}_s0${tag:+_q$tag}.log
        echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm 0 $BASE --steps $steps ${qs:+--quadrants $qs} --out $R/scene_ol2" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm 0 $BASE --steps $steps ${qs:+--quadrants $qs} --out $R/scene_ol2 >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C R BASE
( run 1 pooled 100000 ""; run 1 alone 200000 "2,3" ) & run 2 alone 200000 "0,1" &
wait; while pgrep -f "pilot.py (alone|pooled) 0 --domain scene" > /dev/null; do sleep 60; done; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; dir=$2; step=$3; shift 3; log=logs/st/sceneol_graph_${tag}_${step}.log; echo "start $(date -Is) commit $C: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 $step --rel_low --domain scene --env scene-play-v0 --n_traj 400 --margin 0.5 --chan hand --graph_chan objects --moving 0.1 --episodes 10 "$@" --tag _ol_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one
{ for st in 200000 100000; do
    echo "fleet1 scene_ol $st --obj_local all --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet2 scene_ol2 $st --obj_local rooms --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet2_b3 scene_ol2 $st --obj_local rooms --arms agraph_merged --bridge 3.0"
    echo "ctl_fleet scene_ctl $st --arms own_high,agraph_local,agraph_merged,agraph_single"
  done
  echo "pooledgraph1 scene_ol 100000 --obj_local all --agents $R/scene_ol:scene-play-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  echo "pooledgraph2 scene_ol2 100000 --obj_local rooms --agents $R/scene_ol2:scene-play-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  echo "ctl_pooledgraph scene_ctl 100000 --agents $R/scene_ctl:scene-play-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
