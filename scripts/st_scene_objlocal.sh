#!/bin/bash
# Object-local controller test on scene (owner 2026-12-18 "test it first"). Hypothesis: a room agent's skill carries across rooms once its
# low actor is invariant to the objects the map step does not name (HIQLXY.obj_mask, commit below); the earlier scene zero came from controllers
# that condition on the whole object configuration. Hand channel + event goals 1.0/100 (the best pooled controller so far, 0.24 / 0.34 at 100k),
# 400 trajectories, margin 0.5, seed 0. (A) pooled with obj_local, 100k: does masking cost the centralised controller? (B) alone room agents with
# obj_local, 200k (two processes); (C) alone room agents without obj_local, 200k (the control, same goals). Then CPU graph eval (object-channel map,
# private grounder, masked the same way) at 200k (primary) and 100k: arms own_high, agraph_local, agraph_merged, agraph_single; + bridge 3.0; pooled + planner control.
# Pass marks, declared now: (A) pooled obj_local >= 0.15 at 100k; (B) room agents with the merged map > alone and >= 0.10 mean, worst agent reported; (C) about 0.00 as before.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; mkdir -p logs/st $R/scene_ol $R/scene_ctl
BASE="--domain scene --chan hand --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low --event_eps 1.0 --event_max 100 --eval_every 50000 --episodes 10 --save"
run() { gpu=$1; arm=$2; ol=$3; steps=$4; qs=$5; out=$R/scene_ol; flag="--obj_local"; [ "$ol" = ctl ] && { out=$R/scene_ctl; flag=""; }
        tag=$(echo "$qs" | tr -d ' -,'); log=logs/st/scene_${ol}_${arm}_s0${tag:+_q$tag}.log
        echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm 0 $BASE $flag --steps $steps ${qs:+--quadrants $qs} --out $out" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm 0 $BASE $flag --steps $steps ${qs:+--quadrants $qs} --out $out >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C R BASE
run 0 pooled ol 100000 "" & run 1 alone ol 200000 "0,1" & run 2 alone ol 200000 "2,3" & run 3 alone ctl 200000 "0,1" &
wait; run 0 alone ctl 200000 "2,3" & run 3 pooled ctl 100000 "" & wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; dir=$2; step=$3; shift 3; log=logs/st/sceneol_graph_${tag}_${step}.log; echo "start $(date -Is) commit $C: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 $step --rel_low --domain scene --env scene-play-v0 --n_traj 400 --margin 0.5 --chan hand --graph_chan objects --moving 0.1 --episodes 10 "$@" --tag _ol_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one
{ for st in 200000 100000; do
    echo "fleet scene_ol $st --obj_local --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet_b3 scene_ol $st --obj_local --arms agraph_merged --bridge 3.0"
    echo "ctl_fleet scene_ctl $st --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "ctl_fleet_b3 scene_ctl $st --arms agraph_merged --bridge 3.0"
  done
  echo "pooledgraph scene_ol 100000 --obj_local --agents $R/scene_ol:scene-play-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  echo "ctl_pooledgraph scene_ctl 100000 --agents $R/scene_ctl:scene-play-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
