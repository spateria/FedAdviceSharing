#!/bin/bash
# Cube grasp-aware handover, stage 2 (stage 1 passed 20:30: pooled + planner 0.46 to 0.60 against 0.26 plain): the fleet of 4 strip agents (alone, seed 0, 200k).
# Arms own_high (alone), agraph_local (own map), agraph_merged, agraph_single (source 0), merged + bridge 3.0; gate 0.5 and 0.2; reach 2 and 4. Plain and event-trained fleets. CPU.
# Declared before the result: primary = gate 0.5, reach 2 (the best pooled setting), plain fleet. Report mean over 4 agents and the worst agent.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; ENV=cube-single-play-v0
one() { tag=$1; dir=$2; shift 2; log=logs/st/cube_grasp_${tag}_s0.log; echo "start $(date -Is) commit $C: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 200000 --domain cube --env $ENV --regions strips --n_traj 1000 --margin 0.3 --moving 0.1 --rel_low --episodes 10 "$@" --tag _cube_grasp_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R ENV
{ for v in "" _ev; do d=cube_rel$v; for r in 2 4; do for gt in 0.5 0.2; do
    echo "fleet${v}_r${r}_g${gt} $d --arms own_high,agraph_local,agraph_merged,agraph_single --reach_mult $r --grasp_gate $gt"
    echo "fleet${v}_b3_r${r}_g${gt} $d --arms agraph_merged --bridge 3.0 --reach_mult $r --grasp_gate $gt"
  done; done; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
