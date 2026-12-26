#!/bin/bash
# Cube controller interface, option (a) grasp-aware handover (STATUS "Next step" 0000): eval-side rule, CPU only.
# Stage 1: the pooled agent (seed 0, 200k) with the planner on its own whole-data map, reach 2 and 4 radii, gate 0.5; traces on.
# Pass mark (declared now): pooled + planner within 0.1 of plain (0.26 at 200k). Stage 2 (fleet) only if stage 1 passes.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; ENV=cube-single-play-v0
one() { tag=$1; dir=$2; shift 2; log=logs/st/cube_grasp_${tag}_s0.log; echo "start $(date -Is) commit $C: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 200000 --domain cube --env $ENV --regions strips --n_traj 1000 --margin 0.3 --moving 0.1 --rel_low --episodes 10 "$@" --tag _cube_grasp_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R ENV
{ for r in 2 4; do for gt in 0.5 0.2; do
    echo "pooled_r${r}_g${gt} cube_rel --agents $R/cube_rel:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms agraph_local --reach_mult $r --grasp_gate $gt --trace"
  done; done; } | xargs -P 4 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
