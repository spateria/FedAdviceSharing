#!/bin/bash
# Relaunch of the puzzle-4x4 merged-map and reference arms after the fold-diagnostic fix in graph_eval.py (the first launch, 21 Dec 21:27, never reached an agent line in 15 h).
# Same flags as st_puzzle44_eval.sh but 50 episodes per task, to match the stitching tables. Policy stays on the CPU as in every other map eval. GPU 1 for the JAX runtime only.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-4x4-play-v0; D=puzzle44_rel_ev_ol; C=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; s=$2; shift 2; log=logs/st/p44_graph_${tag}_e50_s$s.log; echo "start $(date -Is) commit $C seed $s: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$D $s 200000 --domain puzzle --env $ENV --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --rel_low --obj_local all --episodes 50 "$@" --tag _p44_${tag}_e50 >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV D C
{ for s in 0 1 2; do
  echo "fleet $s --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
  echo "pooled $s --agents $R/$D:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
