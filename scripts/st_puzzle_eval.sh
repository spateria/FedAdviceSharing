#!/bin/bash
# Puzzle graph eval at 200k (commit b53de73), replacing the eval stage of st_puzzle_pilot.sh (driver killed 21:55 after the early read showed the reach rule
# hands goals 1 flip away that need 5 presses): --reach_mult 0.5 (reach 0.4 < 1.0, so the planner always hands the next configuration on the path, one press).
# Early read at 150k, pooled, reach 2 radii: own high actor 0.00, direct 0.00, planner 0.20 (task 1 solved 10/10 in about 40 steps; tasks 2-5 failed because the pick was the goal or a 2-press node).
# Pass marks as declared in st_puzzle_pilot.sh: (A) pooled + planner above pooled plain (0.00 at 200k); (B) fleet merged map above own map and alone, worst agent, direct failing.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-3x3-play-v0
for f in logs/st/puzzle_alone_ev_ol_s0.log logs/st/puzzle_alone_ev_s0.log logs/st/puzzle_pooled_ev_s0.log; do until grep -q "^end " $f 2>/dev/null; do sleep 60; done; done; echo "training done $(date -Is)"
one() { tag=$1; dir=$2; shift 2; log=logs/st/puzzle_graph_${tag}_s0.log; echo "start $(date -Is) commit b53de73: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 200000 --domain puzzle --env $ENV --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --rel_low --episodes 10 "$@" --tag _puzzle_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV
{ echo "fleet_ev_ol puzzle_rel_ev_ol --obj_local all --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
  echo "fleet_ev_ol_b3 puzzle_rel_ev_ol --obj_local all --arms agraph_merged --bridge 3.0"
  echo "fleet_ev puzzle_rel_ev --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
  for v in _ev_ol _ol _ev; do ol=""; case $v in *_ol) ol="--obj_local all";; esac
    echo "pooled$v puzzle_rel$v $ol --agents $R/puzzle_rel$v:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
