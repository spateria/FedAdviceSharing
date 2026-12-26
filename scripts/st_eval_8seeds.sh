#!/bin/bash
# 50-episode protocol (owner "fix all", 2026-12-19): every Table 1 arm for seeds 0-7 at 50 episodes per task, plus the TTGS and direct rows; mazes and puzzle.
# Waits for the 8-seed training (logs/st/rerun_8seeds_driver.out 'ALL DONE'). CPU, 10 parallel. Tag prefix e50. Aggregate with st/aggregate.py.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
until grep -q "ALL DONE" logs/st/rerun_8seeds_driver.out 2>/dev/null; do sleep 300; done; echo "start $(date -Is)"
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/e50_${tag}_s${seed}.log; echo "start $(date -Is) commit 4d5756b: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 50 "$@" --tag _e50_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R
FA="--arms own_high,direct,agraph_local,agraph_merged,agraph_single,ttgs_own"
{ for s in 0 1 2 3 4 5 6 7; do
    echo "puzzle puzzle_rel_ev_ol $s 200000 --domain puzzle --env puzzle-3x3-play-v0 --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --obj_local all --arms own_high,direct,agraph_local,agraph_merged,agraph_single"
    echo "puzzle_pooled puzzle_rel_ev_ol $s 200000 --domain puzzle --env puzzle-3x3-play-v0 --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --obj_local all --agents $R/puzzle_rel_ev_ol:puzzle-3x3-play-v0:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local"
    echo "point region_rel $s 100000 --env pointmaze-medium-navigate-v0 $FA"
    echo "point_pooled region_rel $s 100000 --env pointmaze-medium-navigate-v0 --agents $R/region_rel:pointmaze-medium-navigate-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local,ttgs_own"
    echo "ant region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 $FA"
    echo "ant_pooled region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --agents $R/region_rel_ant:antmaze-medium-navigate-v0:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local,ttgs_own"
    echo "large large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --margin 2 $FA"
    echo "large_b3 large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --margin 2 --arms agraph_merged --bridge 3.0"
    echo "large_pooled large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --agents $R/large_rel_ant:antmaze-large-navigate-v0:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local,ttgs_own"
  done
  for s in 0 1 2; do for g in 1x2:2 2x3:6; do grid=${g%%:*}; n=${g##*:}
    echo "point_grid$grid region_rel_grid$grid $s 100000 --env pointmaze-medium-navigate-v0 --grid $grid --n_agents $n --arms own_high,direct,agraph_local,agraph_merged,agraph_single"; done; done
} | xargs -P 10 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
