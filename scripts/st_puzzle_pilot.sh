#!/bin/bash
# Puzzle domain pilot (commit b53de73; the second manipulation domain named in the owner's 2026-12-17 19:05 decision, cube or puzzle; cube done 18 Dec: map not needed on an open table).
# OGBench puzzle-3x3-play-v0 (on disk). Channel = 9 lights; map = the lights-out graph (CPU check: merged 512 nodes, 1898 edges, 1 part; tasks need 4 to 9 presses;
# own band maps miss the start or goal node of 4 of 5 tasks for 3 of 4 agents). Regions = bands of the light count 0-3 / 4 / 5 / 6-9, margin 1 light, 1000 trajectories.
# Training (pilot.py, HIQLXY, relative-channel low actor, 200k, eval every 50k, 10 episodes, params saved), seed 0:
#   GPU 0 pooled, event goals 0.5/50, object-local 'all' (the design: the low actor sees the arm, the flip pattern and the named buttons only)
#   GPU 1 alone (4 band agents), event goals, object-local      GPU 2 alone, event goals, NO mask (control for the invariance claim)
#   GPU 3 pooled, plain goals, object-local (control for event goals), then pooled, event goals, no mask
# Then CPU graph eval at 200k (--radius_frac 0.4 so configurations one light apart stay distinct; --moving 0.5): fleet arms direct, own_high, agraph_local, agraph_merged,
# agraph_single, merged + bridge 3.0; pooled controls own_high, direct, agraph_local. Pass marks declared now: (A) pooled + planner at or above pooled plain (own high actor);
# (B) fleet merged map above own map and alone, worst agent reported, with direct failing (a goal several flips away is no single press).
# Waits for the cube seed training on the GPUs (logs/st/cube_seeds_driver.out 'training done').
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-3x3-play-v0; mkdir -p $R/puzzle_rel logs/st
until grep -q "training done" logs/st/cube_seeds_driver.out 2>/dev/null; do sleep 60; done; echo "cube training done, start $(date -Is)"
COMMON="--domain puzzle --env $ENV --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save"
run() { gpu=$1; arm=$2; tag=$3; shift 3; out=$R/puzzle_rel$tag; mkdir -p $out; log=logs/st/puzzle_${arm}${tag}_s0.log; echo "start $(date -Is) commit b53de73 gpu $gpu: pilot.py $arm 0 $COMMON $* --out $out" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm 0 $COMMON "$@" --out $out >> $log 2>&1; echo "end $(date -Is)" >> $log; }
EV="--event_eps 0.5 --event_max 50"
run 0 pooled _ev_ol $EV --obj_local all &
run 1 alone _ev_ol $EV --obj_local all &
run 2 alone _ev $EV &
( run 3 pooled _ol --obj_local all; run 3 pooled _ev $EV ) &
wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; dir=$2; shift 2; log=logs/st/puzzle_graph_${tag}_s0.log; echo "start $(date -Is) commit b53de73: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 200000 --domain puzzle --env $ENV --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --rel_low --episodes 10 "$@" --tag _puzzle_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV
{ echo "fleet_ev_ol puzzle_rel_ev_ol --obj_local all --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
  echo "fleet_ev_ol_b3 puzzle_rel_ev_ol --obj_local all --arms agraph_merged --bridge 3.0"
  echo "fleet_ev puzzle_rel_ev --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
  for v in _ev_ol _ol _ev; do ol=""; case $v in *_ol) ol="--obj_local all";; esac
    echo "pooled$v puzzle_rel$v $ol --agents $R/puzzle_rel$v:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
