#!/bin/bash
# Puzzle seeds 1, 2 (commit b53de73), the design variant only: event goals 0.5/50 + object-local mask, bands, margin 1, 1000 trajectories, 200k, params saved.
# Queued 22:00 on 18 Dec behind the seed-0 training (GPUs 1-3 idle otherwise overnight; GPU 0 runs the stock references). Alone s1 GPU 1, alone s2 GPU 2, pooled s1 then s2 GPU 3.
# Then CPU graph eval at 200k, --reach_mult 0.5 (one press per planner step): fleet direct, own_high, own map, merged, single, merged + bridge; pooled own_high, direct, planner.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-3x3-play-v0
for f in logs/st/puzzle_alone_ev_ol_s0.log logs/st/puzzle_alone_ev_s0.log logs/st/puzzle_pooled_ev_s0.log; do until grep -q "^end " $f 2>/dev/null; do sleep 60; done; done; echo "seed 0 training done, start $(date -Is)"
COMMON="--domain puzzle --env $ENV --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save --event_eps 0.5 --event_max 50 --obj_local all"
run() { gpu=$1; arm=$2; seed=$3; log=logs/st/puzzle_${arm}_ev_ol_s${seed}.log; echo "start $(date -Is) commit b53de73 gpu $gpu: pilot.py $arm $seed $COMMON --out $R/puzzle_rel_ev_ol" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed $COMMON --out $R/puzzle_rel_ev_ol >> $log 2>&1; echo "end $(date -Is)" >> $log; }
run 1 alone 1 & run 2 alone 2 & ( run 3 pooled 1; run 3 pooled 2 ) & wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; seed=$2; shift 2; log=logs/st/puzzle_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit b53de73: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/puzzle_rel_ev_ol $seed 200000 --domain puzzle --env $ENV --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --rel_low --episodes 10 --obj_local all "$@" --tag _puzzle_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV
{ for s in 1 2; do
    echo "fleet_ev_ol $s --arms direct,own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet_ev_ol_b3 $s --arms agraph_merged --bridge 3.0"
    echo "pooled_ev_ol $s --agents $R/puzzle_rel_ev_ol:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
