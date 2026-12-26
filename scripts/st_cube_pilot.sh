#!/bin/bash
# Cube domain pilot (owner fallback decision 2026-12-17 19:05: second manipulation domain; launched 2026-12-18 after the scene verdict).
# OGBench cube-single-play-v0, channel = cube xyz, regions = 4 strips along the table (st/cube_regions.py), margin 0.3, 1000 source trajectories.
# GPU: (A) stock references via impls/main.py, seed 0, 500k, eval every 100k, 20 episodes: HIQL (OGBench reports about 0.13) and GCIQL (about 0.68);
# (B) pilot.py pooled (centralised, all 1000 trajectories) and alone (4 strip agents), HIQLXY with the relative-channel low actor, 200k steps, eval every 50k,
# 10 episodes, params saved; each plain and with event goals 0.5 / 50. Seed 0 only (pilot). Then CPU graph eval at 200k for both alone variants:
# arms own_high, agraph_local, agraph_merged, agraph_single; agraph_merged + bridge 3.0; pooled + planner control; reach 2 radii (primary, as on mazes) and 4.
# Outputs: results/cube_rel[_ev]/, results/cube_ref/; logs logs/st/cube_*.log; driver logs/st/cube_pilot_driver.out ends ALL DONE.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; mkdir -p logs/st $R/cube_rel $R/cube_rel_ev $R/cube_ref
ENV=cube-single-play-v0; COMMON="--domain cube --env $ENV --split region --regions strips --n_traj 1000 --margin 0.3 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save"
ref() { gpu=$1; agent=$2; shift 2; log=logs/st/cube_ref_${agent}_s0.log; echo "start $(date -Is) ogbench impls main.py $agent $ENV seed 0 500k (stock reference, eval_episodes 20): $*" > $log
        (cd subgoal_teaching/ext/ogbench/impls && CUDA_VISIBLE_DEVICES=$gpu $PY main.py --env_name=$ENV --train_steps=500000 --eval_interval=100000 --eval_episodes=20 --video_episodes=0 --agent=agents/$agent.py "$@" --seed=0 --run_group=cube_ref --save_dir=$HOME/next_work/$R/cube_ref) >> $log 2>&1; echo "end $(date -Is)" >> $log; }
run() { gpu=$1; arm=$2; ev=$3; out=$R/cube_rel; extra=""; tag=""; if [ "$ev" = ev ]; then out=$R/cube_rel_ev; extra="--event_eps 0.5 --event_max 50"; tag="_ev"; fi
        log=logs/st/cube_${arm}${tag}_s0.log; echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm 0 $COMMON $extra --out $out" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm 0 $COMMON $extra --out $out >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f ref run; export PY C R ENV COMMON
ref 0 hiql --agent.high_alpha=3.0 --agent.low_alpha=3.0 --agent.subgoal_steps=10 & run 0 pooled plain &
ref 1 gciql --agent.alpha=1.0 & run 1 pooled ev &
run 2 alone plain & run 3 alone ev &
wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; dir=$2; shift 2; log=logs/st/cube_graph_${tag}_s0.log; echo "start $(date -Is) commit $C: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir 0 200000 --domain cube --env $ENV --regions strips --n_traj 1000 --margin 0.3 --moving 0.1 --rel_low --episodes 10 "$@" --tag _cube_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one
{ for v in "" _ev; do d=cube_rel$v
    echo "fleet$v $d --arms own_high,agraph_local,agraph_merged,agraph_single"
    echo "fleet_b3$v $d --arms agraph_merged --bridge 3.0"
    echo "fleet_r4$v $d --arms agraph_local,agraph_merged --reach_mult 4"
    echo "pooledgraph$v $d --agents $R/$d:$ENV:0:200000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"
  done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
