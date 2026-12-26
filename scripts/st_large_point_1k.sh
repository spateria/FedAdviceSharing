#!/bin/bash
# Point large rerun with the stock data budget (owner decision 2026-12-17 19:05: appendix + stock rerun): source pool 1000 trajectories, 1M steps,
# eval every 200k, params saved; region split (quadrants, centre 18,12, margin 2), 4 agents per seed as two processes (quadrants 0,1 and 2,3), seeds 0-2 on GPUs 0-2;
# point pooled reference (1000 trajectories, 1M) seeds 0-2 on GPU 3 (two at a time). Waits for the scene stock training to finish (same condition as st_scene_stock_eval.sh).
# Then the CPU graph eval at 1M: all-point fleet (arms own_high, graph_merged, agraph_local, agraph_merged, agraph_single; agraph_merged + bridge 3.0),
# mixed fleet with the new point agents (q0, q1 at 1M) and the old ant agents (q2, q3 at 300k), and the pooled + planner control.
# Outputs: results/large_rel_point_1k/, results/large_rel_mixed_1k/; logs logs/st/large1k_*.log; driver logs/st/large_point_1k_driver.out ends ALL DONE.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; OUT=$R/large_rel_point_1k; mkdir -p logs/st $OUT $R/large_rel_mixed_1k
ENV=pointmaze-large-navigate-v0; D=$R/scene_stock
while ! grep -q "ALL DONE" logs/st/scene_stock_driver.out 2>/dev/null || [ ! -f $D/pooled_s0_step1000000.msgpack ] || [ ! -f $D/pooled_s1_step1000000.msgpack ]; do sleep 120; done
echo "scene training done, start $(date -Is) commit $C"
run() { gpu=$1; arm=$2; seed=$3; extra=$4; tag=$(echo "$extra" | tr -d ' -,'); log=logs/st/large1k_point_${arm}_s${seed}${tag:+_$tag}.log
        echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm $seed --env $ENV --split region --n_traj 1000 --margin 2.0 --rel_low --steps 1000000 --eval_every 200000 --save --out $OUT $extra" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed --env $ENV --split region --n_traj 1000 --margin 2.0 --rel_low --steps 1000000 --eval_every 200000 --save --out $OUT $extra >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C ENV OUT
for s in 0 1 2; do bash -c "run $s alone $s '--quadrants 0,1' & run $s alone $s '--quadrants 2,3' & wait" & done
bash -c "run 3 pooled 0 '' & run 3 pooled 1 '' & wait; run 3 pooled 2 ''" &
wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; seed=$2; shift 2; log=logs/st/large1k_graph_${tag}_s${seed}.log; echo "start $(date -Is) commit $C seed $seed: $*" > $log; $PY -I subgoal_teaching/st/graph_eval.py "$@" --rel_low --tag _large1k_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export R
ARMS=own_high,graph_merged,agraph_local,agraph_merged,agraph_single
MIX="--agents $OUT:$ENV:0:1000000,$OUT:$ENV:1:1000000,$R/large_rel_ant:antmaze-large-navigate-v0:2:300000,$R/large_rel_ant:antmaze-large-navigate-v0:3:300000"
{ for s in 0 1 2; do echo "point $s $OUT $s 1000000 --env $ENV --arms $ARMS"
  echo "point_b3 $s $OUT $s 1000000 --env $ENV --arms agraph_merged --bridge 3.0"
  echo "mixed $s $R/large_rel_mixed_1k $s 300000 --arms $ARMS $MIX"
  echo "mixed_b3 $s $R/large_rel_mixed_1k $s 300000 --arms agraph_merged --bridge 3.0 $MIX"
  echo "pooledgraph $s $OUT $s 1000000 --env $ENV --agents $OUT:$ENV:0:1000000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,graph_local,agraph_local"; done; } | xargs -P 8 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
