#!/bin/bash
# Reliability-weighted merge (owner go 2026-12-17 13:50). Overlap fleet on the medium maze: the 4 quadrant receivers plus 6 map-only
# senders (quadrants 0,1 get two, 2,3 get one: 10 senders, 3/3/2/2 per region), disjoint trajectory slices per region (same total data).
# Faults on 3 of the 6 extras (one in q0, q1, q2): fake = false edges (1.0 x its real edge count), jitter = node noise sigma 1.5, cost = costs x 0.2.
# Each fault with the plain union and with the reliability rule (--reliable 0.35, pre-set from the smoke run: clean senders 0.0-0.28, fakers 0.52-0.74).
# Controls: base (4 agents, plain), dup (10 clean senders, plain), dup_r (10 clean, rule on: the rule must not hurt).
# Point medium 100k then ant medium 300k; seeds 0-2; CPU; arm agraph_merged. Usage: scripts/st_reliable.sh
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results
CLEAN="0:clean:0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
fault() { echo "0:$1:$2,0:clean:0,1:$1:$2,1:clean:0,2:$1:$2,3:clean:0"; }
one() { body=$1; seed=$2; cond=$3; extra=$4; rel=$5
        case $body in point) dir=region_rel; env=pointmaze-medium-navigate-v0; step=100000;; ant) dir=region_rel_ant; env=antmaze-medium-navigate-v0; step=300000;; esac
        log=logs/st/reliable_${body}_${cond}_s${seed}.log; echo "start $(date -Is) commit $C: $body $cond extra=$extra reliable=$rel" > $log
        X=""; [ -n "$extra" ] && X="--extra $extra"
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --env $env --arms agraph_merged --episodes 10 $X --reliable $rel --tag _rel_${cond} >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one fault; export PY C R CLEAN
for body in point ant; do
{ for s in 0 1 2; do
    echo "$body $s base '' 0"; echo "$body $s dup $CLEAN 0"; echo "$body $s dup_r $CLEAN 0.35"
    for f in fake:1.0 jitter:1.5 cost:0.2; do k=${f%%:*}; lv=${f##*:}; echo "$body $s $k $(fault $k $lv) 0"; echo "$body $s ${k}_r $(fault $k $lv) 0.35"; done
  done; } | xargs -P 9 -L 1 bash -c 'one $0 "$@"'
  echo "$body DONE $(date -Is)"
done
echo "ALL DONE $(date -Is)"
