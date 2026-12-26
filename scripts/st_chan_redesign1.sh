#!/bin/bash
# Learned channel, redesign 1 (26 Dec 2026 23:40), after the point gate FAILED (aligned learned known-hop map 0.00 to 0.20 per agent, every seed).
# Diagnosis: the channel folds regions of different agents onto each other (agents 1 and 3: 96% of agent 1's states have an agent 3 state within
# the cover radius in Z, half of them more than 3 units apart in x-y), while it is injective within each agent's own data. The design note's fail plan
# names the bottleneck strength second; the norm penalty beta * ||z||^2 rewards folding directly and was of the same size as the fit loss (0.01 vs 0.04).
# Variants, point medium, seeds 0-2, otherwise the gate's flags: b0 = beta 0 (noise 1.0 kept); b0n03 = beta 0 and noise 0.3.
# Prediction (written before the run): b0 cuts the fold share of pair (1, 3) below 0.1 and the aligned known-hop map passes the point mark (>= 0.70 / 0.75 / 0.75)
# in at least two seeds; if b0 still folds, the cause is not the penalty and redesign 2 needs an anchor (shared within-body decoder by FedAvg).
# Trainings run on GPU 3 (seed 0) and on GPUs 0 and 1 once the gate's point arms there have finished; evaluations (map arm only) on the same GPU.
N=/home/shubhamp/next_work; cd $N; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$N/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; R=$N/subgoal_teaching/results; C=$(git -C ogfleet rev-parse --short HEAD); mkdir -p logs/st
run() { local g=$1 n=$2 s=$3; shift 3; local l=logs/st/chan_$n.log; [ -f $l ] && grep -q '^end ' $l && grep -qE 'CHAN DONE|^DONE' $l && { echo "skip $n (finished)"; return; }; [ -f $l ] && { echo "rerun $n"; mv $l $l.killed.$(date +%s); }; echo "start $(date -Is) commit $C (ogfleet) gpu $g seed $s: $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/$s "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
PT="--env pointmaze-medium-navigate-v0 --dir $R/region_rel --step 100000 --n_traj 400"; PV="$PT --reach_mult 0.7 --hop_max 30 --lift_k 1 --episodes 10"
chain() { local s=$1 g=$2
  run $g learn_point_b0_s$s learn_channel.py $s $PT --d 2 --align avg --beta 0 --tag _point_b0
  run $g learn_point_b0n03_s$s learn_channel.py $s $PT --d 2 --align avg --beta 0 --noise 0.3 --tag _point_b0n03
  run $g vchan_point_b0_s$s vchan.py $s $PV --chan $R/chan/chan_point_b0_s$s.msgpack --arms map --tag _point_b0
  run $g vchan_point_b0n03_s$s vchan.py $s $PV --chan $R/chan/chan_point_b0n03_s$s.msgpack --arms map --tag _point_b0n03
}
waitgate() { until grep -q '^DONE' logs/st/chan_vchan_point_avg_s$1.log 2>/dev/null && grep -q '^DONE' logs/st/chan_vchan_point_none_s$1.log 2>/dev/null; do sleep 60; done; }
( chain 0 3 ) & ( waitgate 1; chain 1 0 ) & ( waitgate 2; chain 2 1 ) & wait; echo "ALL DONE $(date -Is)"
