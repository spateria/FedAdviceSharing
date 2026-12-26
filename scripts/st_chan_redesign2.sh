#!/bin/bash
# Learned channel, redesign 2 (26 Dec 2026 23:55): the anchor decoder. After the point gate FAILED in every arm (folds across agents) and redesign 1
# (beta 0) left the folds in place, learn_channel.py --anchor dec trains, with psi, one decoder per body from the code to the agent's private goal
# interface (x-y), averaged by the server like psi (weights only). One shared decoder cannot return two places for one code.
# Point medium, seeds 0-2, the gate's flags otherwise (beta 1e-3, noise 1.0, d 2); arms map, vlocal, vcentral (10 episodes).
# Prediction (written before the run): fold share below 0.05 for every pair; aligned known-hop map >= 0.70 / 0.75 / 0.75 (the gate's point mark) in all
# three seeds; own value stays near the given channel's 0.1 to 0.2 (the noise control). If the map passes but the probe R^2 z -> x-y is above 0.99,
# the channel is x-y re-parametrised, and the ant (29-d observation, body state) is the test that matters next.
N=/home/shubhamp/next_work; cd $N; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$N/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; R=$N/subgoal_teaching/results; C=$(git -C ogfleet rev-parse --short HEAD); mkdir -p logs/st
run() { local g=$1 n=$2 s=$3; shift 3; local l=logs/st/chan_$n.log; [ -f $l ] && grep -q '^end ' $l && grep -qE 'CHAN DONE|^DONE' $l && { echo "skip $n (finished)"; return; }; [ -f $l ] && { echo "rerun $n"; mv $l $l.killed.$(date +%s); }; echo "start $(date -Is) commit $C (ogfleet) gpu $g script $s: $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/$s "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
PT="--env pointmaze-medium-navigate-v0 --dir $R/region_rel --step 100000 --n_traj 400"; PV="$PT --reach_mult 0.7 --hop_max 30 --lift_k 1 --episodes 10"
chain() { local s=$1 g=$2
  run $g learn_point_anc_s$s learn_channel.py $s $PT --d 2 --align avg --anchor dec --lam 1 --tag _point_anc
  run $g vchan_point_anc_s$s vchan.py $s $PV --chan $R/chan/chan_point_anc_s$s.msgpack --arms map,vlocal,vcentral --tag _point_anc
}
( chain 0 2; chain 1 2 ) & ( chain 2 3 ) & wait; echo "ALL DONE $(date -Is)"
