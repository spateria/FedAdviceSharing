#!/bin/bash
# Learned-channel gate (written 2026-12-26 evening; owner: "I need learned channel in paper 1"). Launch Monday 2026-12-28 after the IITS reboot:
#   cd /home/shubhamp/next_work && setsid nohup bash scripts/st_chan_gate.sh > logs/st/chan_driver.out 2>&1 &
# Design: docs/DESIGN_learned_channel_2026-12-26.md. Code: ogfleet/st/learn_channel.py (psi per agent, shared hop-cost head f, FedAvg of psi within a body,
# noise bottleneck, private decoders), ogfleet/st/vchan.py (the known-hop value map and the value map with a gap network, in the learned channel; --chan xy is
# the control that reproduces vstitch.py's vmap_node: smoke 26 Dec, 1 episode, tasks 1 and 3: 1.00 for every agent).
# Stage 1, point medium (4 quadrant agents, 100k, seeds 0-2), one GPU per seed. Stage 2, ant medium (300k, seeds 0-2) on GPU 3 in sequence, then GPUs 0-2 as they free.
# Arms per setting: xy control (map, vlocal, vcentral), learned aligned channel (map, mapnet, vlocal, vcentral), learned UNALIGNED channel (map; negative control: psi private, f shared).
# Pass mark (declared before the run): learned aligned known-hop map >= 0.75 x the xy-control known-hop map of the same seed, mean over agents, and worst agent >= 0.50, in every seed.
#   Point reference (vstitch vmap_node, 10 episodes, 3 seeds): 0.98 / 0.98 / 0.98, worst 0.94 / 0.94 / 0.92  -> pass needs >= 0.73 per seed.
#   Ant reference (vstitch vmap_node): 0.43 / 0.55 / 0.52; value map with network 0.88 -> the ant pass is judged on mapnet against 0.88 x 0.75 = 0.66.
# Predictions (written before the run):
#   P1 aligned psi passes on the point maze (the controller is untouched; Z is only the server's index).
#   P2 unaligned psi fails (< 0.30): the shared f alone does not align four private encoders (non-identifiability, docs/NOTES_subgoal_theory.md).
#   P3 bottleneck: on the ant (the point observation is x-y alone, so it has no body state to probe), at d = 2 the probe R^2 of z -> x-y is above 0.9 and of z -> body state below 0.3 (z carries position and not the body's state).
#   P4 the ant is lower than the point and mapnet beats map there, as in the given channel.
# Compute: learn_channel about 10 min per seed and setting on one GPU; vchan point about 30 min per seed; ant several hours per seed. Under 12 GPU-hours in all.
N=/home/shubhamp/next_work; cd $N; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$N/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; R=$N/subgoal_teaching/results; C=$(git -C ogfleet rev-parse --short HEAD); mkdir -p logs/st
run() { local g=$1 n=$2 s=$3; shift 3; l=logs/st/chan_$n.log; [ -f $l ] && grep -q '^end ' $l && grep -qE 'CHAN DONE|^DONE' $l && { echo "skip $n (finished)"; return; }; [ -f $l ] && { echo "rerun $n (log without a finish mark, moved to $l.killed)"; mv $l $l.killed.$(date +%s); }; echo "start $(date -Is) commit $C (ogfleet) gpu $g seed $s: $*" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet/st/$s "$@" >> $l 2>&1; echo "end $(date -Is)" >> $l; }
PT="--env pointmaze-medium-navigate-v0 --dir $R/region_rel --step 100000 --n_traj 400"; PV="$PT --reach_mult 0.7 --hop_max 30 --lift_k 1 --episodes 10"
AT="--env antmaze-medium-navigate-v0 --dir $R/region_rel_ant --step 300000 --n_traj 400"; AV="$AT --reach_mult 1.0 --hop_max 0 --lift_k 4 --episodes 10"
point() { s=$1; g=$2
  run $g learn_point_avg_s$s learn_channel.py $s $PT --d 2 --align avg --tag _point_avg
  run $g learn_point_none_s$s learn_channel.py $s $PT --d 2 --align none --tag _point_none
  run $g vchan_point_xy_s$s vchan.py $s $PV --chan xy --arms map,vlocal,vcentral --tag _point_xy
  run $g vchan_point_avg_s$s vchan.py $s $PV --chan $R/chan/chan_point_avg_s$s.msgpack --arms map,mapnet,vlocal,vcentral --tag _point_avg
  run $g vchan_point_none_s$s vchan.py $s $PV --chan $R/chan/chan_point_none_s$s.msgpack --arms map --tag _point_none; }
ant() { s=$1; g=$2
  run $g learn_ant_avg_s$s learn_channel.py $s $AT --d 2 --align avg --tag _ant_avg
  run $g learn_ant_none_s$s learn_channel.py $s $AT --d 2 --align none --tag _ant_none
  run $g vchan_ant_xy_s$s vchan.py $s $AV --chan xy --arms map,mapnet,vlocal,vcentral --tag _ant_xy
  run $g vchan_ant_avg_s$s vchan.py $s $AV --chan $R/chan/chan_ant_avg_s$s.msgpack --arms map,mapnet,vlocal,vcentral --tag _ant_avg
  run $g vchan_ant_none_s$s vchan.py $s $AV --chan $R/chan/chan_ant_none_s$s.msgpack --arms mapnet --tag _ant_none; }
( point 0 0; ant 1 0 ) & ( point 1 1; ant 2 1 ) & ( point 2 2 ) & ( ant 0 3 ) &
wait; echo "ALL DONE $(date -Is)"
