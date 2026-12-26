#!/bin/bash
# 2026-12-25 withholding (owner: "Do it now"): each agent declines to answer about a share f of the area it covers. Point medium fleet, one-reach value map with every remaining hop known
# (vmap_node), 10 episodes per task, seeds 0-2. f = 0, 0.1, 0.25, 0.5 as one disc per agent (zone); f = 0.25 as scattered 1-unit cells (control: same amount, not contiguous).
# The other end of the scale is known: an agent that cannot hide a part of a shared network must share nothing, and agents alone score 0.00 to 0.16 on this maze.
# Conservative: the shared readout denies the withheld area to its owner too. Code: worktree ogfleet_withhold.
# Predictions, written before any run: (1) f = 0 reproduces 0.98 within 0.03; (2) f = 0.1: mean at least 0.9; (3) f = 0.25: mean at least 0.75; (4) f = 0.5: mean at least 0.4, still above
# alone; (5) the losses sit on tasks whose start or goal lies in a withheld disc, or whose only corridor does; other agent-task pairs stay at 0.9 or more; (6) scattered cells at 0.25 lose
# less than the disc at 0.25, because the gaps are narrower than one hop.
cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OGFLEET_ROOT=$HOME/next_work/subgoal_teaching
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C ogfleet_withhold rev-parse --short HEAD)
run() { g=$1; n=$2; s=$3; shift 3; l=logs/st/wh_${n}_s$s.log; [ -f $l ] && return; a="$s --nz 1500 --nb 300 --hop_max 30 --reach_mult 0.7 --fit_steps 1000 --episodes 10 --skip_diag --arms vmap_node $* --tag _wh_$n"
  echo "start $(date -Is) commit $C (withhold) gpu $g: vstitch.py $a" > $l; CUDA_VISIBLE_DEVICES=$g $PY -I ogfleet_withhold/st/vstitch.py $a >> $l 2>&1; echo "end $(date -Is)" >> $l; }
for s in 0 1 2; do ( run $((s+1)) f25 $s --withhold 0.25; run $((s+1)) f10 $s --withhold 0.1; run $((s+1)) f50 $s --withhold 0.5; run $((s+1)) f00 $s; run $((s+1)) s25 $s --withhold 0.25 --withhold_kind scatter ) & done; wait; echo "ALL DONE $(date -Is)"
