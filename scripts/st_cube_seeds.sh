#!/bin/bash
# Cube seeds 1 and 2 (commit 1d7ab07; after the grasp-aware handover passed on seed 0 at 20:30 SGT: pooled + planner 0.46 to 0.60 against 0.26 plain).
# Training as the pilot (pilot.py, HIQLXY, relative-channel low actor, strips, margin 0.3, 1000 trajectories, 200k, plain only): alone s1 GPU 0, alone s2 GPU 1,
# pooled s1 GPU 2, pooled s2 GPU 3. Then CPU graph eval at 200k with --grasp_gate 0.5, reach 2 (primary) and 4: fleet arms direct, own_high, agraph_local,
# agraph_merged, agraph_single, merged + bridge 3.0; pooled control own_high, direct, agraph_local. Seed 0 direct arms come from st_direct_control.sh.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=cube-single-play-v0
COMMON="--domain cube --env $ENV --split region --regions strips --n_traj 1000 --margin 0.3 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save"
run() { gpu=$1; arm=$2; seed=$3; log=logs/st/cube_${arm}_s${seed}.log; echo "start $(date -Is) commit 1d7ab07 gpu $gpu: pilot.py $arm $seed $COMMON --out $R/cube_rel" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed $COMMON --out $R/cube_rel >> $log 2>&1; echo "end $(date -Is)" >> $log; }
run 0 alone 1 & run 1 alone 2 & run 2 pooled 1 & run 3 pooled 2 & wait; echo "training done $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
one() { tag=$1; seed=$2; shift 2; log=logs/st/cube_grasp_${tag}_s${seed}.log; echo "start $(date -Is) commit 1d7ab07: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/cube_rel $seed 200000 --domain cube --env $ENV --regions strips --n_traj 1000 --margin 0.3 --moving 0.1 --rel_low --episodes 10 --grasp_gate 0.5 "$@" --tag _cube_grasp_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV
{ for s in 1 2; do for r in 2 4; do
    echo "fleet_r${r}_g0.5 $s --arms direct,own_high,agraph_local,agraph_merged,agraph_single --reach_mult $r"
    echo "fleet_b3_r${r}_g0.5 $s --arms agraph_merged --bridge 3.0 --reach_mult $r"
    echo "pooled_r${r}_g0.5 $s --agents $R/cube_rel:$ENV:0:200000 --arm_prefix pooled  # agent index 0 (the 21:27 run passed $s here and crashed; pooled evals relaunched 21:50 by hand) --n_agents 1 --margin 100 --arms own_high,direct,agraph_local --reach_mult $r"
  done; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
