#!/bin/bash
# Scene (OGBench scene-play) controllers: region split by drawer/window room, 4 agents with different action wirings, HIQL with the
# object-channel relative low actor; plus the centralised reference (pooled: one agent, all 400 source trajectories, body 0).
# One process per GPU. Usage: scripts/st_scene_train.sh  (seeds 0 1 2 alone on GPUs 0 1 2; pooled seeds 0 1 2 in sequence on GPU 3)
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; OUT=~/next_work/subgoal_teaching/results/scene_rel; mkdir -p $OUT logs/st; C=$(git -C subgoal_teaching rev-parse --short HEAD)
COMMON="--domain scene --env scene-play-v0 --split region --n_traj 400 --margin 0.5 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save --out $OUT"
run() { gpu=$1; arm=$2; seed=$3; log=logs/st/scene_${arm}_s${seed}.log; echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm $seed $COMMON" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed $COMMON >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY OUT C COMMON
for s in 0 1 2; do setsid nohup bash -c "run $s alone $s" > /dev/null 2>&1 & done
setsid nohup bash -c "run 3 pooled 0; run 3 pooled 1; run 3 pooled 2" > /dev/null 2>&1 &
sleep 1; echo "launched $(date -Is)"
