#!/bin/bash
# Large maze controllers (owner go 2026-12-17): region split (quadrants of the large maze, centre 18,12, margin 2), 4 agents per body.
# Ant large: 300k steps, 2 agents per process (quadrants 0,1 and 2,3), seeds 0-2 on GPUs 0-2, then the ant pooled reference on the same GPU.
# Point large: 200k steps, 4 agents per process, seeds 0-2 on GPU 3, each followed by the point pooled reference. Shares GPUs with the scene runs.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); mkdir -p logs/st
run() { gpu=$1; body=$2; arm=$3; seed=$4; extra=$5; out=~/next_work/subgoal_teaching/results/large_rel_$body; mkdir -p $out
        if [ $body = ant ]; then env=antmaze-large-navigate-v0; steps=300000; ev=100000; else env=pointmaze-large-navigate-v0; steps=200000; ev=50000; fi
        tag=$(echo "$extra" | tr -d ' -,' ); log=logs/st/large_${body}_${arm}_s${seed}${tag:+_$tag}.log
        echo "start $(date -Is) commit $C gpu $gpu: pilot.py $arm $seed --env $env --split region --n_traj 400 --margin 2.0 --rel_low --steps $steps --eval_every $ev --save --out $out $extra" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py $arm $seed --env $env --split region --n_traj 400 --margin 2.0 --rel_low --steps $steps --eval_every $ev --save --out $out $extra >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f run; export PY C
for s in 0 1 2; do setsid nohup bash -c "run $s ant alone $s '--quadrants 0,1' & run $s ant alone $s '--quadrants 2,3' & wait; run $s ant pooled $s ''" > /dev/null 2>&1 &
                 setsid nohup bash -c "run 3 point alone $s ''; run 3 point pooled $s ''" > /dev/null 2>&1 & done
sleep 1; echo "launched $(date -Is)"
