#!/bin/bash
# M1 tuning sweep on bearings. Worker W (0-5) runs every 6th job on GPU W/2. Usage: fg_tune_queue.sh <worker>
W=$1; G=$((W / 2)); cd ~/next_work/fed_growth
JOBS=()
for sp in random_half slow_speed_joins; do
  for lr in 0.05 0.1 0.2; do for r in 600 1500; do JOBS+=("$sp 0 $lr $r 10"); done; done
  JOBS+=("$sp 0 0.05 600 30")
done
for i in "${!JOBS[@]}"; do
  [ $((i % 6)) -eq $W ] || continue
  set -- ${JOBS[$i]}
  CUDA_VISIBLE_DEVICES=$G ~/anaconda3/envs/flg/bin/python -I fgt/tune_m1.py $PWD $@ > ~/next_work/logs/fg/tune_${1}_lr$3_r$4_ls$5.log 2>&1 < /dev/null
done
echo WORKER_DONE
