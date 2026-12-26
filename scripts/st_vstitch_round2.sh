#!/bin/bash
# Value stitching round 2 (owner approved 2026-12-21 11:28): (1) centralised chaining check: the same chaining and fit applied to the pooled agent's value
# (vcstitch) and the fit alone on its one-hop value (vcfit); (2) seed-2 diagnosis: per-episode traces (vstitch on all seeds, vgraph and vcentral on seed 2);
# (3) ant medium (region_rel_ant alone agents at 300k, pooled reference at 300k), all arms; global networks with Fourier features 256 (scale 12), tables averaged over 4 nearest poses, 60k fit steps (chosen 21 Dec on seed-0 offline checks: plain network picks made no progress on the ant). 50 episodes per task, one arm per process.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=~/next_work/subgoal_teaching/results
job() { gpu=$1; body=$2; seed=$3; arm=$4
  if [ $body = point ]; then X="--nz 1500 --nb 300"; tag=_r2_$arm; else X="--env antmaze-medium-navigate-v0 --dir $R/region_rel_ant --step 300000 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000"; tag=_ant_e50_$arm; fi
  log=logs/st/vstitch${tag}_s$seed.log
  echo "start $(date -Is) commit $C gpu $gpu: vstitch.py $seed $X --episodes 50 --arms $arm --tag $tag" > $log
  CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/vstitch.py $seed $X --episodes 50 --arms $arm --tag $tag >> $log 2>&1; echo "END $(date -Is)" >> $log; }
i=0
BODY=${1:-all}
for spec in "point 0 vcfit" "point 1 vcfit" "point 2 vcfit" "point 0 vcstitch" "point 1 vcstitch" "point 2 vcstitch" "point 0 vstitch" "point 1 vstitch" "point 2 vstitch" "point 2 vgraph" "point 2 vcentral" \
            "ant 0 vlocal" "ant 1 vlocal" "ant 2 vlocal" "ant 0 vgraph" "ant 1 vgraph" "ant 2 vgraph" "ant 0 vstitch" "ant 1 vstitch" "ant 2 vstitch" \
            "ant 0 vcentral" "ant 1 vcentral" "ant 2 vcentral" "ant 0 vcfit" "ant 1 vcfit" "ant 2 vcfit" "ant 0 vcstitch" "ant 1 vcstitch" "ant 2 vcstitch"; do
  set -- $spec; [ "$BODY" != all ] && [ "$1" != "$BODY" ] && continue
  job $((i % 4)) $spec & i=$((i + 1)); sleep 20
done
wait; echo "ALL DONE $(date -Is)"
