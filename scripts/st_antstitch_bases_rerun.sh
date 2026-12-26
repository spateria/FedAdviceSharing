#!/bin/bash
# 2026-12-25 00:44: rerun of the ant-stitch "bases" merged-map evals (agraph_pooledmap, oracle; seeds 0-2) that failed on 24 Dec with KeyError
# 'pointmaze-medium-stitch-v0' in graph_eval.py's oracle (fixed by maze_cells_key, commit bdff56c). Same command as st_antstitch_launch.sh. CPU only.
set -u; cd ~/next_work
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results; D=region_rel_antstitch; ENV=antmaze-medium-stitch-v0
COMMIT=$(git -C subgoal_teaching rev-parse --short HEAD)
one() { tag=$1; s=$2; shift 2; log=logs/st/antstitch_graph_e50_${tag}_s$s.log; echo "start $(date -Is) commit $COMMIT seed $s: graph_eval.py $R/$D $s 300000 --rel_low --episodes 50 --n_traj 2000 $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$D $s 300000 --env $ENV --rel_low --episodes 50 --n_traj 2000 "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV D COMMIT
for s in 0 1 2; do echo "bases $s --arms agraph_pooledmap,oracle --tag _e50_bases_antstitch"; done | xargs -P 3 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
