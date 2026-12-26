#!/bin/bash
# Paper work list (owner 2026-12-18 18:40 SGT "start now, execute"): CPU graph evals while the GPUs run the scene object-local test.
# (1) single-source baseline on medium ant (sources 0..3) and on the mixed fleet (point 0,1 + ant 2,3); (2) reliability sweep: 1, 2, 3 faulty
# senders (false edges 1.0), plain union and strict rule, point and ant, 3 seeds. Pre-existing results: point single-source (results/region_rel
# graph_single_src*), 3 faulty senders (graph_rel_fake*, graph_rel_fake_rs*).
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; mkdir -p logs/st
MIXED="--agents region_rel:pointmaze-medium-navigate-v0:0:100000,region_rel:pointmaze-medium-navigate-v0:1:100000,region_rel_ant:antmaze-medium-navigate-v0:2:300000,region_rel_ant:antmaze-medium-navigate-v0:3:300000"
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/paper_${tag}_s${seed}.log; echo "start $(date -Is) commit $C: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 10 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY C R MIXED
# faults: k faulty senders among 6 map-only senders (2 per region for regions 0,1; 1 each for regions 2,3), as in st_reliable*.sh
f1="0:fake:1.0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
f2="0:fake:1.0,0:clean:0,1:fake:1.0,1:clean:0,2:clean:0,3:clean:0"
{ for s in 0 1 2; do
    for src in 0 1 2 3; do echo "ant_single_src$src region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --source $src --arms agraph_single"; done
    for src in 0 1 2 3; do echo "mixed_single_src$src region_rel $s 100000 $MIXED --source $src --arms agraph_single"; done
    for k in 1 2; do f=$f1; [ $k = 2 ] && f=$f2
      echo "point_fake${k}_plain region_rel $s 100000 --env pointmaze-medium-navigate-v0 --arms agraph_merged --extra $f"
      echo "point_fake${k}_strict region_rel $s 100000 --env pointmaze-medium-navigate-v0 --arms agraph_merged --extra $f --reliable 0.35 --reliable_strict"
      echo "ant_fake${k}_plain region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --arms agraph_merged --extra $f"
      echo "ant_fake${k}_strict region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --arms agraph_merged --extra $f --reliable 0.35 --reliable_strict"
    done; done; } | xargs -P 10 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
