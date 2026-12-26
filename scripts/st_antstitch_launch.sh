#!/bin/bash
# Ant medium STITCH dataset (owner go 2026-12-24 11:08): the data holds only short segments, so no observed path reaches a far goal; the map should fail by
# construction and the value map is the arm. Same recipe as the ant navigate fleet (st_ant.sh, st_eval_8seeds.sh, jobs_value8.txt, jobs_vmap_ant.txt) with
# --n_traj 2000 (stitch trajectories are 200 steps, navigate 1000, so the same 400k source steps). Commit ae0d27e. Stages: wait for the download; train
# (jobs_antstitch_train.txt, 6 slots, prefix ast); merged-map evals at 50 episodes (CPU, fleet + pooled + bases per seed); value arms (jobs_antstitch_value.txt, 3 slots, prefix asv).
set -u; cd ~/next_work; R=~/next_work/subgoal_teaching/results; PY=~/anaconda3/envs/fst/bin/python; ENV=antmaze-medium-stitch-v0; D=region_rel_antstitch
until grep -q "ok $ENV.npz" logs/st/ogbench_fetch_antstitch.out 2>/dev/null && grep -q "ok $ENV-val.npz" logs/st/ogbench_fetch_antstitch.out 2>/dev/null; do sleep 60; done  # scripts/ogbench_fetch.sh validates with numpy
echo "dataset ready $(date -Is)"; mkdir -p $R/$D
$PY -I -c "
import numpy as np; d=np.load('$HOME/.ogbench/data/$ENV.npz'); t=d['terminals']; n=int(t.sum()); print('transitions', len(t), 'trajectories', n, 'mean length', len(t)/max(n,1)); print('xy extent', d['observations'][:, :2].min(0), d['observations'][:, :2].max(0))"
bash scripts/st_queue_run.sh scripts/jobs_antstitch_train.txt 6 ast
echo "TRAINING DONE $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
one() { tag=$1; s=$2; shift 2; log=logs/st/antstitch_graph_e50_${tag}_s$s.log; echo "start $(date -Is) commit ae0d27e seed $s: graph_eval.py $R/$D $s 300000 --rel_low --episodes 50 --n_traj 2000 $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$D $s 300000 --env $ENV --rel_low --episodes 50 --n_traj 2000 "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV D
{ for s in 0 1 2; do
  echo "fleet $s --arms own_high,direct,agraph_local,agraph_merged,agraph_single,ttgs_own --tag _e50_antstitch"
  echo "fleet_b3 $s --arms agraph_merged --bridge 3.0 --tag _e50_antstitch_b3"
  echo "pooled $s --agents $R/$D:$ENV:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local,ttgs_own --tag _e50_antstitch_pooled"
  echo "bases $s --arms agraph_pooledmap,oracle --tag _e50_bases_antstitch"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "MAP EVALS DONE $(date -Is)"
unset CUDA_VISIBLE_DEVICES JAX_PLATFORMS
bash scripts/st_queue_run.sh scripts/jobs_antstitch_value.txt 3 asv
echo "ALL DONE $(date -Is)"
