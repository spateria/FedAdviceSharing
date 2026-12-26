#!/bin/bash
# Humanoid medium STITCH fleet (owner 2026-12-24 11:35 "queue humanoid stitch too"). Same recipe as the humanoid navigate fleet (st_humanoid_train.sh: 500k steps,
# quadrants at 10,10, margin 2, two alone jobs + pooled per seed, map evals at 500k with 50 episodes) on humanoidmaze-medium-stitch-v0. --n_traj is computed so
# that the source-step budget equals navigate's 400 trajectories. Value arms (vmap, vstitch, vcentral) use the ant flags, untuned for the humanoid. Commit ae0d27e.
# Waits for the download and for the ant-stitch training to finish (TRAINING DONE in antstitch_launch_driver.out) so that the GPUs are not oversubscribed.
set -u; cd ~/next_work; R=~/next_work/subgoal_teaching/results; PY=~/anaconda3/envs/fst/bin/python; ENV=humanoidmaze-medium-stitch-v0; NAV=humanoidmaze-medium-navigate-v0; D=region_rel_humstitch; STEP=500000
until grep -q "ok $ENV.npz" logs/st/ogbench_fetch_humstitch.out 2>/dev/null && grep -q "ok $ENV-val.npz" logs/st/ogbench_fetch_humstitch.out 2>/dev/null; do sleep 60; done  # scripts/ogbench_fetch.sh validates with numpy
echo "dataset ready $(date -Is)"; mkdir -p $R/$D
NT=$($PY -I -c "
import numpy as np
def info(n):
    d=np.load('$HOME/.ogbench/data/'+n+'.npz'); t=d['terminals']; k=int(t.sum()); return len(t), k, len(t)/max(k,1), d['observations'][:, :2].min(0), d['observations'][:, :2].max(0)
a=info('$NAV'); b=info('$ENV'); import sys
print('navigate transitions %d trajectories %d mean length %.0f extent %s %s' % a, file=sys.stderr); print('stitch    transitions %d trajectories %d mean length %.0f extent %s %s' % b, file=sys.stderr)
print(int(round(400 * a[2] / b[2])))")
echo "n_traj $NT (navigate 400)"
X="--env $ENV --split region --n_traj $NT --margin 2.0 --rel_low --steps $STEP --eval_every 100000 --episodes 5 --save --out $R/$D"
{ for s in 0 1 2; do echo "humstitch_alone_s${s}_q01 pilot.py alone $s $X --quadrants 0,1"; echo "humstitch_alone_s${s}_q23 pilot.py alone $s $X --quadrants 2,3"; echo "humstitch_pooled_s$s pilot.py pooled $s $X"; done; } > scripts/jobs_humstitch_train.txt
V="--env $ENV --dir $R/$D --step $STEP --n_traj $NT --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000 --episodes 50"
{ for s in 0 1 2; do echo "humstitch_e50_vmap_s$s vstitch.py $s $V --cutoff 50 --skip_diag --arms vmap --tag _humstitch_e50_vmap"; done
  for a in vstitch vcentral; do for s in 0 1 2; do echo "humstitch_e50_${a}_s$s vstitch.py $s $V --arms $a --tag _humstitch_e50_$a"; done; done; } > scripts/jobs_humstitch_value.txt
until grep -q "TRAINING DONE" logs/st/antstitch_launch_driver.out 2>/dev/null; do sleep 300; done
echo "ant-stitch training done, starting $(date -Is)"
bash scripts/st_queue_run.sh scripts/jobs_humstitch_train.txt 6 hst
echo "TRAINING DONE $(date -Is)"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
one() { tag=$1; s=$2; shift 2; log=logs/st/humstitch_graph_e50_${tag}_s$s.log; echo "start $(date -Is) commit ae0d27e seed $s: graph_eval.py $R/$D $s $STEP --rel_low --episodes 50 --n_traj $NT $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$D $s $STEP --env $ENV --rel_low --episodes 50 --n_traj $NT "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV D STEP NT
{ for s in 0 1 2; do
  echo "fleet $s --arms own_high,direct,agraph_local,agraph_merged,agraph_single --tag _e50_humstitch"
  echo "fleet_b3 $s --arms agraph_merged --bridge 3.0 --tag _e50_humstitch_b3"
  echo "pooled $s --agents $R/$D:$ENV:0:$STEP --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,direct,agraph_local --tag _e50_humstitch_pooled"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "MAP EVALS DONE $(date -Is)"
unset CUDA_VISIBLE_DEVICES JAX_PLATFORMS
bash scripts/st_queue_run.sh scripts/jobs_humstitch_value.txt 3 hsv
echo "ALL DONE $(date -Is)"
