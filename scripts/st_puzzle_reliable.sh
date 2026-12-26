#!/bin/bash
# Reliability-weighted merge on puzzle (commit 85cbcee), seed $1 (default 0), checkpoint 200k: 4 band receivers + 6 map-only senders (2/2/1/1 per band, disjoint
# trajectory slices), conditions base, fake 1.0 (plain, strict), fake with 1 and 2 faulty senders (plain, strict), cost x0.2 (plain, strict). CPU, 6 parallel.
# Jitter is left out: the channel is binary and a node shifted by sigma 1.5 lands on no configuration (the merge radius 0.8 drops it), which tests nothing new.
# Waits for the seed's fleet eval (logs/st/puzzle_graph_fleet_ev_ol_s<seed>.log ends 'end').
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=puzzle-3x3-play-v0; S=${1:-0}
until grep -q "^end " logs/st/puzzle_graph_fleet_ev_ol_s$S.log 2>/dev/null; do sleep 60; done
one() { tag=$1; shift; log=logs/st/puzzle_rel_${tag}_s$S.log; echo "start $(date -Is) commit 85cbcee: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/puzzle_rel_ev_ol $S 200000 --domain puzzle --env $ENV --n_traj 1000 --margin 1 --radius_frac 0.4 --moving 0.5 --reach_mult 0.5 --rel_low --episodes 10 --obj_local all --arms agraph_merged "$@" --tag _puzzle_rel_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV S
f1="0:fake:1.0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"; f2="0:fake:1.0,0:clean:0,1:fake:1.0,1:clean:0,2:clean:0,3:clean:0"; f3="0:fake:1.0,0:clean:0,1:fake:1.0,1:clean:0,2:fake:1.0,3:clean:0"
c="0:cost:0.2,0:clean:0,1:cost:0.2,1:clean:0,2:cost:0.2,3:clean:0"; base="0:clean:0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
{ echo "base --extra $base"; echo "base_strict --extra $base --reliable 0.35 --reliable_strict"
  for k in 1 2 3; do eval f=\$f$k; echo "fake${k}_plain --extra $f"; echo "fake${k}_strict --extra $f --reliable 0.35 --reliable_strict"; done
  echo "cost_plain --extra $c"; echo "cost_strict --extra $c --reliable 0.35 --reliable_strict"; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
