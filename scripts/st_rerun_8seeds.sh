#!/bin/bash
# Owner decision 2026-12-19 00:05 ("fix all"): 8-seed protocol. Trains seeds 3-7 for the four Table 1 rows with the ORIGINAL settings of each row
# (st_region_rel.sh, st_ant.sh, st_large_train.sh, st_puzzle_seeds.sh), plus the fleet-size study on medium point (1x2 = 2 agents, 2x3 = 6 agents, alone, seeds 0-2,
# own output folders results/region_rel_grid{1x2,2x3} so the quadrant agents' files are untouched; the pooled reference is the existing 4-agent pooled run, same data).
# Commit 4d5756b. 12 jobs at a time, 3 per GPU (the runs use under 1 GB each and are eval-bound). New seed files only; nothing existing is overwritten.
# Waits for the puzzle seeds 1-2 training (logs/st/puzzle_seeds_driver.out 'training done'). Evals at 50 episodes: st_eval_8seeds.sh afterwards.
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; mkdir -p $R/region_rel_grid1x2 $R/region_rel_grid2x3
until grep -q "training done" logs/st/puzzle_seeds_driver.out 2>/dev/null; do sleep 120; done; echo "start $(date -Is)"
job() { idx=$1; name=$2; shift 2; gpu=$((idx % 4)); log=logs/st/r8_${name}.log; echo "start $(date -Is) commit 4d5756b gpu $gpu: pilot.py $*" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/pilot.py "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f job; export PY R
PZ="--domain puzzle --env puzzle-3x3-play-v0 --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 50000 --episodes 10 --save --event_eps 0.5 --event_max 50 --obj_local all --out $R/puzzle_rel_ev_ol"
PT="--env pointmaze-medium-navigate-v0 --split region --n_traj 400 --rel_low --steps 100000 --eval_every 20000 --save"
AN="--env antmaze-medium-navigate-v0 --split region --n_traj 400 --rel_low --steps 300000 --eval_every 100000 --save --out $R/region_rel_ant"
LA="--env antmaze-large-navigate-v0 --split region --n_traj 400 --margin 2.0 --rel_low --steps 300000 --eval_every 100000 --save --out $R/large_rel_ant"
{ i=0
  for s in 3 4 5 6 7; do echo "$i puzzle_alone_s$s alone $s $PZ"; i=$((i+1)); echo "$i puzzle_pooled_s$s pooled $s $PZ"; i=$((i+1)); done
  for g in 1x2:2 2x3:6; do grid=${g%%:*}; n=${g##*:}; for s in 0 1 2; do echo "$i point_grid${grid}_alone_s$s alone $s $PT --grid $grid --n_agents $n --out $R/region_rel_grid$grid"; i=$((i+1)); done; done
  for s in 3 4 5 6 7; do echo "$i point_alone_s$s alone $s $PT --out $R/region_rel"; i=$((i+1)); echo "$i point_pooled_s$s pooled $s $PT --out $R/region_rel"; i=$((i+1)); done
  for s in 3 4 5 6 7; do echo "$i ant_alone_s${s}_q01 alone $s $AN --quadrants 0,1"; i=$((i+1)); echo "$i ant_alone_s${s}_q23 alone $s $AN --quadrants 2,3"; i=$((i+1)); echo "$i ant_pooled_s$s pooled $s $AN"; i=$((i+1)); done
  for s in 3 4 5 6 7; do echo "$i large_alone_s${s}_q01 alone $s $LA --quadrants 0,1"; i=$((i+1)); echo "$i large_alone_s${s}_q23 alone $s $LA --quadrants 2,3"; i=$((i+1)); echo "$i large_pooled_s$s pooled $s $LA"; i=$((i+1)); done
} | xargs -P 12 -L 1 bash -c 'job $0 "$@"'
echo "ALL DONE $(date -Is)"
