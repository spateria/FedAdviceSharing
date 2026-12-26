#!/bin/bash
# Value table to 8 seeds (owner approved 2026-12-22 20:20; commit f07b914). Queue of 6 slots, GPU = job index mod 4. Order: 4x4 training seeds 3-7 (alone, pooled;
# recipe of st_puzzle44_train.sh), 3x3 value and hybrid seeds 3-7, point value seeds 3-7 (new readout) plus own value and own Dijkstra seeds 0-7 under the new
# readout (replaces the starred cells), 4x4 value and hybrid seeds 3-7 (wait for their checkpoints), ant value seeds 3-7 (five arms, ant settings).
set -u; cd ~/next_work; export XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results
P44T="--domain puzzle --env puzzle-4x4-play-v0 --split region --n_traj 1000 --margin 1 --rel_low --steps 200000 --eval_every 100000 --episodes 10 --save --event_eps 0.5 --event_max 50 --obj_local all --out $R/puzzle44_rel_ev_ol"
PZF="--cands flips --classes --fit_on onehop --gfeat xor --episodes 50"
ANT="--env antmaze-medium-navigate-v0 --dir $R/region_rel_ant --step 300000 --nz 1500 --nb 300 --fourier 256 --fsig 12 --lift_k 4 --fit_steps 60000 --episodes 50"
PT="--nz 1500 --nb 300 --episodes 50 --hop_max 30 --reach_mult 0.7 --skip_diag"
job() { idx=$1; name=$2; script=$3; shift 3; gpu=$((idx % 4)); log=logs/st/v8_${name}.log
        if [ "$script" = wait44 ]; then s=$1; shift; until [ -f $R/puzzle44_rel_ev_ol/alone_s${s}_a3_step200000.msgpack ] && [ -f $R/puzzle44_rel_ev_ol/pooled_s${s}_a0_step200000.msgpack ]; do sleep 300; done; script=vstitch_puzzle_n.py; fi
        echo "start $(date -Is) commit f07b914 gpu $gpu: $script $*" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I subgoal_teaching/st/$script "$@" >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f job; export PY R
{ i=0
  for s in 3 4 5 6 7; do echo "$i p44_alone_s$s pilot.py alone $s $P44T"; i=$((i+1)); echo "$i p44_pooled_s$s pilot.py pooled $s $P44T"; i=$((i+1)); done
  for s in 3 4 5 6 7; do echo "$i p33_e50_s$s vstitch_puzzle_n.py $s --env puzzle-3x3-play-v0 --dir $R/puzzle_rel_ev_ol $PZF --arms vstitch,vcstitch,vcentral --tag _p33_e50"; i=$((i+1))
                        echo "$i p33_hyb50_s$s vstitch_puzzle_n.py $s --env puzzle-3x3-play-v0 --dir $R/puzzle_rel_ev_ol $PZF --arms vhybrid --tag _p33_hyb50"; i=$((i+1)); done
  for s in 3 4 5 6 7; do for a in vstitch vcentral vcstitch; do echo "$i point_ro_${a}_s$s vstitch.py $s $PT --arms $a --tag _ro_$a"; i=$((i+1)); done; done
  for s in 0 1 2 3 4 5 6 7; do for a in vlocal vgraph; do echo "$i point_ro_${a}_s$s vstitch.py $s $PT --arms $a --tag _ro_$a"; i=$((i+1)); done; done
  for s in 3 4 5 6 7; do echo "$i p44_e50_s$s wait44 $s $s --env puzzle-4x4-play-v0 --dir $R/puzzle44_rel_ev_ol $PZF --arms vstitch,vcstitch,vcentral --tag _p44_e50"; i=$((i+1))
                        echo "$i p44_hyb50_s$s wait44 $s $s --env puzzle-4x4-play-v0 --dir $R/puzzle44_rel_ev_ol $PZF --arms vhybrid --tag _p44_hyb50"; i=$((i+1)); done
  for s in 3 4 5 6 7; do for a in vcentral vcstitch vlocal vgraph vstitch; do echo "$i ant_e50_${a}_s$s vstitch.py $s $ANT --arms $a --tag _ant_e50_$a"; i=$((i+1)); done; done
} | xargs -P 6 -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date -Is)"
