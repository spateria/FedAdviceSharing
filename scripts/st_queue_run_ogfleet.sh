#!/bin/bash
# 2026-12-25: copy of st_queue_run.sh that runs the code of the ogfleet worktree on the data and results of subgoal_teaching.
# Generic queue runner (2026-12-22 23:10, replaces the "GPU = index mod 4" rule that left GPU 3 idle). Usage: st_queue_run.sh <jobfile> <slots> <logprefix>
# Job line forms:  "attach <pid> <name>"  hold a slot until an already-running process exits (used when taking over a queue);
#                  "<name> <script.py> <args...>"  run subgoal_teaching/st/<script.py> on the GPU with the fewest compute processes; skipped if its log exists;
#                  "<name> wait44 <seed> <args...>"  wait for the 4x4 checkpoints of <seed>, then run vstitch_puzzle_n.py.
set -u; cd ~/next_work; export OGFLEET_ROOT=$HOME/next_work/subgoal_teaching XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl OMP_NUM_THREADS=2
PY=~/anaconda3/envs/fst/bin/python; R=~/next_work/subgoal_teaching/results; export PY R LOGPFX=$3
COMMIT=$(git -C ogfleet rev-parse --short HEAD); export COMMIT
pick_gpu() { join <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | sed 's/, /\t/' | awk -F'\t' '{print $2, $1}' | sort) \
                  <(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort | uniq -c | awk '{print $2, $1}' | sort) -a1 -e 0 -o 1.2,2.2 \
             | sort -k2,2n -k1,1n | head -1 | cut -d' ' -f1; }
export -f pick_gpu
job() { name=$1; script=$2; shift 2
        if [ "$name" = attach ]; then pid=$script; while kill -0 $pid 2>/dev/null; do sleep 60; done; echo "attach $pid ($*) ended $(date -Is)"; return; fi
        log=logs/st/${LOGPFX}_${name}.log; [ -f $log ] && { echo "skip $name (log exists)"; return; }
        if [ "$script" = wait44 ]; then s=$1; shift; until [ -f $R/puzzle44_rel_ev_ol/alone_s${s}_a3_step200000.msgpack ] && [ -f $R/puzzle44_rel_ev_ol/pooled_s${s}_a0_step200000.msgpack ]; do sleep 300; done; script=vstitch_puzzle_n.py; fi
        exec 9>logs/st/.pick_gpu.lock; flock 9  # 2026-12-25: hold the pick under a lock until the process shows up in nvidia-smi (6 jobs landed on one GPU on 24 Dec)
        gpu=$(pick_gpu); echo "start $(date -Is) commit $COMMIT gpu $gpu: $script $*" > $log
        CUDA_VISIBLE_DEVICES=$gpu $PY -I ogfleet/st/$script "$@" >> $log 2>&1 & pid=$!; sleep 45; flock -u 9; exec 9>&-
        wait $pid; echo "end $(date -Is)" >> $log; }
export -f job
sed 's/#.*//; /^\s*$/d' "$1" | xargs -P "$2" -L 1 bash -c 'job "$@"' _
echo "ALL DONE $(date -Is)"
