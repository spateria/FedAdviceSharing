#!/bin/bash
# Strict variant of the reliability rule (commit after 4cc55f4): untrusted senders keep only confirmed edges. Conditions fake_rs, jitter_rs, dup_rs; point medium 100k, seeds 0-2; CPU. Usage: scripts/st_reliable_strict.sh [point|ant]
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; C=$(git -C subgoal_teaching rev-parse --short HEAD); R=subgoal_teaching/results; body=${1:-point}
case $body in point) dir=region_rel; env=pointmaze-medium-navigate-v0; step=100000;; ant) dir=region_rel_ant; env=antmaze-medium-navigate-v0; step=300000;; esac
CLEAN="0:clean:0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"
fault() { echo "0:$1:$2,0:clean:0,1:$1:$2,1:clean:0,2:$1:$2,3:clean:0"; }
one() { seed=$1; cond=$2; extra=$3; log=logs/st/reliable_${body}_${cond}_s${seed}.log; echo "start $(date -Is) commit $C: $body $cond strict extra=$extra" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --env $env --arms agraph_merged --episodes 10 --extra $extra --reliable 0.35 --reliable_strict --tag _rel_${cond} >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one fault; export PY C R body dir env step
{ for s in 0 1 2; do echo "$s dup_rs $CLEAN"; echo "$s fake_rs $(fault fake 1.0)"; echo "$s jitter_rs $(fault jitter 1.5)"; done; } | xargs -P 9 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
