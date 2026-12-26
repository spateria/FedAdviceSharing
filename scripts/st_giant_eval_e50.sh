#!/bin/bash
# Giant ant maze merged-map evals at the paper protocol (50 episodes per task), seeds 0-2, GPU 0; same arms and flags as st_giant_eval.sh (10 episodes, DONE 21 Dec 23:34).
# Waits until the ant-medium new-readout vstitch jobs (st_vstitch_readout_ant.sh) have exited, to keep the CPU load down. Commit 88b976d.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl
while pgrep -f 'vstitch.py . --env antmaze-medium' > /dev/null; do sleep 300; done
echo "wait over $(date -Is)"
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results; ENV=antmaze-giant-navigate-v0; D=giant_rel_ant
one() { tag=$1; s=$2; shift 2; log=logs/st/giant_graph_e50_${tag}_s$s.log; echo "start $(date -Is) commit 88b976d seed $s: $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$D $s 300000 --env $ENV --rel_low --episodes 50 "$@" --tag _giant_e50_$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R ENV D
{ for s in 0 1 2; do
  echo "fleet $s --arms own_high,agraph_local,agraph_merged,agraph_single"
  echo "pooled $s --agents $R/$D:$ENV:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms own_high,agraph_local"; done; } | xargs -P 6 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
