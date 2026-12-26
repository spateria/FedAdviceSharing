#!/bin/bash
# TTGS per-agent graph baseline (ttgs_own, reimplementation) on the maze fleets and the pooled agents, and the Table 3 merge-rule baselines (vote, krum f=k, weight)
# under 1, 2, 3 false-edge senders; point and ant medium; seeds 0-2; 10 episodes (the 50-episode pass comes with st_eval_8seeds.sh). Commit 4d5756b. CPU, 10 parallel.
set -u; cd ~/next_work; export CUDA_VISIBLE_DEVICES="" XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=offline MUJOCO_GL=egl JAX_PLATFORMS=cpu
PY=~/anaconda3/envs/fst/bin/python; R=subgoal_teaching/results
one() { tag=$1; dir=$2; seed=$3; step=$4; shift 4; log=logs/st/tr_${tag}_s${seed}.log; echo "start $(date -Is) commit 4d5756b: $dir $seed $step $*" > $log
        $PY -I subgoal_teaching/st/graph_eval.py $R/$dir $seed $step --rel_low --episodes 10 "$@" --tag _$tag >> $log 2>&1; echo "end $(date -Is)" >> $log; }
export -f one; export PY R
f1="0:fake:1.0,0:clean:0,1:clean:0,1:clean:0,2:clean:0,3:clean:0"; f2="0:fake:1.0,0:clean:0,1:fake:1.0,1:clean:0,2:clean:0,3:clean:0"; f3="0:fake:1.0,0:clean:0,1:fake:1.0,1:clean:0,2:fake:1.0,3:clean:0"
{ for s in 0 1 2; do
    echo "ttgs_point region_rel $s 100000 --env pointmaze-medium-navigate-v0 --arms ttgs_own"
    echo "ttgs_point_pooled region_rel $s 100000 --env pointmaze-medium-navigate-v0 --agents $R/region_rel:pointmaze-medium-navigate-v0:0:100000 --arm_prefix pooled --n_agents 1 --margin 100 --arms ttgs_own"
    echo "ttgs_ant region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --arms ttgs_own"
    echo "ttgs_ant_pooled region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --agents $R/region_rel_ant:antmaze-medium-navigate-v0:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms ttgs_own"
    echo "ttgs_large large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --margin 2 --arms ttgs_own"
    echo "ttgs_large_pooled large_rel_ant $s 300000 --env antmaze-large-navigate-v0 --agents $R/large_rel_ant:antmaze-large-navigate-v0:0:300000 --arm_prefix pooled --n_agents 1 --margin 100 --arms ttgs_own"
    for k in 1 2 3; do eval f=\$f$k; for rule in vote krum weight; do
      echo "rule_point_fake${k}_$rule region_rel $s 100000 --env pointmaze-medium-navigate-v0 --arms agraph_merged --extra $f --merge_rule $rule --krum_f $k"
      echo "rule_ant_fake${k}_$rule region_rel_ant $s 300000 --env antmaze-medium-navigate-v0 --arms agraph_merged --extra $f --merge_rule $rule --krum_f $k"
    done; done; done; } | xargs -P 10 -L 1 bash -c 'one $0 "$@"'
echo "ALL DONE $(date -Is)"
