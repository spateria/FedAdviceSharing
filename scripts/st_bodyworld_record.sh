#!/bin/bash
# 25 Dec 2026: OGFleet two-door world, full recordings (5000 training + 500 validation episodes of 201 steps per body, as OGBench medium stitch). CPU only.
N=/home/shubhamp/next_work; D=$N/subgoal_teaching/data/bodyworld; P=~/anaconda3/envs/fst/bin/python; cd $N
export XLA_PYTHON_CLIENT_PREALLOCATE=false OGFLEET_ROOT=$N/subgoal_teaching OMP_NUM_THREADS=1 MUJOCO_GL=egl JAX_PLATFORMS=cpu
rec() { nice -n 10 $P -I ogfleet/st/bodyworld_record.py $1 $D/shards/$1_$2.npz $3 $2; }
for k in 1 2 3 4 5; do rec ant $k 1000 & done; (rec ball 1 5000; rec ball 99 500; rec ant 99 500) & wait
$P -I ogfleet/st/bodyworld_record.py join $D/antdoors-medium-stitch-v0.npz $D/shards/ant_{1,2,3,4,5}.npz
$P -I ogfleet/st/bodyworld_record.py join $D/antdoors-medium-stitch-v0-val.npz $D/shards/ant_99.npz
$P -I ogfleet/st/bodyworld_record.py join $D/balldoors-medium-stitch-v0.npz $D/shards/ball_1.npz
$P -I ogfleet/st/bodyworld_record.py join $D/balldoors-medium-stitch-v0-val.npz $D/shards/ball_99.npz
echo "ALL DONE $(date)"
