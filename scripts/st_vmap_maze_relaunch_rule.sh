#!/bin/bash
# 2026-12-24 02:20: relaunch the maze value-map queues on commit ae0d27e (network-edge rule: cost >= 1 step, displacement <= the fleet table's max one-hop displacement).
# Kills the 23:52 drivers (old rule) and their six runs, keeps their logs as *.oldrule_2026-12-24.log, then starts both queues again (3 slots each).
set -u; cd ~/next_work
for pid in 752490 752492; do kill $pid 2>/dev/null; done; sleep 1
pkill -f "vstitch.py [0-2] --nz 1500 --nb 300 --episodes 50 --hop_max 30 --reach_mult 0.7 --cutoff 30 --skip_diag --arms vmap --tag _ro_vmap$" || true
pkill -f "vstitch.py [0-2] --env antmaze-medium-navigate-v0 .* --arms vmap --tag _ant_e50_vmap$" || true
sleep 5; pgrep -af "arms vmap --tag _(ro|ant_e50)_vmap$" | grep -c python && echo "WARNING: old runs still alive" || echo "old runs stopped"
for f in logs/st/vmm_point_ro_vmap_s{0,1,2}.log logs/st/vma_ant_e50_vmap_s{0,1,2}.log; do [ -f $f ] && mv $f ${f%.log}.oldrule_2026-12-24.log; done
setsid nohup bash scripts/st_queue_run.sh scripts/jobs_vmap_maze.txt 3 vmm > logs/st/vmap_maze_q3_driver.out 2>&1 &
setsid nohup bash scripts/st_queue_run.sh scripts/jobs_vmap_ant.txt 3 vma > logs/st/vmap_ant_q3_driver.out 2>&1 &
sleep 3; pgrep -af "st_queue_run.sh scripts/jobs_vmap" | cut -c1-100; echo "relaunched $(date -Is)"
