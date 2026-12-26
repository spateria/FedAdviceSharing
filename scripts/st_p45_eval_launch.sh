#!/bin/bash
# Puzzle-4x5 value runs (2026-12-23): waits for the 4x5 training queue (scripts/st_p45_launch.sh) to print ALL DONE, then runs scripts/jobs_p45_eval.txt with 3 slots.
cd ~/next_work; until grep -q 'ALL DONE' logs/st/p45_launch_driver.out 2>/dev/null; do sleep 300; done; echo "training done $(date -Is)"
bash scripts/st_queue_run.sh scripts/jobs_p45_eval.txt 3 p45e
