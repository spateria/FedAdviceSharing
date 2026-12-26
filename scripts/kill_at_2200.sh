#!/bin/bash
# 2026-12-26: IITS reboots the server Sunday 27 Dec; every process must end by Saturday 23:59. Own rule: kill at 22:00. Kills only this user's vstitch.py runs of the fst environment.
while [ $(date +%H%M) -lt 2200 ]; do sleep 60; done
pkill -u $USER -f 'envs/fst/bin/python -I ogfleet.*/st/vstitch.py' ; pkill -u $USER -f 'st_doors_eval' ; echo "killed at $(date -Is)"
