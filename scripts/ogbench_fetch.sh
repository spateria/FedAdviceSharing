#!/bin/bash
# Robust OGBench dataset fetch (2026-12-24, after a truncated 166 of 234 MB file passed as "downloaded"): curl with resume and retries, then a numpy load check. Usage: ogbench_fetch.sh <dataset-name>
set -u; n=$1; d=~/.ogbench/data; mkdir -p $d; PY=~/anaconda3/envs/fst/bin/python
for f in $n.npz $n-val.npz; do
  for try in 1 2 3 4 5 6; do
    curl -sS -L -C - --retry 20 --retry-delay 10 -o $d/$f.part "https://rail.eecs.berkeley.edu/datasets/ogbench/$f" && mv $d/$f.part $d/$f
    $PY -I -c "import numpy as np,sys; z=np.load(sys.argv[1]); [z[k].shape for k in ['observations','actions','terminals']]" $d/$f && { echo "ok $f $(stat -c %s $d/$f) bytes $(date -Is)"; break; }
    echo "invalid $f (try $try), re-fetching"; rm -f $d/$f
  done
done
