#!/bin/bash
# Upload everything git ignores (trained agents, dumps, own recordings, fed_growth data) to the GitHub release
# "checkpoints-2026-12-26" of spateria/FedAdviceSharing as tar parts of at most 1900 MB (release assets may be 2 GB each).
# Resumable: a part whose asset already exists with the same size is skipped. Staging under ~/next_work_release_staging (outside the repo).
# Manifest (name, bytes, sha256) in ~/next_work_release_staging/manifest.txt, committed as release_manifest.txt when the upload ends.
# Usage: setsid nohup bash scripts/gh_release_upload.sh > logs/release_upload.log 2>&1 &
set -u; N=/home/shubhamp/next_work; cd $N; ST=$HOME/next_work_release_staging; mkdir -p $ST; T=$(cat ~/.config/next_work_github_token)
API=https://api.github.com/repos/spateria/FedAdviceSharing; UP=https://uploads.github.com/repos/spateria/FedAdviceSharing
RID=$(curl -s -H "Authorization: Bearer $T" $API/releases/tags/checkpoints-2026-12-26 | python3 -I -c "import sys,json; print(json.load(sys.stdin)['id'])")
echo "release $RID, start $(date -Is)"
assets() { curl -s -H "Authorization: Bearer $T" "$API/releases/$RID/assets?per_page=100&page=$1"; }
have() { for p in 1 2 3 4 5 6; do assets $p | python3 -I -c "import sys,json; [print(a['name'], a['size']) for a in json.load(sys.stdin)]"; done; }
pack() { # pack <label> <find-args...> : tar the matching files (paths relative to the repo root) into parts
  local lab=$1; shift; [ -f $ST/$lab.done ] && { echo "packed $lab (cached)"; return; }
  find "$@" -type f -print0 | tar --null -T - -cf - | split -b 1900m -a 2 - $ST/$lab.tar.part. && touch $ST/$lab.done && echo "packed $lab: $(ls $ST/$lab.tar.part.* | wc -l) parts ($(date -Is))"
}
for d in subgoal_teaching/results/*/; do b=$(basename $d); pack results_$b $d \( -name '*.msgpack' -o -name '*.npz' -o -name '*.pkl' -o -name '*.pt' \); done
pack data_bodyworld subgoal_teaching/data/bodyworld
pack fed_growth_data fed_growth/data
have > $ST/have.txt; echo "assets already up: $(wc -l < $ST/have.txt)"
: > $ST/manifest.txt
for f in $(ls $ST/*.tar.part.* | sort); do n=$(basename $f); sz=$(stat -c %s $f); [ $sz -eq 0 ] && continue
  if grep -q "^$n $sz$" $ST/have.txt; then echo "skip $n"; else
    for try in 1 2 3; do code=$(curl -s -o $ST/resp.json -w '%{http_code}' -X POST -H "Authorization: Bearer $T" -H "Content-Type: application/octet-stream" --data-binary @$f "$UP/releases/$RID/assets?name=$n"); [ "$code" = 201 ] && break; echo "  $n try $try http $code: $(head -c 200 $ST/resp.json)"; grep -q already_exists $ST/resp.json && break; sleep 30; done
    echo "uploaded $n ($sz bytes) http $code $(date -Is)"; fi
  echo "$n $sz $(sha256sum $f | cut -d' ' -f1)" >> $ST/manifest.txt
done
echo "ALL UPLOADED $(date -Is); parts $(wc -l < $ST/manifest.txt), bytes $(awk '{s+=$2} END {print s}' $ST/manifest.txt)"
