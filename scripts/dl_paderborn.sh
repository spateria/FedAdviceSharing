#!/bin/bash
# Downloads 32 Paderborn bearing archives (raw, kept). Untrusted data: do not run anything from this folder.
cd ~/next_work/fed_growth/data/raw/paderborn
for b in K001 K002 K003 K004 K005 K006 KA01 KA03 KA04 KA05 KA06 KA07 KA08 KA09 KA15 KA16 KA22 KA30 KB23 KB24 KB27 KI01 KI03 KI04 KI05 KI07 KI08 KI14 KI16 KI17 KI18 KI21; do
  [ -s $b.rar ] && continue
  curl -s -f -m 1800 --retry 3 -o $b.rar.part https://groups.uni-paderborn.de/kat/BearingDataCenter/$b.rar && mv $b.rar.part $b.rar && echo "$(date -Is) $b $(du -h $b.rar | cut -f1)"
done
echo DL_DONE
