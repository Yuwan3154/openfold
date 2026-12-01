#!/bin/bash
# On-box heartbeat (does not need the agent): every 10 min append a timestamped status line of the T2 CAT-topology jobs and data sizes; stops at the window end.
END=$(date -d "2026-10-21 12:52" +%s)
H=/home/gridsan/cou
while [ "$(date +%s)" -lt "$END" ]; do
  {
    echo "== $(date '+%F %T %Z')"
    squeue -u cou -h -o "%i %j %T %M" | grep -E "t2cat" 
    echo "alloc GB: ted $(du -sB1 $H/ted 2>/dev/null | cut -f1 | awk '{printf "%.1f", $1/1e9}') afdb_v6 $(du -sB1 $H/afdb_v6 2>/dev/null | cut -f1 | awk '{printf "%.1f", $1/1e9}') pack $(du -sB1 $H/t2_synth_v2/pack 2>/dev/null | cut -f1 | awk '{printf "%.1f", $1/1e9}')"
  } >> $H/t2cat_data/heartbeat.log 2>&1
  sleep 600
done
