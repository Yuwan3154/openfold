#!/bin/bash
# S1a of T2_CATTOPO_REGIME_PLAN.md: per-CAT counts of TED domains passing the decided filters (consensus high|medium, mean pLDDT >= 80, CAT assigned, domain nres < 512); streaming, no per-row output.
# TED columns (S0, 0-based): 0 id, 2 consensus, 4 nres_domain, 6 mean pLDDT, 13 CATH label ('-' = none; 3 or 4 fields).
set -u
TED=/orcd/scratch/orcd/011/chenxiou/proteina_hot_data/d_FS/ted_365m.domain_summary.cath.globularity.taxid.tsv
OUT=${OUT:-/orcd/compute/so3/002/chenxi/t2_cat/s1a}
LIMIT=${LIMIT:-0}
mkdir -p "$OUT"
if [ "$LIMIT" -gt 0 ]; then SRC="head -n $LIMIT $TED"; else SRC="cat $TED"; fi
$SRC | awk -F'\t' -v out="$OUT" '
{ total++
  if ($3 != "high" && $3 != "medium") { bad_consensus++; next }
  if ($14 == "-") { no_cat++; next }
  if ($7 + 0 < 80) { low_plddt++; next }
  if ($5 + 0 >= 512) { too_long++; next }
  split($14, p, "."); cat = p[1] "." p[2] "." p[3]
  n[cat]++; len_sum[cat] += $5
  kept++ }
END { for (c in n) printf "%s\t%d\t%.1f\n", c, n[c], len_sum[c] / n[c] > out "/cat_counts.tsv"
      printf "total\t%d\nbad_consensus\t%d\nno_cat\t%d\nlow_plddt\t%d\ntoo_long\t%d\nkept\t%d\n", total, bad_consensus, no_cat, low_plddt, too_long, kept > out "/reasons.tsv" }'
rc=$?
echo "awk rc=$rc"
cat "$OUT/reasons.tsv"
echo "CATs with rows: $(wc -l < "$OUT/cat_counts.tsv")"
exit $rc
