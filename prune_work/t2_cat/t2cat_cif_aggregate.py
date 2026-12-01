"""Aggregate the per-shard CATH extraction outputs (sNNNN.json): validation counters, the unit/annotation table and per-CAT unit counts (an annotation counts only when its domain has >= 1 kept residue)."""
import glob
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "/home/gridsan/cou/t2cat_data/cath_units"
files = sorted(glob.glob(f"{D}/s*.json"))
tot, rows, n_units, n_res = Counter(), [], 0, 0
for f in files:
    j = json.load(open(f))
    tot.update(j["counters"])
    n_units += j["n_units"]
    n_res += j["n_res"]
    shard = f.rsplit("/", 1)[-1][:-5]
    for uid, anns in j["ann"].items():
        for an in anns:
            rows.append((shard, uid, an["domain_id"], an["cat"], an["H"], an["n_found"], an["list_length"]))
print(f"shards {len(files)} units {n_units} residues {n_res}")
print({k: int(v) for k, v in sorted(tot.items())})
print(f"domain length == CATH list length: {tot['domain_len_equal'] / tot['domains']:.4f}; within 5 %: {tot['domain_len_within_5pct'] / tot['domains']:.4f}; empty: {tot['domain_empty']}")
ann = pd.DataFrame(rows, columns=["shard", "unit_id", "domain_id", "cat", "H", "n_found", "list_length"])
n_rows_raw = len(ann)
ann = ann.sort_values(["shard", "unit_id", "domain_id"], kind="stable").drop_duplicates(["unit_id", "domain_id"], keep="first")
print(f"annotation rows {n_rows_raw} -> {len(ann)} after keeping the first copy (lowest shard: store before the RCSB-fetched obsolete tars) of each (unit, domain); unique units {ann.unit_id.nunique()}; unique CATH domains annotated {ann.domain_id.nunique()} of 601328, with >= 1 kept residue {ann[ann.n_found > 0].domain_id.nunique()}")
ann.to_csv(f"{D}/../cath_unit_annotations.tsv.gz", sep="\t", index=False, compression="gzip")
ok = ann[ann.n_found > 0]
cnt = ok.groupby("cat").unit_id.nunique()
print(f"annotations {len(ann)} usable {len(ok)} CATs {len(cnt)} | CATs < 64 units: {(cnt < 64).sum()} | quantiles 0/25/50/75/100: {np.percentile(cnt, [0, 25, 50, 75, 100]).tolist()}")
cnt.rename("n_units").to_csv(f"{D}/../cath_unit_cat_counts.tsv", sep="\t")
