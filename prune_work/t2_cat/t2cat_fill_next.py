"""Work lists of the next fill round: the base units (fill_units.tsv, one split) that belong to a group still short in the evaluation table (fill_eval_*.tsv), dealt round-robin into --shards lists s<k>.txt."""
import argparse
import os

import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
ap = argparse.ArgumentParser()
ap.add_argument("--eval", required=True)
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shards", type=int, required=True)
ap.add_argument("--units", default=f"{D}/fill_units.tsv")
a = ap.parse_args()
g = pd.read_csv(a.eval, sep="\t")
if "split" in g.columns:
    g = g[g.split == a.split]
short = set(g[g.short > 0].cat)
fu = pd.read_csv(a.units, sep="\t")
fu = fu[fu.split == a.split]
sel = fu[[bool(set(c.split(";")) & short) for c in fu.cats]]
ids = sorted(sel.unit_id)
os.makedirs(a.out, exist_ok=True)
for s in range(a.shards):
    open(f"{a.out}/s{s}.txt", "w").write("".join(f"{x}\n" for x in ids[s::a.shards]))
print(f"short groups {len(short)} | base units in them {len(ids)} | n_res quantiles 0/50/100 {sel.n_res.quantile([0, .5, 1]).tolist()} | kinds {sel.groupby(['src', 'kind']).size().to_dict()}")
