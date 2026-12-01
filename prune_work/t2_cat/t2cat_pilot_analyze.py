"""Pass rates of the V100 pilot by base source (CATH / TED), unit kind and length."""
import glob
import sys

import numpy as np
import pandas as pd

J = sys.argv[1]
D = "/home/gridsan/cou/t2cat_data"
su = pd.read_csv(f"{D}/short_cat_units.tsv", sep="\t").drop_duplicates("unit_id").set_index("unit_id")
rows = []
for f in glob.glob(f"/home/gridsan/cou/t2cat_gen/pilot_{J}/templates/*/*.metrics.csv"):
    m = pd.read_csv(f)
    uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
    m["unit_id"] = uid
    rows.append(m)
m = pd.concat(rows)
m = m.join(su[["source", "kind", "n_res"]], on="unit_id")
print(f"units {m.unit_id.nunique()} draws {len(m)} | pass_all {m.pass_all.mean():.3f}")
for g in ["pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all"]:
    print(f"  {g}: {m[g].mean():.3f}")
print(m.groupby(["source", "kind"]).agg(units=("unit_id", "nunique"), draws=("draw", "size"), pass_all=("pass_all", "mean"), tm=("tm_native", "median")).round(3).to_string())
m["lbin"] = pd.cut(m.n_res, [0, 100, 200, 300, 400, 512])
print(m.groupby("lbin", observed=True).agg(units=("unit_id", "nunique"), pass_all=("pass_all", "mean"), pass_tm=("pass_tm", "mean"), pass_loop=("pass_loop", "mean"), pass_break=("pass_break", "mean")).round(3).to_string())
per = m.groupby("unit_id").pass_all.mean()
print(f"per-unit pass_all: units with 0 passing: {int((per == 0).sum())} of {len(per)}; < 0.25: {int((per < 0.25).sum())}; >= 0.75: {int((per >= 0.75).sum())}; quantiles 5/25/50/75: {per.quantile([.05, .25, .5, .75]).round(3).tolist()}")
print(f"tm_native quantiles 5/50/95: {m.tm_native.quantile([.05, .5, .95]).round(3).tolist()}")
