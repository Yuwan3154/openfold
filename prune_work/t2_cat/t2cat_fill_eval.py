"""Evaluate fill rounds: passing templates per base unit (stage B metrics.csv pass_all, over all given round dirs) -> per (CAT, split) group: real units + passing templates vs 64, the groups still short, the units without any passing draw."""
import argparse
import glob

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--rounds", nargs="+", required=True, help="dirs like /home/gridsan/cou/t2cat_gen/fill_r1 (out_b*_s*/templates/*/*.metrics.csv inside)")
ap.add_argument("--out", required=True)
ap.add_argument("--units", default=f"{D}/fill_units.tsv")
ap.add_argument("--groups", default=f"{D}/fill_groups.tsv")
a = ap.parse_args()
rows = []
for r in a.rounds:
    for f in glob.glob(f"{r}/out_b*_s*/templates/*/*.metrics.csv"):
        m = pd.read_csv(f, usecols=["draw", "pass_all", "tm_native"])
        rows.append((r, f.rsplit("/", 1)[-1][:-len(".metrics.csv")], len(m), int(m.pass_all.sum())))
pu = pd.DataFrame(rows, columns=["round", "unit_id", "n_draw", "n_pass"]).groupby("unit_id")[["n_draw", "n_pass"]].sum().reset_index()
fu = pd.read_csv(a.units, sep="\t")
fu = fu[fu.split == a.split].merge(pu, on="unit_id", how="left").fillna({"n_draw": 0, "n_pass": 0})
g = pd.read_csv(a.groups, sep="\t")
g = g[g.split == a.split]
ex = fu.assign(cat=fu.cats.str.split(";")).explode("cat")
agg = ex.groupby("cat").agg(passed=("n_pass", "sum"), drawn=("n_draw", "sum"), units_zero=("n_pass", lambda x: int((x == 0).sum()))).reset_index()
g = g.merge(agg, on="cat", how="left")
g["total"] = g.n + g.passed
g["short"] = np.maximum(0, 64 - g.total)
g.to_csv(a.out, sep="\t", index=False)
print(f"split {a.split}: units {len(fu)} drawn {int(fu.n_draw.sum())} passing {int(fu.n_pass.sum())} ({fu.n_pass.sum() / max(fu.n_draw.sum(), 1):.3f}) | units with 0 passing draws {int((fu.n_pass == 0).sum())} of {len(fu)}")
print(f"groups {len(g)} | reached 64 (real + passing): {int((g.short == 0).sum())} | still short: {int((g.short > 0).sum())}, missing sum {int(g.short.sum())} | groups with every base unit at 0 passing: {int(((g.units_zero == g.n_units) & (g.short > 0)).sum())}")
print(g[g.short > 0].sort_values("short", ascending=False).head(10)[["cat", "n", "n_units", "passed", "total", "short"]].to_string(index=False))
