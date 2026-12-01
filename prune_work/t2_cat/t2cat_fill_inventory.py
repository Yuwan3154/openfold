"""Inventory of the synthetic fill templates: every passing template of every round dir with its metrics, and the final per-(CAT, split) status (real units + passing templates vs 64)."""
import argparse
import glob

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
ap = argparse.ArgumentParser()
ap.add_argument("--round", action="append", required=True, help="split:round_name:dir (dir holds out_b*_s*/templates/*/*.metrics.csv); repeat")
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = []
for spec in a.round:
    split, name, d = spec.split(":", 2)
    for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
        m = pd.read_csv(f)
        m = m[m.pass_all]
        if len(m) == 0:
            continue
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        m = m.assign(unit_id=uid, split=split, round=name, npz=f[:-len(".metrics.csv")] + ".npz")
        rows.append(m)
inv = pd.concat(rows, ignore_index=True)
inv.to_csv(f"{a.out}/fill_inventory.tsv.gz", sep="\t", index=False, compression="gzip")
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
per = inv.groupby(["split", "unit_id"]).size().rename("n_pass").reset_index()
ex = fu.assign(cat=fu.cats.str.split(";")).explode("cat").merge(per, on=["split", "unit_id"], how="left").fillna({"n_pass": 0})
g = pd.read_csv(f"{D}/fill_groups.tsv", sep="\t")
st = ex.groupby(["cat", "split"]).n_pass.sum().rename("synthetic").reset_index().merge(g[["cat", "split", "n"]], on=["cat", "split"])
st["total"] = st.n + st.synthetic
st["short"] = np.maximum(0, 64 - st.total)
st.to_csv(f"{a.out}/fill_final_status.tsv", sep="\t", index=False)
print(f"passing templates {len(inv)} over {inv.unit_id.nunique()} units | by split {inv.groupby('split').size().to_dict()} | by round {inv.groupby(['split', 'round']).size().to_dict()}")
for sp in ("train", "val"):
    s = st[st.split == sp]
    print(f"{sp}: groups {len(s)} | reached 64: {int((s.short == 0).sum())} | short: {int((s.short > 0).sum())} (missing {int(s.short.sum())}) | synthetic templates counted {int(s.synthetic.sum())}")
print("tm_native of the passing templates quantiles 0/5/50/95/100:", inv.tm_native.quantile([0, .05, .5, .95, 1]).round(3).tolist(), "| L/L_native quantiles 0/50/100:", (inv.L / inv.L_native).quantile([0, .5, 1]).round(3).tolist())
print("edit sizes (n_ins, n_del, n_mut) medians:", inv.n_ins.median(), inv.n_del.median(), inv.n_mut.median())
print("npz files referenced:", inv.npz.nunique())
