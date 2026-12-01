"""Inventory of the rule-A fill templates: every passing (pass_all) template of the round dirs (r1-r5 of fill_v2) with its metrics; split taken from fill_units_v2.tsv (round dirs mix train and val units)."""
import argparse
import glob

import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
ap = argparse.ArgumentParser()
ap.add_argument("--round", action="append", required=True, help="name:dir; repeat")
ap.add_argument("--units", default=f"{D}/split_v2/fill_units_v2.tsv")
ap.add_argument("--out", required=True)
a = ap.parse_args()
split = dict(zip(*(lambda u: (u.unit_id, u.split))(pd.read_csv(a.units, sep="\t", usecols=["unit_id", "split"]).drop_duplicates("unit_id"))))
rows = []
for spec in a.round:
    name, d = spec.split(":", 1)
    for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
        m = pd.read_csv(f)
        m = m[m.pass_all]
        if len(m) == 0:
            continue
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        rows.append(m.assign(unit_id=uid, split=split[uid], round=name, npz=f[:-len(".metrics.csv")] + ".npz"))
inv = pd.concat(rows, ignore_index=True)
inv.to_csv(a.out, sep="\t", index=False, compression="gzip")
print(f"passing templates {len(inv)} over {inv.unit_id.nunique()} units | by split {inv.groupby('split').size().to_dict()} | by round {inv.groupby('round').size().to_dict()} | npz files {inv.npz.nunique()}")
