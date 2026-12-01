"""Does the break count of the hard units follow the edit sizes? n_broken vs n_ins / n_del / n_mut / L / n_seams for the base units of the still-short groups (stage B metrics + stage A seam counts)."""
import glob
import json

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
G = "/home/gridsan/cou/t2cat_gen"
st = pd.read_csv(f"{D}/fill_final_status.tsv", sep="\t")
short = st[st.short > 0]
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
rounds = {("train", "r1"): f"{G}/fill_r1", ("val", "r1"): f"{G}/fill_rounds/val_r1", ("train", "r2b"): f"{G}/fill_rounds/train_r2b", ("val", "r2b"): f"{G}/fill_rounds/val_r2b"}
rows = []
for (sp, rn), d in rounds.items():
    cats = set(short[short.split == sp].cat)
    sub = fu[fu.split == sp]
    hard = {u for u, c in zip(sub.unit_id, sub.cats) if set(c.split(";")) & cats}
    for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        if uid not in hard:
            continue
        m = pd.read_csv(f, usecols=["draw", "L", "L_native", "n_ins", "n_del", "n_mut", "n_broken"])
        m["unit"], m["split"], m["round"] = uid, sp, rn
        rows.append(m)
m = pd.concat(rows)
m["rate"] = m.n_broken / m.L
for (sp, rn), g in m.groupby(["split", "round"]):
    print(f"== {sp} {rn}: draws {len(g)} units {g.unit.nunique()} | Pearson r of n_broken with n_ins {g.n_broken.corr(g.n_ins):.2f}, n_del {g.n_broken.corr(g.n_del):.2f}, n_mut {g.n_broken.corr(g.n_mut):.2f}, L {g.n_broken.corr(g.L):.2f}")
    print("   mean n_broken by n_ins/L bin:", g.groupby(pd.cut(g.n_ins / g.L_native, [0, .06, .07, .08, .09, .11]), observed=True).n_broken.mean().round(1).to_dict())
    pu = g.groupby("unit").agg(mean_broken=("n_broken", "mean"), L=("L", "median"), min_broken=("n_broken", "min"), n=("draw", "size"))
    print("   per-unit mean n_broken quantiles 5/25/50/75/95:", pu.mean_broken.quantile([.05, .25, .5, .75, .95]).round(1).tolist(), "| per-unit MIN n_broken over its draws, quantiles 5/50/95:", pu.min_broken.quantile([.05, .5, .95]).tolist(), "| units whose best draw has <= 1 break:", int((pu.min_broken <= 1).sum()), "of", len(pu))
    print("   mean breaks per residue (rate) quantiles over units 25/50/75:", (pu.mean_broken / pu.L).quantile([.25, .5, .75]).round(3).tolist())
