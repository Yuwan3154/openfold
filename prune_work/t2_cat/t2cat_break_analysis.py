"""Why does the break gate fail? n_broken (template CA-CA steps > 4.0 A, steps between two native-adjacent survivors excluded only if the native step is itself broken) versus the number of edit seams (len(ops) of the stage A plan: every insertion and deletion segment creates one non-native-adjacent step), for the base units of the still-short groups and for all other units, rewind 125 round 1 and rewind 100 round 2b."""
import glob
import json

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
G = "/home/gridsan/cou/t2cat_gen"
st = pd.read_csv(f"{D}/fill_final_status.tsv", sep="\t")
short = st[st.short > 0]
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
rounds = {("train", "r1"): f"{G}/fill_r1", ("train", "r2b"): f"{G}/fill_rounds/train_r2b", ("val", "r1"): f"{G}/fill_rounds/val_r1", ("val", "r2b"): f"{G}/fill_rounds/val_r2b"}
rows = []
for (sp, rn), d in rounds.items():
    cats = set(short[short.split == sp].cat)
    sub = fu[fu.split == sp]
    in_short = {u for u, c in zip(sub.unit_id, sub.cats) if set(c.split(";")) & cats}
    for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        m = pd.read_csv(f, usecols=["draw", "L", "L_native", "n_ins", "n_del", "n_mut", "n_broken", "pass_tm", "pass_bond", "pass_loop", "pass_break"])
        pj = glob.glob(f"{f.split('/templates/')[0]}/stageA/*/{uid}.json")
        if not pj:
            continue
        plans = {p["draw"]: len(p["ops"]) for p in json.load(open(pj[0]))["plans"]}
        m["n_seams"] = m.draw.map(plans)
        m["group"] = "short-group units" if uid in in_short else "other units"
        m["split"], m["round"] = sp, rn
        rows.append(m)
m = pd.concat(rows)
m["seam_bin"] = pd.cut(m.n_seams, [0, 2, 3, 4, 5, 6, 8, 20])
for (sp, rn), g in m.groupby(["split", "round"]):
    print(f"== {sp} {rn}: draws {len(g)}")
    t = g.groupby(["group", "seam_bin"], observed=True).agg(draws=("draw", "size"), pass_break=("pass_break", "mean"), mean_broken=("n_broken", "mean"), median_broken=("n_broken", "median")).round(3)
    print(t.to_string())
sh = m[(m.group == "short-group units") & ~m.pass_break]
print("short-group failing draws: n_broken distribution (share):", sh.n_broken.clip(upper=8).value_counts(normalize=True).sort_index().round(3).to_dict())
print("share of failing draws with n_broken <= n_seams (every break could be a seam):", round(float((sh.n_broken <= sh.n_seams).mean()), 3), "| with n_broken == 2:", round(float((sh.n_broken == 2).mean()), 3))
m["Lbin"] = pd.cut(m.L, [0, 100, 200, 300, 400, 520])
print(m[m.group == "short-group units"].groupby("Lbin", observed=True).agg(draws=("draw", "size"), pass_break=("pass_break", "mean"), mean_broken=("n_broken", "mean")).round(3).to_string())
print("seam count distribution overall:", m.n_seams.value_counts(normalize=True).sort_index().round(3).to_dict())
