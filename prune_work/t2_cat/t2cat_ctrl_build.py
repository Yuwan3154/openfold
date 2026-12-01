"""Build UNEDITED-control stage A plans (no insertion / deletion / mutation: ops = [], orig_idx = arange(L), seq = the native sequence) for the hard base units, copying the per-unit header (chain, L, names) of an existing stage A json, so that stage B can be run on the unedited native at the same noise levels."""
import glob
import json
import os
import sys

import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
G = "/home/gridsan/cou/t2cat_gen"
OUT = sys.argv[1]
ND = int(sys.argv[2])
st = pd.read_csv(f"{D}/fill_final_status.tsv", sep="\t")
short = st[st.short > 0]
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
srcdirs = {"train": f"{G}/fill_r1", "val": f"{G}/fill_rounds/val_r1"}
units = []
for sp in ("train", "val"):
    cats = set(short[short.split == sp].cat)
    sub = fu[fu.split == sp]
    hard = sorted(u for u, c in zip(sub.unit_id, sub.cats) if set(c.split(";")) & cats)
    units += [(sp, u) for u in (hard if sp == "train" else hard[::5])]
os.makedirs(OUT, exist_ok=True)
n = 0
with open(f"{OUT}/units.txt", "w") as lst:
    for sp, u in units:
        pj = glob.glob(f"{srcdirs[sp]}/out_b*_s*/stageA/*/{u}.json") or glob.glob(f"{G}/fill_rounds/val_r1rest/out_b*_s*/stageA/*/{u}.json")
        if not pj:
            continue
        d = json.load(open(pj[0]))
        L = d["L"]
        nat = json.load(open(pj[0]))["plans"][0]
        seq = d["names"]
        d["plans"] = [dict(draw=k, ops=[], orig_idx=list(range(L)), mut_idx=[], n_ins=0, n_del=0, n_mut=0, seq=seq) for k in range(ND)]
        os.makedirs(f"{OUT}/stageA/{u[1:3]}", exist_ok=True)
        json.dump(d, open(f"{OUT}/stageA/{u[1:3]}/{u}.json", "w"))
        lst.write(u + "\n")
        n += 1
print(f"control stage A plans written for {n} of {len(units)} units, {ND} unedited draws each")
