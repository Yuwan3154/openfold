"""FIXED validation chain set for the sampling metrics of the CAT regime (the T8 construction of scratchpad/t8_val_fixed32.py, user 2026-10-14, transposed to the CAT store): ONE real val query member per CAT (the CAT is the unit of this regime), every member with a partner entry; 32 equal-size length groups; the member nearest the group's median length; no pair TM >= 0.5 within the 32 (TM normalised by the shorter chain, reference USalign); a group's next-nearest member replaces a clashing pick. Output: one member id per line."""
import argparse
import os
import tempfile

import numpy as np
import pandas as pd

from proteinfoundation.datasets.cat_pair_data import write_ca_pdb
from proteinfoundation.datasets.cat_unit_store import UnitStore, seg_positions
from proteinfoundation.utils.precompute_synthetic_topology_index import usalign_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--max-tm", type=float, default=0.5)
a = ap.parse_args()
st = UnitStore(a.store)
m = st.members.merge(st.entries[["entry_id", "kind"]], on="entry_id")
val = m[m.split == "val"]
n_entries = val.groupby("cat").entry_id.nunique()
q = val[(val.role == "query") & (val.cat.map(n_entries) >= 2)].copy()
q["L"] = [len(seg_positions(s)) for s in q.seg]
cand = q.groupby("cat", group_keys=False).apply(lambda g: g.sample(1, random_state=a.seed)).sort_values("L").reset_index(drop=True)
print(f"candidates: one per CAT = {len(cand)} (val CATs with a partner entry); kinds {cand.kind.value_counts().to_dict()}; L min/median/max {cand.L.min()}/{int(cand.L.median())}/{cand.L.max()}", flush=True)
groups = np.array_split(np.arange(len(cand)), a.n)


def ca(member_id):
    r = m[m.member_id == member_id].iloc[0]
    e = st.entry(r.entry_id)
    return np.array(e["coords"])[seg_positions(r.seg), 1].astype(np.float32)


def tm_shorter(x, y, td):
    if len(x) > len(y):
        x, y = y, x
    px, py = os.path.join(td, "x.pdb"), os.path.join(td, "y.pdb")
    write_ca_pdb(x, np.ones(len(x), bool), px)
    write_ca_pdb(y, np.ones(len(y), bool), py)
    return usalign_pairs(px, py, len(x), len(y), binary=os.environ["T2CAT_USALIGN"])[1]


chosen, coords, worst = [], [], 0.0
with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
    for gi, idx in enumerate(groups):
        g = cand.iloc[idx]
        order = g.iloc[np.argsort(np.abs(g.L.to_numpy() - np.median(g.L.to_numpy())))]
        for _, r in order.iterrows():
            x = ca(r.member_id)
            tms = [tm_shorter(x, y, td) for y in coords]
            if all(t < a.max_tm for t in tms):
                chosen.append(r)
                coords.append(x)
                worst = max([worst] + tms)
                break
        else:
            raise SystemExit(f"group {gi}: no member with TM < {a.max_tm} to the earlier picks")
out = pd.DataFrame(chosen)
open(a.out, "w").write("".join(f"{i}\n" for i in out.member_id))
print(f"chosen {len(out)} members | kinds {out.kind.value_counts().to_dict()} | L {out.L.min()}-{out.L.max()} (median {int(out.L.median())}) | max pairwise TM (shorter-normalised) {worst:.4f}")
print(out[["member_id", "cat", "kind", "L"]].to_string(index=False))
