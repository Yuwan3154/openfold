"""Follow-up of t2cat_break_cause.py: disorder proxies. (a) AFDB units: mean pLDDT of the TED domain (low pLDDT = disordered / low-confidence regions) vs break rate and pass_break, within length bins; (b) native secondary structure with biotite annotate_sse (P-SEA) on residue-labelled CA atoms."""
import sys

import numpy as np
import pandas as pd
from biotite.structure import Atom, array, annotate_sse
from scipy.stats import spearmanr

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
u = pd.read_csv(f"{D}/break_cause_units.tsv", sep="\t", dtype={"unit_id": str})
ta = duckdb.connect().execute(f"select unit_id, avg(plddt) as plddt from read_parquet('{D}/ted_units/ted_annot.parquet') group by 1").df()
u = u.merge(ta, on="unit_id", how="left")
a = u[u.cls == "AFDB"].copy()
print("AFDB units with pLDDT:", int(a.plddt.notna().sum()), "of", len(a), "| pLDDT quantiles 5/25/50/75/95:", a.plddt.quantile([.05, .25, .5, .75, .95]).round(1).tolist())
print("Spearman pLDDT vs break rate:", round(spearmanr(a.plddt, a.rate, nan_policy="omit")[0], 2), "| vs pass_break:", round(spearmanr(a.plddt, a.pass_break, nan_policy="omit")[0], 2), "| vs n_res:", round(spearmanr(a.plddt, a.n_res, nan_policy="omit")[0], 2))
a["lb"] = pd.cut(a.n_res, [0, 100, 200, 300, 512])
a["pq"] = pd.qcut(a.plddt, 3, labels=["low", "mid", "high"])
print("pass_break by length bin x pLDDT tercile:\n", a.pivot_table(index="lb", columns="pq", values="pass_break", aggfunc="mean", observed=True).round(3).to_string())
print("units per cell:\n", a.pivot_table(index="lb", columns="pq", values="unit_id", aggfunc="count", observed=True).to_string())

nat = {}
import glob, os
for f in glob.glob(f"{D}/natives_fill/*/*.npz"):
    nat[os.path.basename(f)[:-4]] = f
rows = []
for uid in u.unit_id:
    ca = np.load(nat[uid])["coords"][:, 1]
    at = array([Atom(c, chain_id="A", res_id=i + 1, ins_code="", res_name="GLY", atom_name="CA", element="C", hetero=False) for i, c in enumerate(ca.astype(float))])
    s = annotate_sse(at)
    rows.append(((s == "a").mean(), (s == "b").mean(), (s == "c").mean()))
S = pd.DataFrame(rows, columns=["helix", "strand", "coil"])
u = pd.concat([u.drop(columns=["helix", "strand", "coil"]).reset_index(drop=True), S], axis=1)
print("sse sample:", S.describe().loc[["mean", "min", "max"]].round(3).to_dict())
for c in ("helix", "strand", "coil"):
    print(f"Spearman {c} vs break rate {spearmanr(u[c], u.rate)[0]:+.2f} | vs pass_break {spearmanr(u[c], u.pass_break)[0]:+.2f}")
u["lb"] = pd.cut(u.n_res, [0, 100, 200, 300, 512])
u["cq"] = pd.qcut(u.coil, 4, duplicates="drop")
print("pass_break by length bin x coil quartile:\n", u.pivot_table(index="lb", columns="cq", values="pass_break", aggfunc="mean", observed=True).round(3).to_string())
print("hard fraction by coil quartile:", u.groupby("cq", observed=True).hard.mean().round(3).to_dict())
