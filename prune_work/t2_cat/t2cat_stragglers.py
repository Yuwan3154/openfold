"""Case table of the CAT-splits still short after rounds 1-3 of the rule-A fill: per base unit its identity (CATH PDB chain or AFDB entry), length, draws, pass rates of every gate, mean breaks, and native-structure descriptors (CA-CA gaps, secondary structure, TED pLDDT)."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from biotite.structure import Atom, array, annotate_sse

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
G = "/home/gridsan/cou/t2cat_gen"
short = pd.concat([pd.read_csv(f"{V}/fill_eval_v2_r123_{s}.tsv", sep="\t").assign(split=s) for s in ("train", "val")])
short = short[short.short > 0][["cat", "split", "n", "n_units", "passed", "drawn", "units_zero", "short"]]
fu = pd.read_csv(f"{V}/fill_units_v2.tsv", sep="\t", dtype=str, keep_default_na=False)
fu["n_res"] = fu.n_res.astype(float).astype(int)
fu = fu.assign(cat=fu.cats.str.split(";")).explode("cat").merge(short[["cat", "split"]], on=["cat", "split"])
units = sorted(fu.unit_id.unique())
rows = []
for r in ("fill_v2_r1", "fill_v2_r2", "fill_v2_r3"):
    for f in glob.glob(f"{G}/{r}/out_b*_s*/templates/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        if uid in set(units):
            rows.append(pd.read_csv(f, usecols=["pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all", "n_broken", "tm_native", "L"]).assign(unit_id=uid))
m = pd.concat(rows).groupby("unit_id").agg(draws=("L", "size"), pass_tm=("pass_tm", "mean"), pass_bond=("pass_bond", "mean"), pass_loop=("pass_loop", "mean"), pass_break=("pass_break", "mean"), pass_all=("pass_all", "mean"), mean_broken=("n_broken", "mean"), min_broken=("n_broken", "min"), tm_native=("tm_native", "mean")).reset_index()
nat = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{D}/natives_fill/*/*.npz")}
feat = []
for uid in units:
    z = np.load(nat[uid])
    ca = z["coords"][:, 1]
    step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    at = array([Atom(c, chain_id="A", res_id=i + 1, ins_code="", res_name="GLY", atom_name="CA", element="C", hetero=False) for i, c in enumerate(ca.astype(float))])
    s = annotate_sse(at)
    seq = str(z["sequence"])
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    feat.append((uid, int((step > 4.0).sum()), float((s == "a").mean()), float((s == "b").mean()), float((s == "c").mean()), rg, float(rg / len(ca) ** 0.38), seq[:60], int(z["n_incomplete"])))
F = pd.DataFrame(feat, columns=["unit_id", "native_gaps", "helix", "strand", "coil", "rg", "rg_norm", "seq60", "n_incomplete"])
ta = duckdb.connect().execute(f"select unit_id, avg(plddt) as plddt from read_parquet('{D}/ted_units/ted_annot.parquet') group by 1").df()
out = fu[["cat", "split", "src", "unit_id", "n_res", "kind", "af_id", "chopping"]].merge(short, on=["cat", "split"]).merge(m, on="unit_id", how="left").merge(F, on="unit_id", how="left").merge(ta, on="unit_id", how="left")
out.to_csv(f"{V}/stragglers_cases.tsv", sep="\t", index=False)
pd.set_option("display.width", 250)
print("cases (CAT-split groups):", short.shape[0], "| base units:", len(units), "| by src:", out.drop_duplicates("unit_id").src.value_counts().to_dict())
print(out[["cat", "split", "src", "unit_id", "n_res", "short", "draws", "pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all", "mean_broken", "min_broken", "helix", "strand", "coil", "native_gaps", "plddt"]].round(2).sort_values(["short", "cat"], ascending=[False, True]).head(80).to_string(index=False))
