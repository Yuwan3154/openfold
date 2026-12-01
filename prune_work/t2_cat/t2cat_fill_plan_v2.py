"""Round-1 plan of the rule-A fill (user RAW 466) on the K=128 selection: for every still-short (CAT, split) (fill_v2_bases.tsv: missing = 64 - selected entries - existing valid templates) the base units are its selected entries; d = ceil(missing / sum p(L)) draws per base unit with the pilot pass probabilities of t2cat_fill_plan.py (same equal-per-entry rule, user RAW 282/fill rule); a unit serving several groups gets the largest d. Output fill_units_v2.tsv in the fill_units.tsv format."""
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb
import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
P_BINS = [(0, 100, 0.481), (100, 200, 0.737), (200, 300, 0.728), (300, 400, 0.610), (400, 513, 0.301)]
b = pd.read_csv(f"{V}/fill_v2_bases.tsv", sep="\t")
ted = pd.read_csv(f"{V}/selected_k128_ted_units.tsv", sep="\t", usecols=["unit_id", "chopping"], keep_default_na=False)
con = duckdb.connect()
con.register("cu", b[b.src == "cath"][["unit_id"]].drop_duplicates())
cath = con.execute(f"""select a.unit_id, any_value(a.n_found) as n_res, any_value(i.kind) as kind from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') a
  join read_csv('{D}/cath_units_index.tsv.gz', delim='\t', header=true, compression='gzip') i using (unit_id) semi join cu on a.unit_id = cu.unit_id where a.n_found > 0 group by a.unit_id""").df()
b = b.merge(ted, on="unit_id", how="left").merge(cath.rename(columns={"n_res": "n_res_c", "kind": "kind_c"}), on="unit_id", how="left")
b["n_res"] = b.n_res.fillna(b.n_res_c)
b["kind"] = b.kind.fillna(b.kind_c)
b["chopping"] = b.chopping.fillna("")
assert b.n_res.notna().all() and b.kind.notna().all(), "base units without a length / kind"
b["p"] = np.select([(b.n_res > lo) & (b.n_res <= hi) if lo else (b.n_res <= hi) for lo, hi, _ in P_BINS], [p for *_, p in P_BINS])
g = b.groupby(["cat", "split"]).agg(missing=("short_a", "first"), n_units=("unit_id", "nunique"), p_sum=("p", "sum")).reset_index()
g["d"] = np.ceil(g.missing / g.p_sum).astype(int)
g["n"] = 64 - g.missing  # fill_eval reads n as the entries already counted
b = b.merge(g[["cat", "split", "d"]], on=["cat", "split"])
fu = b.groupby(["src", "unit_id", "split"]).agg(d=("d", "max"), n_res=("n_res", "first"), kind=("kind", "first"), af_id=("af_id", "first"), chopping=("chopping", "first"), cats=("cat", lambda x: ";".join(sorted(set(x))))).reset_index()
fu["af_id"] = fu.af_id.fillna("")
fu.to_csv(f"{V}/fill_units_v2.tsv", sep="\t", index=False)
g.to_csv(f"{V}/fill_groups_v2.tsv", sep="\t", index=False)
print(f"groups: train {int((g.split == 'train').sum())}, val {int((g.split == 'val').sum())} | missing sum train {int(g[g.split == 'train'].missing.sum())} val {int(g[g.split == 'val'].missing.sum())}")
print(f"base units {len(fu)} (train {int((fu.split == 'train').sum())}, val {int((fu.split == 'val').sum())}; ted {int((fu.src == 'ted').sum())}, cath {int((fu.src == 'cath').sum())}) | round-1 draws {int(fu.d.sum())} (train {int(fu[fu.split == 'train'].d.sum())}, val {int(fu[fu.split == 'val'].d.sum())})")
print("d per unit quantiles 0/50/95/100:", fu.d.quantile([0, .5, .95, 1]).tolist(), "| n_res quantiles 0/50/100:", fu.n_res.quantile([0, .5, 1]).tolist())
