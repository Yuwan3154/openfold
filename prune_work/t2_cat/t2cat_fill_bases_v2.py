"""Bases of the remaining fill (rule A, user RAW 466): the selected entries of every CAT-split that is still short (fill_status_v2.tsv short_a > 0), with the AFDB entry of the TED ones."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
st = pd.read_csv(f"{V}/fill_status_v2.tsv", sep="\t")
short = st[st.short_a > 0][["cat", "split", "n_sel", "syn_a", "short_a"]]
con = duckdb.connect()
con.register("short", short)
b = con.execute(f"select s.cat, s.split, s.src, s.unit_id, sh.short_a, sh.n_sel from read_parquet('{V}/selected_k128.parquet') s join short sh on s.cat = sh.cat and s.split = sh.split").df()
tu = pd.read_csv(f"{V}/selected_k128_ted_units.tsv", sep="\t", usecols=["unit_id", "af_id", "kind", "n_res"])
b = b.merge(tu, on="unit_id", how="left")
b.to_csv(f"{V}/fill_v2_bases.tsv", sep="\t", index=False)
afids = sorted(set(b[b.src == "ted"].af_id.dropna()))
open(f"{V}/fill_v2_afids.txt", "w").write("".join(f"{a}\n" for a in afids))
print("short CAT-splits", len(short), "| base entries", len(b), "| by src", b.src.value_counts().to_dict(), "| TED AFDB entries", len(afids), "| missing templates", int(short.short_a.sum()))
print(b.groupby("split").agg(cat_splits=("cat", lambda s: len(set(s))), entries=("unit_id", "size")).to_string())
