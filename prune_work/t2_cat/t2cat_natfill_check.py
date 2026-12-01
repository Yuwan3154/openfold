"""Why do 423 of 2,432 train natives differ in length from fill_units.n_res? Compare each native's length with (a) fill_units.n_res, (b) the unit's own length: cath_units_index.n_res for CATH units, the TED unit table's n_res for TED units."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
fu = fu[fu.split == "train"].drop_duplicates("unit_id")
ci = pd.read_csv(f"{D}/cath_units_index.tsv.gz", sep="\t").set_index("unit_id").n_res
ted = duckdb.connect().execute(f"select unit_id, n_res from read_parquet('{D}/ted_units/ted_units.parquet')").df().set_index("unit_id").n_res
rows = []
for r in fu.itertuples():
    n = int(np.load(f"{D}/natives_fill/{r.unit_id[1:3]}/{r.unit_id}.npz")["coords"].shape[0])
    own = ci.get(r.unit_id) if r.src == "cath" else ted.get(r.unit_id)
    rows.append((r.src, r.kind, n, r.n_res, own))
df = pd.DataFrame(rows, columns=["src", "kind", "native_len", "fill_n_res", "unit_len"])
df["diff_fill"] = df.native_len != df.fill_n_res
df["diff_unit"] = df.native_len != df.unit_len
print(df.groupby(["src", "kind"]).agg(units=("native_len", "size"), differs_from_fill_n_res=("diff_fill", "sum"), differs_from_unit_len=("diff_unit", "sum")).to_string())
print("native length == the unit table's own length for", int((~df.diff_unit).sum()), "of", len(df))
