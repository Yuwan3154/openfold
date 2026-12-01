"""Fill status under the re-split + K=128 selection: per (CAT, split) stored entries = selected representatives; existing synthetic templates count for every CAT of their base unit if the base unit is still train/val in the SAME split in split_v2 (not blocked/test). Variant A: any such base; variant B: only bases that are themselves selected entries of that CAT-split."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
con = duckdb.connect()
sel = con.execute(f"select * from read_parquet('{V}/selected_k128.parquet')").df()
con.execute(f"create table fu as select distinct unit_id from read_csv('{D}/fill_units.tsv', delim='\t', header=true)")
sp = con.execute(f"select s.src, s.unit_id, s.split as split2 from read_parquet('{V}/unit_split.parquet') s semi join fu on s.unit_id = fu.unit_id").df()
inv = pd.read_csv(f"{D}/fill_inventory.tsv.gz", sep="\t", usecols=["unit_id", "split", "round"])
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t", dtype=str, keep_default_na=False)[["src", "unit_id", "cats"]].drop_duplicates("unit_id")
inv = inv.merge(fu, on="unit_id", how="left")
assert inv.src.notna().all()
inv = inv.merge(sp, on=["src", "unit_id"], how="left")
print("templates", len(inv), "| base unit status in split_v2:", inv.split2.fillna("missing").value_counts().to_dict())
ok = inv[inv.split2 == inv.split].copy()
print("templates kept (base still in the same split):", len(ok), "| dropped:", len(inv) - len(ok))
ok = ok.assign(cat=ok.cats.str.split(";")).explode("cat")
selk = sel[["cat", "split", "src", "unit_id"]].assign(selected=True)
okb = ok.merge(selk, on=["cat", "split", "src", "unit_id"], how="left")
a = ok.groupby(["cat", "split"]).size().rename("syn_a")
b = okb[okb.selected.fillna(False)].groupby(["cat", "split"]).size().rename("syn_b")
n = sel.groupby(["cat", "split"]).size().rename("n_sel")
t = pd.concat([n, a, b], axis=1).fillna(0).astype(int).reset_index()
t["short_a"] = (64 - t.n_sel - t.syn_a).clip(lower=0)
t["short_b"] = (64 - t.n_sel - t.syn_b).clip(lower=0)
t["need0"] = (64 - t.n_sel).clip(lower=0)
t.to_csv(f"{V}/fill_status_v2.tsv", sep="\t", index=False)
for sp_, g in t.groupby("split"):
    print(f"{sp_}: CAT-splits {len(g)} | short before any fill (n_sel < 64): {int((g.need0 > 0).sum())} need {int(g.need0.sum())} | A: short {int((g.short_a > 0).sum())} missing {int(g.short_a.sum())} | B: short {int((g.short_b > 0).sum())} missing {int(g.short_b.sum())} | CATs short with n_sel >= 64 but nothing: n/a")
