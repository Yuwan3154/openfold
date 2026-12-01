"""Inputs of t2cat_pack_units.py: pack_units.tsv (selected K=128 entries store=1 + fill bases of the v1 and v2 fills store=0, with the split_v2 split, train/val only), pack_keep_pools.tsv (every (CAT, split) pool of split_v2 minus the dropped CAT-splits, user RAW 481/483) and dropped_final.tsv."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
con = duckdb.connect()
con.execute(f"set threads=8; set memory_limit='60GB'; set temp_directory='{D}/duck_tmp'")
dropped = pd.read_csv(f"{V}/dropped_cat_splits.tsv", sep="\t")
kept_back = {("1.10.3170", "val"), ("1.25.20", "val")}
dropped = dropped[[(c, s) not in kept_back for c, s in zip(dropped.cat, dropped.split)]]
dropped.to_csv(f"{V}/dropped_final.tsv", sep="\t", index=False)
cnt = pd.read_csv(f"{V}/cat_split_counts.tsv", sep="\t")
pools = pd.concat([cnt[cnt.n_train > 0][["cat"]].assign(split="train"), cnt[cnt.n_val > 0][["cat"]].assign(split="val")])
pools = pools[[(c, s) not in set(zip(dropped.cat, dropped.split)) for c, s in zip(pools.cat, pools.split)]]
pools.to_csv(f"{V}/pack_keep_pools.tsv", sep="\t", index=False)
sel = con.execute(f"select distinct src, unit_id from read_parquet('{V}/selected_v3.parquet')").df()
bases = pd.concat([pd.read_csv(f"{D}/fill_units.tsv", sep="\t", usecols=["src", "unit_id"]), pd.read_csv(f"{V}/fill_units_v2.tsv", sep="\t", usecols=["src", "unit_id"])]).drop_duplicates()
allu = pd.concat([sel.assign(store=1), bases.assign(store=0)]).drop_duplicates(["src", "unit_id"], keep="first")
con.register("allu", allu)
u = con.execute(f"select a.src, a.unit_id, s.split, a.store from allu a join read_parquet('{V}/unit_split.parquet') s on a.src = s.src and a.unit_id = s.unit_id where s.split in ('train', 'val')").df()
u.to_csv(f"{V}/pack_units.tsv", sep="\t", index=False)
print("dropped CAT-splits", len(dropped), "| pools kept", len(pools), "| selected units", len(sel), "| fill bases", len(bases), "| pack units", len(u), "| store=1:", int((u.store == 1).sum()), "store=0:", int((u.store == 0).sum()), "| by split", u.split.value_counts().to_dict(), "| by src", u.src.value_counts().to_dict())
print("units lost to the split_v2 status (blocked/test):", len(allu) - len(u))
