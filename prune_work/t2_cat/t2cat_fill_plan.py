"""S5 fill plan: for every (CAT, split in train/val) with 0 < n < 64 real units, the base units, the expected pass probability of each (V100 pilot, by length bin) and the draws per base unit for round 1: d = ceil((64 - n) / sum_u p(L_u)), the same d for every base unit of the (CAT, split) (user: equal numbers from each existing entry, sized by the expected need). A unit that serves several (CAT, split) groups gets the largest d."""
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb
import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
P_BINS = [(0, 100, 0.481), (100, 200, 0.737), (200, 300, 0.728), (300, 400, 0.610), (400, 513, 0.301)]
con = duckdb.connect()
con.execute(f"set threads=16; set memory_limit='100GB'; set temp_directory='{D}/duck_tmp'")
cnt = con.execute(f"select * from read_csv('{D}/split/cat_split_counts.tsv', delim='\t', header=true)").df()
test = {x.strip() for x in open(f"{D}/strict_test_cats_regen.txt") if x.strip()}
groups = []
for split, col in (("train", "n_train"), ("val", "n_val")):
    g = cnt[(cnt[col] > 0) & (cnt[col] < 64) & ~cnt.cat.isin(test)][["cat", col]].rename(columns={col: "n"})
    g["split"] = split
    groups.append(g)
groups = pd.concat(groups, ignore_index=True)
con.register("groups", groups)
con.execute(f"""create table units_len as
  select 'ted' as src, unit_id, any_value(case when kind = 'chain' then parent_nres else nres_dom end) as n_res, any_value(kind) as kind, any_value(af_id) as af_id, any_value(chopping) as chopping from read_parquet('{D}/ted_units/ted_annot.parquet')
    where cat in (select cat from groups) group by unit_id
  union all
  select 'cath', unit_id, any_value(n_found), any_value(kind), null, null from (select a.unit_id, a.n_found, i.kind from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') a join read_csv('{D}/cath_units_index.tsv.gz', delim='\t', header=true, compression='gzip') i using (unit_id)
    where a.cat in (select cat from groups) and a.n_found > 0) group by unit_id""")
con.execute(f"""create table member as
  select g.cat, g.split, g.n, a.src, a.unit_id from groups g join (select 'ted' as src, unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet') where cat in (select cat from groups)
     union all select 'cath', unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0 and cat in (select cat from groups)) a on g.cat = a.cat
  join read_parquet('{D}/split/unit_split.parquet') s on s.src = a.src and s.unit_id = a.unit_id and s.split = g.split""")
m = con.execute("select m.cat, m.split, m.n, m.src, m.unit_id, u.n_res, u.kind, u.af_id, u.chopping from member m join units_len u on m.src = u.src and m.unit_id = u.unit_id").df()
m["p"] = np.select([(m.n_res > lo) & (m.n_res <= hi) if lo else (m.n_res <= hi) for lo, hi, _ in P_BINS], [p for *_, p in P_BINS])
g = m.groupby(["cat", "split"]).agg(n=("n", "first"), n_units=("unit_id", "nunique"), p_sum=("p", "sum")).reset_index()
g["d"] = np.ceil((64 - g.n) / g.p_sum).astype(int)
m = m.merge(g[["cat", "split", "d"]], on=["cat", "split"])
fu = m.groupby(["src", "unit_id", "split"]).agg(d=("d", "max"), n_res=("n_res", "first"), kind=("kind", "first"), af_id=("af_id", "first"), chopping=("chopping", "first"), cats=("cat", lambda x: ";".join(sorted(set(x))))).reset_index()
fu.to_csv(f"{D}/fill_units.tsv", sep="\t", index=False)
g.to_csv(f"{D}/fill_groups.tsv", sep="\t", index=False)
print(f"(CAT, split) groups needing a fill: train {int((g.split == 'train').sum())}, val {int((g.split == 'val').sum())} | need sum(64 - n): train {int((64 - g[g.split == 'train'].n).sum())}, val {int((64 - g[g.split == 'val'].n).sum())}")
print(f"groups whose base units (n_units) != n (should be equal): {int((g.n_units != g.n).sum())}")
print(f"base units: {len(fu)} (train {int((fu.split == 'train').sum())}, val {int((fu.split == 'val').sum())}; ted {int((fu.src == 'ted').sum())}, cath {int((fu.src == 'cath').sum())}) | round-1 draws {int(fu.d.sum())} (train {int(fu[fu.split == 'train'].d.sum())}, val {int(fu[fu.split == 'val'].d.sum())})")
print("d per unit quantiles 0/50/95/100:", fu.d.quantile([0, .5, .95, 1]).tolist(), "| groups with a single base unit:", int((g.n_units == 1).sum()), "| n_res quantiles 0/50/100:", fu.n_res.quantile([0, .5, 1]).tolist())
