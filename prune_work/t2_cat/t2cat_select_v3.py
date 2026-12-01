"""Source-pool selection (user RAW 491/494: CATH 30 % / TED 70 % draw mixture). Per (CAT, split): CATH pool = one CATH entry per cluster that contains a CATH unit annotated with the CAT (the representative if it is CATH and carries the CAT, else the member with the smallest hash(unit_id || seed)), clusters ordered by hash(rep || seed), at most K; TED pool = the already fetched selection (selected_k128.parquet rows with src = ted, unchanged: their structures exist). Mixed clusters appear in both pools. Then an edge-case audit on the real tables."""
import argparse
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--seed", required=True)
a = ap.parse_args()
D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
con = duckdb.connect()
con.execute(f"set threads=16; set temp_directory='{D}/duck_tmp'; set memory_limit='150GB'; set preserve_insertion_order=false")
q = lambda s: con.execute(s).fetchone()[0]
con.execute(f"""create table clu as select split_part(column0, '|', 1) as rep_src, split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{D}/mm_full/clu.tsv', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
con.execute(f"""create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0
  union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')""")
con.execute(f"create table sp as select * from read_parquet('{V}/unit_split.parquet') where split in ('train', 'val')")
con.execute("""create table cand as select distinct a.cat, s.split, c.rep_src, c.rep, a.src, a.unit_id, (c.rep = a.unit_id and c.rep_src = a.src) as is_rep
  from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id join clu c on a.src = c.src and a.unit_id = c.unit_id""")
con.execute(f"""create table cath_pc as select * from (select *, row_number() over (partition by cat, split, rep order by (not is_rep), hash(unit_id || '{a.seed}')) as r from cand where src = 'cath') where r = 1""")
con.execute(f"""create table cath_sel as select cat, split, 'cath' as pool, rep, src, unit_id from (select *, row_number() over (partition by cat, split order by hash(rep || '{a.seed}')) as rk from cath_pc) where rk <= {a.k}""")
con.execute(f"create table ted_sel as select cat, split, 'ted' as pool, rep, src, unit_id from read_parquet('{V}/selected_k128.parquet') where src = 'ted'")
dropped = pd.read_csv(f"{V}/dropped_final.tsv", sep="\t")
con.register("dropped", dropped[["cat", "split"]])
con.execute("create table sel as select * from (select * from cath_sel union all select * from ted_sel) x where not exists (select 1 from dropped d where d.cat = x.cat and d.split = x.split)")
con.execute(f"copy sel to '{V}/selected_v3.parquet' (format parquet)")
print("selected v3 entries:", q("select count(*) from sel"), "| CATH", q("select count(*) from sel where pool = 'cath'"), "| TED", q("select count(*) from sel where pool = 'ted'"), "| distinct CATH units", q("select count(distinct unit_id) from sel where pool = 'cath'"), flush=True)

print("== AUDIT ==")
con.execute("create table clcount as select cat, split, count(distinct rep) as clusters, count(distinct case when src = 'cath' then rep end) as cath_clusters, count(distinct case when src = 'ted' then rep end) as ted_clusters from cand group by 1, 2")
con.execute("create table pc as select cat, split, sum(case when pool = 'cath' then 1 else 0 end) as n_cath, sum(case when pool = 'ted' then 1 else 0 end) as n_ted from sel group by 1, 2")
aud = con.execute("select c.*, coalesce(p.n_cath, 0) as n_cath, coalesce(p.n_ted, 0) as n_ted from clcount c left join pc p using (cat, split) where not exists (select 1 from dropped d where d.cat = c.cat and d.split = c.split)").df()
print("1. CAT-splits audited (dropped excluded):", len(aud))
print("2. CATH clusters available but CATH pool entries != min(K, cath_clusters):", int((aud.n_cath != aud.cath_clusters.clip(upper=a.k)).sum()))
lost = aud[(aud.ted_clusters > 0) & (aud.n_ted == 0)]
print("3. CAT-splits with TED clusters but an EMPTY TED pool (TED structures not fetched):", len(lost), "| of them with CATH pool:", int((lost.n_cath > 0).sum()), "| TED clusters in them (sum):", int(lost.ted_clusters.sum()))
print(lost.sort_values("ted_clusters", ascending=False).head(10).to_string(index=False))
short_ted = aud[(aud.ted_clusters > 0) & (aud.n_ted > 0) & (aud.n_ted < aud.ted_clusters.clip(upper=a.k))]
print("4. TED pool smaller than min(K, ted_clusters) (clusters whose old entry became CATH):", len(short_ted), "| entries missing in total:", int((short_ted.ted_clusters.clip(upper=a.k) - short_ted.n_ted).sum()))
print("5. entries with a unit in two pools of the same (CAT, split):", q("select count(*) from (select cat, split, unit_id from sel group by 1, 2, 3 having count(*) > 1)"))
print("6. CATH entries whose unit split != pool split:", q("select count(*) from sel s join sp on s.src = sp.src and s.unit_id = sp.unit_id where sp.split != s.split"))
print("7. pools with no entries at all (CAT-splits present in clusters):", int(((aud.n_cath + aud.n_ted) == 0).sum()))
for sp_, g in aud.groupby("split"):
    both = (g.n_cath > 0) & (g.n_ted > 0)
    only_c = (g.n_cath > 0) & (g.n_ted == 0)
    only_t = (g.n_cath == 0) & (g.n_ted > 0)
    share = (both.sum() * 0.3 + only_c.sum()) / (both.sum() + only_c.sum() + only_t.sum())
    print(f"8. {sp_}: CAT-splits {len(g)} | both {int(both.sum())} | CATH only {int(only_c.sum())} | TED only {int(only_t.sum())} | expected CATH share of draws {share:.4f}")
    print(f"   CATH entries per CAT-split (with any): quantiles 0/50/95/100 {g[g.n_cath > 0].n_cath.quantile([0, .5, .95, 1]).tolist()} | single CATH entry: {int((g.n_cath == 1).sum())} | TED entries per CAT-split median {g.n_ted.median()}")
aud.to_csv(f"{V}/select_v3_audit.tsv", sep="\t", index=False)
