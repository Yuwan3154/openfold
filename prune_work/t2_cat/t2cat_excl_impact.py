"""Impact of excluding TED units whose UniProt accession is deleted (user RAW 478): per (CAT, split) clusters available, selected entries before / after the exclusion, shortfall to 64 and to the K=128 cap, and what a backfill from the remaining clusters could recover."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
con = duckdb.connect()
con.execute(f"set threads=16; set temp_directory='{D}/duck_tmp'; set memory_limit='150GB'; set preserve_insertion_order=false")
con.execute(f"""create table clu as select split_part(column0, '|', 1) as rep_src, split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{D}/mm_full/clu.tsv', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
con.execute(f"""create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0
  union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')""")
con.execute(f"create table sp as select * from read_parquet('{V}/unit_split.parquet') where split in ('train', 'val')")
con.execute("create table ncl as select a.cat, s.split, count(distinct c.rep) as clusters from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id join clu c on a.src = c.src and a.unit_id = c.unit_id group by 1, 2")
dele = pd.read_csv(f"{V}/deleted_accessions.txt", names=["acc"])
con.register("dele", dele)
con.execute(f"create table sel as select * from read_parquet('{V}/selected_k128.parquet')")
con.execute("create table tedsel as select s.*, t.af_id, split_part(t.af_id, '-', 2) as acc from sel s left join (select unit_id, af_id from read_csv('" + f"{V}/selected_k128_ted_units.tsv', delim='\t', header=true)) t on s.unit_id = t.unit_id")
con.execute("create table agg as select cat, split, count(*) as n_before, sum(case when src = 'ted' and acc in (select acc from dele) then 1 else 0 end) as n_deleted from tedsel group by 1, 2")
df = con.execute("select a.*, n.clusters from agg a join ncl n using (cat, split)").df()
df["n_after"] = df.n_before - df.n_deleted
df["room"] = df.clusters - df.n_before
df["backfill_possible"] = df[["n_deleted", "room"]].min(axis=1)
df.to_csv(f"{V}/excl_impact.tsv", sep="\t", index=False)
for sp, g in df.groupby("split"):
    print(f"{sp}: CAT-splits {len(g)} | selected entries {int(g.n_before.sum())} | deleted-accession entries {int(g.n_deleted.sum())} ({g.n_deleted.sum() / g.n_before.sum():.3f}) | CAT-splits with >=1 deleted {int((g.n_deleted > 0).sum())} | with n_after < 64: {int((g.n_after < 64).sum())} (was {int((g.n_before < 64).sum())}) | n_after == 0: {int((g.n_after == 0).sum())} | backfill possible (entries) {int(g.backfill_possible.sum())} | still lost without backfill {int(g.n_deleted.sum() - g.backfill_possible.sum())}")
    print("   n_after < 64 even with all backfill (clusters-limited):", int(((g.n_after + g.backfill_possible) < 64).sum()), "| entries missing to reach min(64, clusters):", int(((64 - (g.n_after + g.backfill_possible)).clip(lower=0)).sum()))
