"""How many 40 %-clusters per (CAT, split) contain a CATH unit annotated with that CAT (CATH availability for a 30 % CATH / 70 % TED draw mixture, user RAW 491)."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
V = f"{D}/split_v2"
con = duckdb.connect()
con.execute(f"set threads=16; set temp_directory='{D}/duck_tmp'; set memory_limit='150GB'; set preserve_insertion_order=false")
con.execute(f"""create table clu as select split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{D}/mm_full/clu.tsv', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
con.execute(f"""create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0
  union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')""")
con.execute(f"create table sp as select * from read_parquet('{V}/unit_split.parquet') where split in ('train', 'val')")
con.execute("""create table cc as select a.cat, s.split, c.rep, max(case when a.src = 'cath' then 1 else 0 end) as has_cath, max(case when a.src = 'ted' then 1 else 0 end) as has_ted
  from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id join clu c on a.src = c.src and a.unit_id = c.unit_id group by 1, 2, 3""")
df = con.execute("select cat, split, count(*) as clusters, sum(has_cath) as cath_clusters, sum(has_ted) as ted_clusters, sum(case when has_cath = 1 and has_ted = 0 then 1 else 0 end) as cath_only, sum(case when has_cath = 1 and has_ted = 1 then 1 else 0 end) as both from cc group by 1, 2").df()
df.to_csv(f"{V}/cath_availability.tsv", sep="\t", index=False)
for sp, g in df.groupby("split"):
    q = lambda s: [int(x) for x in s.quantile([0, .05, .25, .5, .75, .95, 1])]
    print(f"{sp}: CAT-splits {len(g)} | with >=1 CATH cluster {int((g.cath_clusters > 0).sum())} | with >=1 TED cluster {int((g.ted_clusters > 0).sum())} | CATH-only (no TED) {int(((g.cath_clusters > 0) & (g.ted_clusters == 0)).sum())} | TED-only (no CATH) {int(((g.cath_clusters == 0) & (g.ted_clusters > 0)).sum())}")
    print(f"   clusters per CAT-split quantiles 0/5/25/50/75/95/100: {q(g.clusters)} | CATH clusters per CAT-split (those with any): {q(g[g.cath_clusters > 0].cath_clusters)} | sum CATH clusters {int(g.cath_clusters.sum())} | clusters with both CATH and TED members {int(g.both.sum())} | CATH-only clusters {int(g.cath_only.sum())}")
    print(f"   CAT-splits with CATH clusters <= 1: {int(((g.cath_clusters > 0) & (g.cath_clusters <= 1)).sum())}, <= 4: {int(((g.cath_clusters > 0) & (g.cath_clusters <= 4)).sum())}, >= 38: {int((g.cath_clusters >= 38).sum())}, >= 128: {int((g.cath_clusters >= 128).sum())}")
