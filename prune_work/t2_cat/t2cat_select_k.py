"""Per-CAT-split representative cap (user RAW 459: K = 128): for every (CAT, split) in train / val keep at most K clusters (seeded-hash order of the cluster representative id, seed 42 = the split seed) and, per kept cluster, ONE entry: the representative if it carries the CAT, else the member with the smallest hash(unit_id || seed) that does. Writes selected_k<K>.parquet (cat, split, src, unit_id, rep) and the TED units still needing a structure."""
import argparse
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, required=True)
ap.add_argument("--seed", required=True)
ap.add_argument("--split-dir", required=True, help="dir with unit_split.parquet")
ap.add_argument("--clu", default="/home/gridsan/cou/t2cat_data/mm_full/clu.tsv")
ap.add_argument("--out", required=True)
ap.add_argument("--mem-gb", type=int, required=True)
ap.add_argument("--threads", type=int, default=16)
a = ap.parse_args()
D = "/home/gridsan/cou/t2cat_data"

con = duckdb.connect()
con.execute(f"set threads={a.threads}; set temp_directory='{D}/duck_tmp'; set memory_limit='{a.mem_gb}GB'; set preserve_insertion_order=false")
q = lambda s: con.execute(s).fetchone()[0]
con.execute(f"""create table clu as select split_part(column0, '|', 1) as rep_src, split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{a.clu}', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
con.execute(f"""create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0
  union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')""")
con.execute(f"create table sp as select * from read_parquet('{a.split_dir}/unit_split.parquet') where split in ('train', 'val')")
con.execute("""create table cand as select distinct a.cat, s.split, c.rep_src, c.rep, a.src, a.unit_id, (c.rep = a.unit_id and c.rep_src = a.src) as is_rep
  from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id join clu c on a.src = c.src and a.unit_id = c.unit_id""")
con.execute(f"""create table per_cluster as select * from (select *, row_number() over (partition by cat, split, rep order by (not is_rep), hash(unit_id || '{a.seed}')) as r from cand) where r = 1""")
con.execute(f"""create table sel as select cat, split, rep, src, unit_id from (select *, row_number() over (partition by cat, split order by hash(rep || '{a.seed}')) as rk from per_cluster) where rk <= {a.k}""")
con.execute(f"copy sel to '{a.out}/selected_k{a.k}.parquet' (format parquet)")
print("selected entries:", q("select count(*) from sel"), "| distinct units:", q("select count(*) from (select distinct src, unit_id from sel)"), flush=True)
print(con.execute("select split, src, count(*) as entries, count(distinct unit_id) as units from sel group by 1, 2 order by 1, 2").df().to_string())
print(con.execute("select split, count(*) as cat_splits, sum(case when n < 64 then 1 else 0 end) as short_lt64, sum(case when n < 64 then 64 - n else 0 end) as fill_need from (select cat, split, count(*) as n from sel group by 1, 2) group by 1 order by 1").df().to_string())
con.execute(f"""create table need as select distinct s.src, s.unit_id from sel s where s.src = 'ted'""")
con.execute(f"""copy (select t.unit_id, t.af_id, t.kind, coalesce(a.chopping, '') as chopping, t.n_res from need n join read_parquet('{D}/ted_units/ted_units.parquet') t on t.unit_id = n.unit_id
  left join (select unit_id, any_value(chopping) as chopping from read_parquet('{D}/ted_units/ted_annot.parquet') group by 1) a on a.unit_id = t.unit_id) to '{a.out}/selected_k{a.k}_ted_units.tsv' (delimiter '\t', header)""")
print("TED units to extract:", q("select count(*) from need"), "| distinct AFDB entries:", q("select count(distinct t.af_id) from need n join read_parquet('/home/gridsan/cou/t2cat_data/ted_units/ted_units.parquet') t on t.unit_id = n.unit_id"))
