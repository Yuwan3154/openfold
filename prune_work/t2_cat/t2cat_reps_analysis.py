"""Representative-only counting: per (CAT, split) the number of distinct 40 % clusters (representatives) with >= 1 unit in that split, the shortfall to 64 under representative-only counting, and the overlap of TED units / clusters with Proteina's already-downloaded AFDB sets (d_FS_index.txt v4 list, d_FS_index_v6.txt v6 list)."""
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
con = duckdb.connect()
con.execute(f"set threads=16; set memory_limit='150GB'; set temp_directory='{D}/duck_tmp'; set preserve_insertion_order=false")
q = lambda s: con.execute(s).fetchall()
con.execute(f"""create table clu as select split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{D}/mm_full/clu.tsv', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
con.execute(f"create table sp as select s.src, s.unit_id, s.split, c.rep from read_parquet('{D}/split/unit_split.parquet') s join clu c using (src, unit_id) where s.split in ('train', 'val')")
con.execute(f"""create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0
  union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')""")
con.execute("create table cs as select a.cat, s.split, count(distinct s.rep) as n_reps, count(distinct s.src || s.unit_id) as n_units from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id group by a.cat, s.split")
con.execute(f"copy cs to '{D}/cat_split_reps.tsv' (delimiter '\t', header)")
for sp in ("train", "val"):
    print(sp, "| CATs:", q(f"select count(*) from cs where split = '{sp}'")[0][0], "| clusters (reps) overall:", q(f"select count(distinct rep) from sp where split = '{sp}'")[0][0], "| units:", q(f"select count(*) from sp where split = '{sp}'")[0][0])
    print("   reps per CAT quantiles 0/5/25/50/75/100:", q(f"select quantile_cont(n_reps, [0, .05, .25, .5, .75, 1]) from cs where split = '{sp}'")[0][0])
    print("   CATs with < 64 reps:", q(f"select count(*) from cs where split = '{sp}' and n_reps < 64")[0][0], "(with < 64 UNITS:", q(f"select count(*) from cs where split = '{sp}' and n_units < 64")[0][0], ") | fill need under rep-only counting:", q(f"select coalesce(sum(64 - n_reps), 0) from cs where split = '{sp}' and n_reps < 64")[0][0], "(unit counting:", q(f"select coalesce(sum(64 - n_units), 0) from cs where split = '{sp}' and n_units < 64")[0][0], ")")
con.execute(f"create table dfs4 as select regexp_replace(column0, '-model_v[0-9]+$', '') as af_id from read_csv('{D}/d_FS_index.txt', header=false, columns={{'column0': 'VARCHAR'}})")
con.execute(f"create table dfs6 as select regexp_replace(column0, '-model_v[0-9]+$', '') as af_id from read_csv('{D}/d_FS_index_v6.txt', header=false, columns={{'column0': 'VARCHAR'}})")
print("d_FS ids: v4 list", q("select count(*) from dfs4")[0][0], "| v6 list", q("select count(*) from dfs6")[0][0])
con.execute(f"create table tu as select unit_id, any_value(af_id) as af_id, any_value(kind) as kind from read_parquet('{D}/ted_units/ted_annot.parquet') group by unit_id")
for nm in ("dfs4", "dfs6"):
    print(nm, "overlap: TED chain units whose AFDB id is in the list:", q(f"select count(*) from tu where kind = 'chain' and af_id in (select af_id from {nm})")[0][0], "| TED domain units whose parent is in the list:", q(f"select count(*) from tu where kind = 'domain' and af_id in (select af_id from {nm})")[0][0])
    con.execute(f"create or replace table sp_d as select s.split, s.rep, (u.af_id in (select af_id from {nm})) as in_dfs from sp s join tu u on s.src = 'ted' and s.unit_id = u.unit_id")
    print("   split / clusters with >= 1 TED unit in the list:", q("select split, count(distinct rep) filter (where in_dfs) from sp_d group by split order by split"))
