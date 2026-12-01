"""S4 of T2_CATTOPO_REGIME_PLAN.md: train / validation / test assignment of the units. Rules (user + ProteinEBM + tri config): (1) test = every unit annotated with one of the held-out CATs (regenerated ProteinEBM strict set); (2) a unit whose PARENT chain carries a held-out-CAT domain is blocked (ProteinEBM generate_structure_split rule: the domain and its whole parent chain) and is neither train nor val; (3) per remaining CAT with >= 2 clusters, ceil(val_frac * n_clusters) clusters (ordered by a seeded hash of the cluster representative id: deterministic) are validation clusters; every unit of a validation cluster is validation for all its CATs; CATs with one cluster get no validation cluster; (4) the rest is train. Added 10-22 (user RAW 450/451/459): (5) units whose sequence hits a blocking target (ProteinEBM id2 > 0.4 rule, t2cat_block_apply.py) are blocked; (6) CATH units that carry a domain of a validation-decoy C.A.T.H group are blocked (ProteinEBM CATH-side exclusion)."""
import argparse
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--clu", required=True)
ap.add_argument("--ted-annot", default="/home/gridsan/cou/t2cat_data/ted_units/ted_annot.parquet")
ap.add_argument("--cath-ann", default="/home/gridsan/cou/t2cat_data/cath_unit_annotations.tsv.gz")
ap.add_argument("--test-cats", default="/home/gridsan/cou/t2cat_data/strict_test_cats_regen.txt")
ap.add_argument("--block-units", required=True, help="TSV src<TAB>unit_id of units blocked by sequence identity")
ap.add_argument("--val-h", required=True, help="validation-decoy C.A.T.H groups, one per line")
ap.add_argument("--val-frac", type=float, required=True, help="tri config split 0.98 / 0.019 / 0.001 -> 0.019")
ap.add_argument("--seed", type=int, required=True, help="tri config split seed (42)")
ap.add_argument("--only-present", action="store_true", help="restrict the annotations to the units present in --clu (test runs)")
ap.add_argument("--out", required=True)
ap.add_argument("--mem-gb", type=int, required=True)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--tmp", default="/home/gridsan/cou/t2cat_data/duck_tmp")
a = ap.parse_args()

con = duckdb.connect()
con.execute(f"set threads={a.threads}; set temp_directory='{a.tmp}'; set memory_limit='{a.mem_gb}GB'; set preserve_insertion_order=false")
q = lambda s: con.execute(s).fetchone()[0]
con.execute(f"""create table clu as select split_part(column0, '|', 1) as rep_src, split_part(column0, '|', 2) as rep, split_part(column1, '|', 1) as src, split_part(column1, '|', 2) as unit_id
  from read_csv('{a.clu}', delim='\t', header=false, quote='', columns={{'column0': 'VARCHAR', 'column1': 'VARCHAR'}})""")
print("cluster table rows (units):", q("select count(*) from clu"), "| clusters:", q("select count(distinct rep) from clu"), flush=True)
con.execute(f"""create table ann as
  select 'cath' as src, unit_id, cat, substr(unit_id, 1, 5) as parent, cat || '.' || cast(H as varchar) as cath_h from read_csv('{a.cath_ann}', delim='\t', header=true, compression='gzip') where n_found > 0
  union all
  select 'ted' as src, unit_id, cat, af_id as parent, cast(null as varchar) as cath_h from read_parquet('{a.ted_annot}')""")
if a.only_present:
    con.execute("create table ann2 as select a.* from ann a semi join clu c on a.src = c.src and a.unit_id = c.unit_id")
    con.execute("drop table ann")
    con.execute("alter table ann2 rename to ann")
print("annotations:", q("select count(*) from ann"), flush=True)
test = [x.strip() for x in open(a.test_cats) if x.strip()]
con.register("testcats", __import__("pandas").DataFrame({"cat": test}))
con.execute("create table test_units as select distinct src, unit_id from ann where cat in (select cat from testcats)")
con.register("valh", __import__("pandas").DataFrame({"cath_h": [x.strip() for x in open(a.val_h) if x.strip()]}))
con.execute(f"""create table seq_blocked as select src, unit_id from read_csv('{a.block_units}', delim='\t', header=true, columns={{'src': 'VARCHAR', 'unit_id': 'VARCHAR'}})""")
con.execute("create table h_blocked as select distinct src, unit_id from ann where cath_h in (select cath_h from valh)")
con.execute("create table blocked_parents as select distinct src, parent from ann where cat in (select cat from testcats)")
con.execute("""create table status as select distinct a.src, a.unit_id, case when t.unit_id is not null then 'test' when b.parent is not null or sb.unit_id is not null or hb.unit_id is not null then 'blocked' else 'free' end as status
  from ann a left join test_units t on a.src = t.src and a.unit_id = t.unit_id left join blocked_parents b on a.src = b.src and a.parent = b.parent
  left join seq_blocked sb on a.src = sb.src and a.unit_id = sb.unit_id left join h_blocked hb on a.src = hb.src and a.unit_id = hb.unit_id""")
print("blocked by sequence:", q("select count(*) from seq_blocked"), "| blocked by validation-decoy H (units):", q("select count(*) from h_blocked"), flush=True)
print("units by status:", con.execute("select status, count(*) from status group by 1 order by 1").fetchall(), flush=True)
con.execute("create table free as select s.src, s.unit_id, c.rep from status s join clu c on s.src = c.src and s.unit_id = c.unit_id where s.status = 'free'")
con.execute("create table catcl as select distinct a.cat, f.rep from ann a join free f on a.src = f.src and a.unit_id = f.unit_id")
con.execute(f"""create table valsel as select cat, rep from (select cat, rep, row_number() over (partition by cat order by hash(rep || '{a.seed}')) as rk, count(*) over (partition by cat) as n from catcl)
  where n >= 2 and rk <= ceil({a.val_frac} * n)""")
con.execute("create table valcl as select distinct rep from valsel")
print("CATs with >= 2 clusters:", q("select count(*) from (select cat from catcl group by cat having count(*) >= 2)"), "| CATs with 1 cluster (no validation cluster):", q("select count(*) from (select cat from catcl group by cat having count(*) = 1)"), "| validation clusters:", q("select count(*) from valcl"), flush=True)
con.execute("create table split as select src, unit_id, 'test' as split from status where status = 'test' union all select src, unit_id, 'blocked' from status where status = 'blocked' union all select f.src, f.unit_id, case when v.rep is not null then 'val' else 'train' end from free f left join valcl v on f.rep = v.rep")
con.execute(f"copy split to '{a.out}/unit_split.parquet' (format parquet)")
print("units by split:", con.execute("select split, count(*) from split group by 1 order by 1").fetchall())
con.execute("""create table catcnt as select a.cat, count(distinct case when s.split = 'train' then a.src || a.unit_id end) as n_train, count(distinct case when s.split = 'val' then a.src || a.unit_id end) as n_val,
  count(distinct case when s.split = 'test' then a.src || a.unit_id end) as n_test from ann a join split s on a.src = s.src and a.unit_id = s.unit_id group by a.cat""")
con.execute(f"copy catcnt to '{a.out}/cat_split_counts.tsv' (delimiter '\t', header)")
print("CATs:", q("select count(*) from catcnt"), "| with train units < 64:", q("select count(*) from catcnt where n_train > 0 and n_train < 64"), "| CATs with val units:", q("select count(*) from catcnt where n_val > 0"), "| with val units < 64:", q("select count(*) from catcnt where n_val > 0 and n_val < 64"), "| test CATs:", q("select count(*) from catcnt where n_test > 0"))
print("fill needed (train): sum(64 - n_train) over CATs with 0 < n_train < 64 =", q("select coalesce(sum(64 - n_train), 0) from catcnt where n_train > 0 and n_train < 64"), "| (val):", q("select coalesce(sum(64 - n_val), 0) from catcnt where n_val > 0 and n_val < 64"))
