"""S1d of T2_CATTOPO_REGIME_PLAN.md: TED entry units on SuperCloud with duckdb. Filters (user-decided): consensus high|medium (the summary holds only those), mean pLDDT >= 80, CAT assigned, domain nres < 512, AFDB entry present in v6 (accession_ids.csv) and not REMOVED/CHANGED vs v4 (diffs.ndjson.gz). Unit (ProteinEBM rule, cutoff 512): the whole parent chain if its length < 512, else the domain. Writes <out>/ted_units.parquet, ted_annot.parquet, ted_cat_counts.tsv and prints stage counts."""
import argparse
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--summary", default="/home/gridsan/cou/ted/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz")
ap.add_argument("--seg", default="/home/gridsan/cou/ted/ted_214m_per_chain_segmentation.tsv.gz")
ap.add_argument("--acc", default="/home/gridsan/cou/afdb_v6/accession_ids.csv")
ap.add_argument("--diffs", default="/home/gridsan/cou/afdb_v6/diffs.ndjson.gz")
ap.add_argument("--changed-statuses", required=True, help="comma-separated diffs status values meaning the v4 sequence is not the v6 sequence (S1d-0 counts: REMOVED, CHANGED)")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0, help="first N summary rows only (test)")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--mem-gb", type=int, required=True)
ap.add_argument("--tmp", default="/home/gridsan/cou/t2cat_data/duck_tmp")
a = ap.parse_args()

con = duckdb.connect()
con.execute(f"set threads={a.threads}; set temp_directory='{a.tmp}'; set memory_limit='{a.mem_gb}GB'; set preserve_insertion_order=false")
q = lambda s: con.execute(s).fetchone()[0]
cols = {f"c{i}": "VARCHAR" for i in range(21)}
cols.update(c0="VARCHAR", c2="VARCHAR", c3="VARCHAR", c4="BIGINT", c6="DOUBLE", c13="VARCHAR")
cols_sql = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
lim = f"limit {a.limit}" if a.limit else ""
con.execute(f"""create table ted0 as select c0 as ted_id, regexp_extract(c0, '^(AF-.+-F1)', 1) as af_id, c2 as consensus, c3 as chopping, c4 as nres_dom, c6 as plddt,
  split_part(c13, '.', 1) || '.' || split_part(c13, '.', 2) || '.' || split_part(c13, '.', 3) as cat
  from (select * from read_csv('{a.summary}', delim='\t', header=false, quote='', columns={{{cols_sql}}}) {lim})
  where c13 != '-' and c6 >= 80 and c4 < 512""")
print("rows with CAT assigned, mean pLDDT >= 80 and domain nres < 512:", q("select count(*) from ted0"), flush=True)
changed = ",".join(f"'{s}'" for s in a.changed_statuses.split(","))
con.execute(f"create table chg as select json_extract_string(json, '$.id') as id from read_ndjson_objects('{a.diffs}') where json_extract_string(json, '$.status') in ({changed})")
con.execute(f"create table acc as select column3 as af_id, column2 as v6len from read_csv('{a.acc}', delim=',', header=false, strict_mode=false, parallel=false, columns={{'column0':'VARCHAR','column1':'BIGINT','column2':'BIGINT','column3':'VARCHAR','column4':'VARCHAR'}})")
con.execute(f"create table seg as select regexp_extract(c0, '^(AF-.+-F1)', 1) as af_id, c2::BIGINT as nres from read_csv('{a.seg}', delim='\t', header=false, quote='', columns={{'c0':'VARCHAR','c1':'VARCHAR','c2':'VARCHAR','c3':'VARCHAR','c4':'VARCHAR','c5':'VARCHAR','c6':'VARCHAR','c7':'VARCHAR','c8':'VARCHAR','c9':'VARCHAR'}})")
print("accession rows", q("select count(*) from acc"), "| changed/removed ids", q("select count(*) from chg"), "| segmentation rows", q("select count(*) from seg"), flush=True)
con.execute("create table ted3 as select t.*, s.nres as parent_nres, c.v6len from ted0 t join acc c using (af_id) join seg s using (af_id) where t.af_id not in (select id from chg)")
print("+ present in v6, not REMOVED/CHANGED, with a per-chain segmentation row:", q("select count(*) from ted3"), flush=True)
con.execute("drop table ted0")
print("parent nres != v6 length (should be 0 for unchanged entries):", q("select count(*) from ted3 where parent_nres != v6len"))
con.execute("""create table annot as select case when parent_nres < 512 then af_id else ted_id end as unit_id, af_id, ted_id, cat, chopping, nres_dom, plddt, consensus, parent_nres,
  case when parent_nres < 512 then 'chain' else 'domain' end as kind from ted3 where parent_nres = v6len""")
con.execute("drop table ted3")
con.execute("create table units as select unit_id, any_value(af_id) as af_id, any_value(kind) as kind, any_value(case when kind = 'chain' then parent_nres else nres_dom end) as n_res, count(*) as n_annot, count(distinct cat) as n_cat from annot group by unit_id")
print("units", q("select count(*) from units"), "| chain units", q("select count(*) from units where kind = 'chain'"), "| domain units (parent >= 512)", q("select count(*) from units where kind = 'domain'"))
print("annotations", q("select count(*) from annot"), "| units with > 1 CAT:", q("select count(*) from units where n_cat > 1"), flush=True)
con.execute(f"copy units to '{a.out}/ted_units.parquet' (format parquet)")
con.execute(f"copy annot to '{a.out}/ted_annot.parquet' (format parquet)")
con.execute("create table catcnt as select cat, count(distinct unit_id) as n_units from annot group by cat")
print("CATs", q("select count(*) from catcnt"), "| CATs with < 64 units:", q("select count(*) from catcnt where n_units < 64"), "| < 1000:", q("select count(*) from catcnt where n_units < 1000"))
print("n_units quantiles 0/25/50/75/100:", con.execute("select quantile_cont(n_units, [0, 0.25, 0.5, 0.75, 1]) from catcnt").fetchone()[0])
con.execute(f"copy catcnt to '{a.out}/ted_cat_counts.tsv' (delimiter '\t', header)")
