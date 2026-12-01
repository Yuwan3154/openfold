"""S1d-0: status values of the AFDB v4->v6 diffs.ndjson.gz (read-only counts)."""
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

con = duckdb.connect()
r = con.execute("select status, count(*) from read_json_auto('/home/gridsan/cou/afdb_v6/diffs.ndjson.gz', format='newline_delimited') group by 1 order by 2 desc").fetchall()
print(r)
print(con.execute("select * from read_json_auto('/home/gridsan/cou/afdb_v6/diffs.ndjson.gz', format='newline_delimited') where status != 'ADDED' limit 6").fetchall())
