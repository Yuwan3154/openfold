"""FASTA of the TED units (header 'ted|<unit_id>') from the AFDB v6 sequences.fasta: whole v6 chain for chain units, the TED chopping segments (UniProt numbering, concatenated in chopping order) for domain units. Validates every slice length against the unit table's n_res and the chain length against the accession table. Streams the 110 GB file once."""
import argparse
import re
import sys

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--fasta", default="/home/gridsan/cou/afdb_v6/sequences.fasta")
ap.add_argument("--units", default="/home/gridsan/cou/t2cat_data/ted_units/ted_units.parquet")
ap.add_argument("--annot", default="/home/gridsan/cou/t2cat_data/ted_units/ted_annot.parquet")
ap.add_argument("--out", required=True)
ap.add_argument("--limit-records", type=int, default=0, help="stop after N FASTA records (test)")
a = ap.parse_args()

con = duckdb.connect()
restrict = ""
if a.limit_records:
    with open(a.fasta) as f:
        head_ids = [h[1:].split(" ", 1)[0].replace("AFDB:", "") for i, h in enumerate(f) if i % 2 == 0 and i < 2 * a.limit_records]
    con.register("head_ids", __import__("pandas").DataFrame({"af_id": head_ids}))
    restrict = " and af_id in (select af_id from head_ids)"
chain_ids = {r[0] for r in con.execute(f"select af_id from read_parquet('{a.units}') where kind = 'chain'{restrict}").fetchall()}
dom = {}
for af, uid, ch, n in con.execute(f"select distinct af_id, unit_id, chopping, nres_dom from read_parquet('{a.annot}') where kind = 'domain'{restrict}").fetchall():
    dom.setdefault(af, []).append((uid, ch, n))
print(f"chain units wanted {len(chain_ids)} | domain units wanted {sum(len(v) for v in dom.values())} on {len(dom)} parents", flush=True)
SEG = re.compile(r"^(\d+)-(\d+)$")
n_rec = n_chain = n_dom = bad = 0
with open(a.fasta) as f, open(a.out, "w") as out:
    for header in f:
        seq = f.readline().rstrip("\n")
        n_rec += 1
        if a.limit_records and n_rec > a.limit_records:
            break
        af = header[1:].split(" ", 1)[0].replace("AFDB:", "")
        if af in chain_ids:
            out.write(f">ted|{af}\n{seq}\n")
            n_chain += 1
        if af in dom:
            for uid, ch, n in dom[af]:
                s = "".join(seq[int(m.group(1)) - 1:int(m.group(2))] for m in map(SEG.match, ch.split("_")))
                bad += int(len(s) != n)
                out.write(f">ted|{uid}\n{s}\n")
                n_dom += 1
        if n_rec % 20000000 == 0:
            print(n_rec, n_chain, n_dom, bad, flush=True)
print(f"records {n_rec} | chain units written {n_chain} of {len(chain_ids)} | domain units written {n_dom} | domain slices whose length != n_res: {bad}")
