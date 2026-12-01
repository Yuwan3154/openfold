"""S0 of T2_CATTOPO_REGIME_PLAN.md: read-only inventory of the CATH list and the TED domain summary (counts and header peek only)."""
import collections
import gzip
import itertools

H = "/orcd/scratch/orcd/011/chenxiou/proteina_hot_data"
TED = f"{H}/d_FS/ted_365m.domain_summary.cath.globularity.taxid.tsv"
CATH = f"{H}/cathdata/cath-b-newest-all.gz"
N_HEAD = 5
N_SAMPLE = 200000

rel, cat3, n_dom, n_chain = collections.Counter(), collections.Counter(), 0, set()
with gzip.open(CATH, "rt") as f:
    for line in f:
        dom, release, code, span = line.split()
        rel[release] += 1
        cat3[".".join(code.split(".")[:3])] += 1
        n_dom += 1
        n_chain.add(dom[:5])
print(f"CATH domains {n_dom} chains {len(n_chain)} CATs {len(cat3)}")
print("CATH release strings", dict(rel))
sizes = collections.Counter(min(v, 64) for v in cat3.values())
print("CATH domains-per-CAT (capped at 64) histogram: CATs with <64 domains", sum(v for k, v in sizes.items() if k < 64), "of", len(cat3))

with open(TED) as f:
    head = list(itertools.islice(f, N_HEAD))
for i, line in enumerate(head):
    cols = line.rstrip("\n").split("\t")
    print(f"TED line {i}: {len(cols)} cols")
    for j, c in enumerate(cols):
        print(f"  [{j}] {c[:100]}")
with open(TED) as f:
    sample = [l.rstrip("\n").split("\t") for l in itertools.islice(f, N_SAMPLE)]
ncols = collections.Counter(len(r) for r in sample)
print("TED head-sample", len(sample), "rows; column counts", dict(ncols))
for j in range(max(ncols)):
    vals = collections.Counter(r[j] for r in sample if len(r) > j)
    print(f"col {j}: {len(vals)} distinct; top {vals.most_common(4)}"[:300])
