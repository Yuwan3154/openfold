"""Audit of the packed CAT store against the draw rule (user RAW 494): per split the realised source structure of the query members per CAT, pool sizes, CAT-splits whose queries have no partner, partner types."""
import sys

import numpy as np
import pandas as pd

S = sys.argv[1]
e = pd.read_csv(f"{S}/entries.tsv", sep="\t", dtype={"entry_id": str, "src_unit": str})
m = pd.read_csv(f"{S}/members.tsv", sep="\t", dtype={"member_id": str, "entry_id": str, "cat": str})
m["kind"] = m.entry_id.map(e.set_index("entry_id").kind)
print("entries", len(e), e.kind.value_counts().to_dict(), "| members", len(m), m.role.value_counts().to_dict())
assert m.entry_id.isin(e.entry_id).all() and m.member_id.is_unique and e.entry_id.is_unique
assert set(m[m.role == "query"].kind) <= {"cath", "ted"} and set(m[m.role == "template"].kind) <= {"synthetic"}, "roles/kinds inconsistent"
print("template members are all synthetic and query members all real: OK")
for sp, g in m.groupby("split"):
    pools = g.groupby("cat").agg(entries=("entry_id", "nunique"), q=("role", lambda s: int((s == "query").sum())), n_cath=("kind", lambda s: int((s == "cath").sum())), n_ted=("kind", lambda s: int((s == "ted").sum())), n_syn=("kind", lambda s: int((s == "synthetic").sum())))
    both = (pools.n_cath > 0) & (pools.n_ted > 0)
    oc = (pools.n_cath > 0) & (pools.n_ted == 0)
    ot = (pools.n_cath == 0) & (pools.n_ted > 0)
    noq = pools.q == 0
    share = (both.sum() * 0.3 + oc.sum()) / (both.sum() + oc.sum() + ot.sum())
    print(f"== {sp}: CAT-splits {len(pools)} | both sources {int(both.sum())} | CATH only {int(oc.sum())} | TED only {int(ot.sum())} | no query member {int(noq.sum())} | expected CATH share of draws {share:.4f}")
    print(f"   entries per pool quantiles 0/5/50/95/100 {pools.entries.quantile([0, .05, .5, .95, 1]).tolist()} | pools < 64 entries: {int((pools.entries < 64).sum())} {pools[pools.entries < 64].index.tolist()[:6]} | pools with 1 entry: {int((pools.entries < 2).sum())}")
    print(f"   query members per pool quantiles 0/50/95/100 {pools.q.quantile([0, .5, .95, 1]).tolist()} | pools with exactly 1 query member (draw always the same): {int((pools.q == 1).sum())} | synthetic entries per pool median {pools.n_syn.median()} max {int(pools.n_syn.max())}")
    ne = g.groupby("cat").entry_id.nunique()
    qm = g[g.role == "query"]
    drop = int((qm.cat.map(ne) < 2).sum())
    print(f"   query members dropped for lack of a partner entry: {drop}")
    own = g.groupby("cat").apply(lambda x: int(((x.role == "query").sum() > 0) and (x[x.role == "template"].shape[0] == 0 and x.entry_id.nunique() == 1)))
    print(f"   pools whose only entry is a single real entry (no partner): {int(own.sum())}")
