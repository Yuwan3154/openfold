"""S1c of T2_CATTOPO_REGIME_PLAN.md: CATH v4.4.0 domain table (list + domain-boundaries, author numbering with insertion codes) and per-CAT counts. Read-only on the release files."""
import collections
import gzip
import os

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/cath_v4_4_0"
OUT = "/home/gridsan/cou/t2cat_data"

rows = []
for line in open(f"{D}/cath-domain-list-v4_4_0.txt"):
    if line.startswith("#"):
        continue
    t = line.split()
    assert len(t) == 12, line
    rows.append(dict(domain_id=t[0], C=t[1], A=t[2], T=t[3], H=t[4], S35=t[5], S60=t[6], S95=t[7], S100=t[8], S100cnt=t[9], length=int(t[10]), resolution=float(t[11])))
dom = pd.DataFrame(rows)
dom["chain5"] = dom.domain_id.str[:5]
dom["cat"] = dom.C + "." + dom.A + "." + dom["T"]
assert dom.domain_id.is_unique

in_list = set(dom.domain_id)
seg = {}
n_chain_lines = 0
n_frag_total = 0
for line in open(f"{D}/cath-domain-boundaries-v4_4_0.txt"):
    if line.startswith("#"):
        continue
    t = line.split()
    chain, nd, nf = t[0], int(t[1][1:]), int(t[2][1:])
    n_chain_lines += 1
    i = 3
    doms = []
    for _ in range(nd):
        ns = int(t[i])
        i += 1
        segs = []
        for _ in range(ns):
            c1, s, si, c2, e, ei = t[i:i + 6]
            i += 6
            segs.append(f"{c1}:{s}{'' if si == '-' else si}-{e}{'' if ei == '-' else ei}")
        doms.append(";".join(segs))
    for _ in range(nf):
        i += 7
    n_frag_total += nf
    assert i == len(t), (line, i, len(t))
    for k, sg in enumerate(doms, 1):
        cand = [chain + f"{k:02d}", chain + "00"]
        did = next((c for c in cand if c in in_list), cand[0])
        assert did not in seg, did
        seg[did] = sg
print(f"boundary chain lines {n_chain_lines} domains {len(seg)} fragments {n_frag_total}")
print(f"boundary ids in list {len(set(seg) & in_list)} not in list {len(set(seg) - in_list)} ; list ids without boundary {len(in_list - set(seg))}")
print("examples: boundary-not-in-list", sorted(set(seg) - in_list)[:5], "list-without-boundary", sorted(in_list - set(seg))[:5])
dom["segments"] = dom.domain_id.map(seg)
dom["nseg"] = dom.segments.str.count(";") + 1
dom.loc[dom.segments.isna(), "nseg"] = np.nan
dom["has_ins"] = dom.segments.fillna("").str.contains(r"\d[A-Za-z]")
os.makedirs(OUT, exist_ok=True)
dom.drop(columns=["has_ins"]).to_csv(f"{OUT}/cath_v440_domains.tsv.gz", sep="\t", index=False, compression="gzip")

print(f"domains {len(dom)} chains {dom.chain5.nunique()} CATs {dom.cat.nunique()} H-level groups {dom[['cat', 'H']].drop_duplicates().shape[0]}")
print("domain length quantiles 0/5/50/95/100:", np.percentile(dom.length, [0, 5, 50, 95, 100]).tolist(), "| length >= 512:", int((dom.length >= 512).sum()))
print("nseg distribution:", dom.nseg.value_counts(dropna=False).sort_index().head(8).to_dict())
print("domains with an insertion code in the boundaries:", int(dom.has_ins.sum()))
dc = dom.groupby("chain5").cat.nunique()
print("chains with >1 domain:", int((dom.groupby("chain5").size() > 1).sum()), "| chains whose domains span >1 CAT:", int((dc > 1).sum()))
cnt = dom.groupby("cat").size()
cnt512 = dom[dom.length < 512].groupby("cat").size().reindex(cnt.index, fill_value=0)
print("per-CAT domain counts quantiles 0/25/50/75/100:", np.percentile(cnt, [0, 25, 50, 75, 100]).tolist())
print("CATs with < 64 domains (all lengths):", int((cnt < 64).sum()), "| (length < 512):", int((cnt512 < 64).sum()), "| with 0 after the length cut:", int((cnt512 == 0).sum()), "of", len(cnt))
print("S100 reps (S100cnt == 1) per CAT < 64:", int((dom[dom.S100cnt == "1"].groupby("cat").size() < 64).sum()))
cnt512.rename("n_lt512").to_frame().assign(n_all=cnt).to_csv(f"{OUT}/cath_v440_cat_counts.tsv", sep="\t")
