"""User TODO (RAW 466 item 6): how often is a beta strand split by a domain boundary? For every member whose domain is a proper part of its entry: whole-chain DSSP (pydssp, proline donor mask: the index recipe), strand runs (class 2) and the runs that are only PARTLY inside the domain. Reported per entry kind (cath, ted, synthetic) and per segment count, for strand runs of any length and of length >= 3 (descriptive sensitivity, not a pipeline threshold)."""
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from proteinfoundation.datasets.cat_unit_store import UnitStore, seg_positions
from proteinfoundation.utils.dssp_utils import compute_dssp_target

store = UnitStore(sys.argv[1])
m = store.members.merge(store.entries[["entry_id", "kind", "n_res"]], on="entry_id")
m["n_dom"] = [len(seg_positions(s)) for s in m.seg]
m["n_seg"] = m.seg.str.count(";") + 1
part = m[m.n_dom < m.n_res]
print(f"members {len(m)} | proper-part domains {len(part)} ({len(part) / len(m):.3f}) | entries involved {part.entry_id.nunique()} | by kind {part.kind.value_counts().to_dict()}", flush=True)
acc = defaultdict(lambda: np.zeros(6, np.int64))  # members, members with cut strand (any), (>=3), runs (any), cut runs (any), cut runs (>=3)
n_none = 0
for k, (eid, g) in enumerate(part.groupby("entry_id")):
    e = store.entry(eid)
    f, mk = torch.from_numpy(np.array(e["coords"])), torch.from_numpy(np.array(e["mask"]))
    aat = torch.from_numpy(np.array(e["aatype"])).long()
    d = compute_dssp_target(f[None], mk[:, 1][None], coord_mask=mk[None], coord_layout="atom37", donor_mask=(aat != 14)[None])
    if d is None:
        n_none += 1
        continue
    d = d[0].numpy()
    runs, i = [], 0
    while i < len(d):
        j = i
        while j < len(d) and d[j] == d[i]:
            j += 1
        if d[i] == 2:
            runs.append((i, j))
        i = j
    for r in g.itertuples():
        inside = np.zeros(len(d), bool)
        inside[seg_positions(r.seg)] = True
        cut = [(inside[a:b].any() and not inside[a:b].all(), b - a) for a, b in runs if inside[a:b].any() or not inside[a:b].all()]
        in_runs = [(a, b) for a, b in runs if inside[a:b].any()]
        c_any = sum(1 for a, b in in_runs if not inside[a:b].all())
        c_3 = sum(1 for a, b in in_runs if not inside[a:b].all() and b - a >= 3)
        key = (r.kind, "multi-segment" if r.n_seg > 1 else "single-segment")
        acc[key] += np.array([1, int(c_any > 0), int(c_3 > 0), len(in_runs), c_any, c_3])
    if k % 5000 == 0:
        print(k, "entries done", flush=True)
print("entries with no DSSP:", n_none)
for key, v in sorted(acc.items()):
    print(f"{key[0]:>9} {key[1]:>14}: members {v[0]:>7} | members with >=1 cut strand run: any-length {v[1]:>6} ({v[1] / v[0]:.4f}), >=3 residues {v[2]:>6} ({v[2] / v[0]:.4f}) | strand runs in domain {v[3]:>8}, cut {v[4]:>6} ({v[4] / max(v[3], 1):.4f}), cut and >=3 {v[5]:>6}")
