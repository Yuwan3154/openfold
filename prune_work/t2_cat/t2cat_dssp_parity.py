"""S9 (user TODO): pydssp parity between the SuperCloud overlay (used to build the index rows) and the Engaging training environment (the pydssp the T8 model trained with): the same first N store entries (stride) -> compute_dssp_target (atom37, proline donor mask: the index recipe) -> classes saved; compared pairwise by compare mode."""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--store")
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--out")
ap.add_argument("--compare", nargs=2)
a = ap.parse_args()
if a.compare:
    x, y = (np.load(p, allow_pickle=True) for p in a.compare)
    assert list(x["ids"]) == list(y["ids"]), "different entry sets"
    n_res = n_diff = n_ent_diff = 0
    for i in range(len(x["ids"])):
        d, e = x[f"d{i}"], y[f"d{i}"]
        assert d.shape == e.shape
        n_res += d.size
        k = int((d != e).sum())
        n_diff += k
        n_ent_diff += int(k > 0)
    print(f"entries {len(x['ids'])} | residues {n_res} | residues with a different DSSP class {n_diff} ({n_diff / n_res:.6f}) | entries with any difference {n_ent_diff}")
else:
    from proteinfoundation.datasets.cat_unit_store import UnitStore
    from proteinfoundation.utils.dssp_utils import compute_dssp_target

    st = UnitStore(a.store)
    ent = st.entries.iloc[:: max(1, len(st.entries) // a.n)].head(a.n)
    out = {"ids": np.array(ent.entry_id.tolist())}
    for i, eid in enumerate(ent.entry_id):
        e = st.entry(eid)
        f, m = torch.from_numpy(np.array(e["coords"])), torch.from_numpy(np.array(e["mask"]))
        aat = torch.from_numpy(np.array(e["aatype"])).long()
        d = compute_dssp_target(f[None], m[:, 1][None], coord_mask=m[None], coord_layout="atom37", donor_mask=(aat != 14)[None])
        out[f"d{i}"] = d[0].numpy()
    np.savez(a.out, **out)
    print("saved", len(ent), "entries to", a.out)
