"""Warm-cache cProfile of the real CAT loader: the same N random query members of each split are processed twice in ONE process (pass 1 = cold page cache, pass 2 = warm); per-component timing of both passes and a cProfile of pass 2 (cumulative time of the top functions) to find the hot spots that are not file-system latency."""
import argparse
import cProfile
import io
import os
import pstats
import time

import numpy as np
import pandas as pd

from proteinfoundation.datasets import cat_pair_data as cpd
from proteinfoundation.datasets.cat_pair_data import CATPairReferenceTransform, CATUnitDataset
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--n", type=int, required=True)
a = ap.parse_args()
usal = []
orig = cpd.usalign_pairs


def timed(*args, **kw):
    t = time.perf_counter()
    out = orig(*args, **kw)
    usal.append(time.perf_counter() - t)
    return out


cpd.usalign_pairs = timed
TR = dict(sse_types=[0, 1, 2], single_token_types=[0], element_types=[0, 1, 2], elem_features=True, max_topology_len=128, max_topology_he_len=96, sigma_frac=0.15, mutate_prob=0.3, type_mutate_prob=0.1, token_mask_prob=0.1, drop_prob=0.25, drop_ref_len_range=[14, 80], min_len=1)
ref = CATPairReferenceTransform(os.path.join(a.store, "cat_pair_index.pt"), usalign=os.environ["T2CAT_USALIGN"], seed=0, **TR)
chain = [("rotate", GlobalRotationTransform()), ("chainbreak", ChainBreakPerResidueTransform()), ("dssp", DSSPTargetTransform()), ("contactmap", ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01)), ("reference", ref)]
rng = np.random.default_rng(1)


def run(ds, idx):
    rows = []
    for i in idx:
        t0 = time.perf_counter()
        g = ds[int(i)]
        rec = dict(L=int(g.coords.shape[0]), read=time.perf_counter() - t0)
        for name, tr in chain:
            usal.clear()
            t = time.perf_counter()
            g = tr(g)
            rec[name] = time.perf_counter() - t
            if name == "reference":
                rec["usalign"] = sum(usal)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["total"] = df[["read", "rotate", "chainbreak", "dssp", "contactmap", "reference"]].sum(axis=1)
    return df


ms = lambda s: f"{1000 * s.median():6.1f}/{1000 * s.mean():6.1f}"
for split in ("train", "val"):
    ds = CATUnitDataset(a.store, split)
    idx = rng.choice(len(ds), a.n, replace=False)
    p1 = run(ds, idx)
    pr = cProfile.Profile()
    pr.enable()
    p2 = run(ds, idx)
    pr.disable()
    print(f"== {split} (median/mean ms): pass1 cold vs pass2 warm")
    for c in ("read", "reference", "usalign", "dssp", "rotate", "total"):
        print(f"   {c:>10}: cold {ms(p1[c])} | warm {ms(p2[c])}")
    print(f"   items/s per process: cold {1 / p1.total.mean():.2f} warm {1 / p2.total.mean():.2f}")
    s = io.StringIO()
    pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(28)
    print(s.getvalue()[:6500])
