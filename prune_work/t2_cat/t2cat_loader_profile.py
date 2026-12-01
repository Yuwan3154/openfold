"""Per-component timing of the real CAT loader (one process, random query members of the real store): dataset read + contact-map unpack, each transform of the chain, and inside CATPairReferenceTransform the template pick, reference build and the online USalign call; per length bin, median / p95 / mean in ms. Answers: is USalign the rate limiter, and what does one worker deliver."""
import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from proteinfoundation.datasets import cat_pair_data as cpd
from proteinfoundation.datasets.cat_pair_data import CATPairReferenceTransform, CATUnitDataset
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--seed", type=int, required=True)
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
rng = np.random.default_rng(a.seed)
rows = []
for split in ("train", "val"):
    ds = CATUnitDataset(a.store, split)
    for i in rng.choice(len(ds), a.n, replace=False):
        t0 = time.perf_counter()
        g = ds[int(i)]
        t_read = time.perf_counter() - t0
        rec = dict(split=split, L=int(g.coords.shape[0]), read=t_read)
        for name, tr in chain:
            usal.clear()
            t = time.perf_counter()
            g = tr(g)
            rec[name] = time.perf_counter() - t
            if name == "reference":
                rec["usalign"] = sum(usal)
                rec["masked_ref"] = int(len(usal) == 0)
        rows.append(rec)
df = pd.DataFrame(rows)
df["total"] = df[["read", "rotate", "chainbreak", "dssp", "contactmap", "reference"]].sum(axis=1)
df["lbin"] = pd.cut(df.L, [0, 128, 256, 384, 512])
ms = lambda s: f"{1000 * s.median():7.1f}/{1000 * s.quantile(.95):7.1f}/{1000 * s.mean():7.1f}"
print("columns: median / p95 / mean in ms (one process, no other load)")
for sp, g in df.groupby("split"):
    print(f"== {sp}: items {len(g)} | masked-reference items {int(g.masked_ref.sum())} (no USalign call) | L median {int(g.L.median())}")
    for c in ("read", "rotate", "chainbreak", "dssp", "contactmap", "reference", "usalign", "total"):
        print(f"   {c:>10}: {ms(g[c])}")
    nm = g[g.masked_ref == 0]
    print(f"   with USalign (n={len(nm)}): usalign share of total {nm.usalign.sum() / nm.total.sum():.3f} | total {ms(nm.total)} | mean items/s per process {1 / g.total.mean():.2f}")
    for b, h in nm.groupby("lbin", observed=True):
        print(f"      L {str(b):>11} n={len(h):3d}: usalign {ms(h.usalign)} | total {ms(h.total)}")
