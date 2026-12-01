"""Loader optimisation experiments on the real store (one process, 200 random train queries, WARM timing): V0 current (index memory-mapped, python CA-PDB writer); V1 index fully in RAM (torch.load mmap=False); V2 = V1 + vectorised CA-PDB writer. Also times a sequential read of the store (page-cache priming)."""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
import torch

from proteinfoundation.datasets import cat_pair_data as cpd
from proteinfoundation.datasets.cat_pair_data import CATPairReferenceTransform, CATUnitDataset
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--n", type=int, required=True)
a = ap.parse_args()
TR = dict(sse_types=[0, 1, 2], single_token_types=[0], element_types=[0, 1, 2], elem_features=True, max_topology_len=128, max_topology_he_len=96, sigma_frac=0.15, mutate_prob=0.3, type_mutate_prob=0.1, token_mask_prob=0.1, drop_prob=0.25, drop_ref_len_range=[14, 80], min_len=1)
orig_load, orig_write = torch.load, cpd.write_ca_pdb


def write_fast(ca_xyz, present, path):
    keep = np.flatnonzero(present)
    xyz = ca_xyz[keep].tolist()
    lines = ["ATOM  %5d  CA  GLY A%4d    %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (k, k, x, y, z) for k, (x, y, z) in enumerate(xyz, 1)]
    with open(path, "w") as fh:
        fh.write("".join(lines))
        fh.write("TER\nEND\n")
    return keep.tolist()


# the fast writer must produce byte-identical files
rng0 = np.random.default_rng(0)
ca, pres = rng0.normal(size=(137, 3)).astype(np.float32) * 20, rng0.random(137) > 0.1
orig_write(ca, pres, "/dev/shm/w0.pdb")
m1 = write_fast(ca, pres, "/dev/shm/w1.pdb")
assert open("/dev/shm/w0.pdb").read() == open("/dev/shm/w1.pdb").read() and m1 == orig_write(ca, pres, "/dev/shm/w0.pdb"), "writer outputs differ"
print("fast writer: byte-identical output and index map", flush=True)

t = time.time()
nb = 0
for f in glob.glob(f"{a.store}/shards/*/*.npy"):
    with open(f, "rb") as fh:
        while True:
            c = fh.read(64 << 20)
            if not c:
                break
            nb += len(c)
print(f"sequential read of the store arrays: {nb / 1e9:.1f} GB in {time.time() - t:.0f} s ({nb / 1e6 / (time.time() - t):.0f} MB/s)", flush=True)

ds = CATUnitDataset(a.store, "train")
idx = np.random.default_rng(1).choice(len(ds), a.n, replace=False)


def make_chain(ram):
    torch.load = (lambda *x, **k: orig_load(*x, **{**k, "mmap": False})) if ram else orig_load
    ref = CATPairReferenceTransform(os.path.join(a.store, "cat_pair_index.pt"), usalign=os.environ["T2CAT_USALIGN"], seed=0, **TR)
    t0 = time.perf_counter()
    ref._ensure_loaded()
    print(f"   index load ({'RAM' if ram else 'mmap'}): {time.perf_counter() - t0:.1f} s", flush=True)
    torch.load = orig_load
    return [GlobalRotationTransform(), ChainBreakPerResidueTransform(), DSSPTargetTransform(), ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01), ref]


def timed(chain):
    ts = []
    for i in idx:
        t0 = time.perf_counter()
        g = ds[int(i)]
        for tr in chain:
            g = tr(g)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return f"median {1000 * np.median(ts):.1f} ms | mean {1000 * ts.mean():.1f} ms | p95 {1000 * np.percentile(ts, 95):.1f} ms | {1 / ts.mean():.2f} items/s"


for name, ram, fast in (("V0 mmap index + python writer", False, False), ("V1 RAM index + python writer", True, False), ("V2 RAM index + fast writer", True, True)):
    cpd.write_ca_pdb = write_fast if fast else orig_write
    chain = make_chain(ram)
    timed(chain)  # warm-up pass (same items)
    print(f"{name}: {timed(chain)}", flush=True)
