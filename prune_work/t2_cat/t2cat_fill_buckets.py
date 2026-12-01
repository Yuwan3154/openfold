"""Round-1 work lists of the fill: every base unit goes to the smallest draw-count bucket >= its d (ladder below: an operational choice, over-generation <= 1.5x), each bucket's units are dealt round-robin into --shards lists (one per GPU array task)."""
import argparse
import os

import numpy as np
import pandas as pd

LADDER = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]
ap = argparse.ArgumentParser()
ap.add_argument("--units", default="/home/gridsan/cou/t2cat_data/fill_units.tsv")
ap.add_argument("--out", default="/home/gridsan/cou/t2cat_gen/fill_r1")
ap.add_argument("--shards", type=int, required=True)
ap.add_argument("--split", default=None, help="only the base units of this split (train | val)")
ap.add_argument("--natives-dir", default=None, help="keep only the units that have a native file here; the others are listed in <out>/no_native.txt")
a = ap.parse_args()
u = pd.read_csv(a.units, sep="\t")
if a.split:
    u = u[u.split == a.split]
if a.natives_dir:
    have = np.array([os.path.exists(f"{a.natives_dir}/{x[1:3]}/{x}.npz") for x in u.unit_id])
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/no_native.txt", "w").write("".join(f"{x}\n" for x in u.unit_id[~have]))
    print(f"units without a native file (excluded, listed in no_native.txt): {int((~have).sum())} of {len(u)}")
    u = u[have]
assert u.d.max() <= LADDER[-1]
u["bucket"] = [next(b for b in LADDER if b >= d) for d in u.d]
os.makedirs(a.out, exist_ok=True)
rows = []
for b, g in u.groupby("bucket"):
    ids = sorted(g.unit_id)
    for s in range(a.shards):
        with open(f"{a.out}/b{b:03d}_s{s}.txt", "w") as f:
            f.write("".join(f"{x}\n" for x in ids[s::a.shards]))
    rows.append((b, len(ids), len(ids) * b))
t = pd.DataFrame(rows, columns=["bucket", "units", "draws"])
t.to_csv(f"{a.out}/buckets.tsv", sep="\t", index=False)
print(t.to_string(index=False))
print(f"total units {len(u)} draws {int(t.draws.sum())} (round-1 plan was {int(u.d.sum())}); over-generation {t.draws.sum() / u.d.sum():.2f}x")
