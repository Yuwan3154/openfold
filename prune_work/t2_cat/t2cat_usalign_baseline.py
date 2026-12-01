"""S7 baseline: wall time and TM of the reference USalign binary (CA-only PDBs, TM normalised by the second chain = query) on random native pairs of the T8 list, L < 512."""
import argparse
import os
import random
import subprocess
import tempfile
import time

import numpy as np

USALIGN = "/home/chenxiou/.local/bin/USalign"
O = "/orcd/compute/so3/002/chenxi/t2_synth_v2"

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=40)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

ids = [l.split("\t")[0].strip() for l in open(f"{O}/survivors.tsv") if l.strip() and not l.startswith("chain")]
rng = random.Random(a.seed)


def load_ca(cid):
    z = np.load(f"{O}/work/natives/{cid[1:3]}/{cid}.npz")
    return z["coords"][z["mask"][:, 1], 1]


def write_pdb(path, ca):
    with open(path, "w") as f:
        for i, (x, y, z) in enumerate(ca, 1):
            f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        f.write("END\n")


rows = []
td = tempfile.mkdtemp(dir=os.environ.get("TMPDIR", "/tmp"))
while len(rows) < a.pairs:
    c1, c2 = rng.sample(ids, 2)
    ca1, ca2 = load_ca(c1), load_ca(c2)
    if not (30 <= len(ca1) < 512 and 30 <= len(ca2) < 512):
        continue
    write_pdb(f"{td}/a.pdb", ca1)
    write_pdb(f"{td}/b.pdb", ca2)
    t0 = time.perf_counter()
    out = subprocess.run([USALIGN, f"{td}/a.pdb", f"{td}/b.pdb"], capture_output=True, text=True, check=True).stdout
    dt = time.perf_counter() - t0
    tm = next(float(l.split()[1]) for l in out.splitlines() if l.startswith("TM-score=") and "Structure_2" in l)
    rows.append((c1, c2, len(ca1), len(ca2), dt, tm))
with open(a.out, "w") as f:
    f.write("c1\tc2\tL1\tL2\tsec\ttm_q\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
sec = np.array([r[4] for r in rows])
print(f"pairs {len(rows)} sec median {np.median(sec):.3f} p95 {np.percentile(sec, 95):.3f} max {sec.max():.3f}")
