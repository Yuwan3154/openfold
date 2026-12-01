"""Sample of T8 chains for the Frame2ConFind precision parity test: natives (processed .pt incl. the stored winner-F2C contact_map_confind) stratified by length, plus the stored bit-packed T8 template maps of a subset. Run on Engaging (CPU); copies the sample to SuperCloud."""
import os
import shutil
import sys
import zlib

import torch

PROC = "/orcd/pool/006/chenxiou/proteina/data/pdb_train/processed"
CHAINS = "/orcd/scratch/orcd/011/chenxiou/t8_template_list/template_chains.txt"
MAPS = "/orcd/compute/so3/002/chenxi/t8_f2c_maps"
OUT = "/orcd/compute/so3/002/chenxi/t2_cat/f2c_parity"
BINS = [(0, 100, 40), (100, 200, 50), (200, 300, 50), (300, 384, 40), (384, 512, 30)]  # sample composition: >= 200 chains, 70 above 300 residues
N_MAPS = 60

ids = sorted({l.split()[0] for l in open(CHAINS) if l.strip()}, key=lambda s: zlib.crc32(s.encode()))
os.makedirs(f"{OUT}/natives", exist_ok=True)
os.makedirs(f"{OUT}/maps", exist_ok=True)
quota = {(lo, hi): q for lo, hi, q in BINS}
got = {b: [] for b in quota}
n_scanned = n_nomap = 0
for cid in ids:
    if all(len(got[b]) >= quota[b] for b in quota):
        break
    pt = f"{PROC}/{cid.split('_')[0][1:4]}/{cid}.pt"
    if not os.path.exists(pt):
        continue
    g = torch.load(pt, map_location="cpu", weights_only=False)
    n_scanned += 1
    if getattr(g, "contact_map_confind", None) is None:
        n_nomap += 1
        continue
    L = int(g.coords.shape[0])
    for (lo, hi) in quota:
        if lo < L <= hi and len(got[(lo, hi)]) < quota[(lo, hi)]:
            got[(lo, hi)].append((cid, L, pt))
            break
print("scanned", n_scanned, "without stored map", n_nomap, {b: len(v) for b, v in got.items()}, flush=True)
rows = []
n_pack = 0
for b, v in got.items():
    for cid, L, pt in v:
        shutil.copy(pt, f"{OUT}/natives/{cid}.pt")
        mp = f"{MAPS}/{zlib.crc32(cid.encode()) % 1000:04d}/{cid}.npz"
        has = os.path.exists(mp) and n_pack < N_MAPS
        if has:
            shutil.copy(mp, f"{OUT}/maps/{cid}.npz")
            n_pack += 1
        rows.append((cid, L, int(has)))
with open(f"{OUT}/sample.tsv", "w") as f:
    f.write("chain\tL\thas_template_maps\n" + "".join(f"{c}\t{L}\t{h}\n" for c, L, h in rows))
print("sample", len(rows), "chains;", n_pack, "with stored template maps", flush=True)
