"""Native-format npz (the T2 stage A/B input: coords (L,37,3) AF atom37 order, mask (L,37), sequence, residue_pdb_idx, n_incomplete) for the units of the short CATs: CATH units from the extraction shards, TED units from the AFDB v6 PDB files (domain units cut by the TED chopping)."""
import argparse
import io
import os
import re
import sys

import numpy as np
import pandas as pd
from biotite.structure import get_residue_starts
from biotite.structure.io import pdb

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pp/src")
from protpardelle.common import residue_constants as rc

ap = argparse.ArgumentParser()
ap.add_argument("--units", default="/home/gridsan/cou/t2cat_data/short_cat_units.tsv")
ap.add_argument("--out", default="/home/gridsan/cou/t2cat_data/natives_short")
ap.add_argument("--split", default=None, help="only the units of this split column value (fill_units.tsv: train | val)")
a = ap.parse_args()
D = "/home/gridsan/cou/t2cat_data"
OUT = a.out
AA = "ARNDCQEGHILKMFPSTWYV"
AA3 = {rc.restype_1to3[a]: i for i, a in enumerate(rc.restypes)}
ATOM_IDX = {n: i for i, n in enumerate(rc.atom_types)}
assert "".join(rc.restypes) == AA, "restype order differs from the pack's"

units = pd.read_csv(a.units, sep="\t").rename(columns={"src": "source"}).drop_duplicates("unit_id")
if a.split:
    units = units[units.split == a.split]
cidx = pd.read_csv(f"{D}/cath_units_index.tsv.gz", sep="\t").set_index("unit_id")
shard_cache = {}


def save(uid, coords, mask, aat, nums):
    d = f"{OUT}/{uid[1:3]}"
    os.makedirs(d, exist_ok=True)
    inc = int((~mask[:, [0, 1, 2, 4]].all(1)).sum())
    np.savez(f"{d}/{uid}.npz", coords=coords.astype(np.float32), mask=mask, sequence=np.array("".join(AA[i] for i in aat)), residue_pdb_idx=np.asarray(nums, np.int32), n_incomplete=np.int32(inc))


def shard_arrays(shard):
    if shard not in shard_cache:
        z = np.load(f"{D}/cath_units/{shard}.npz")
        mask = z["atom_mask"]
        shard_cache[shard] = dict(off=z["offsets"], mask=mask, xyz=z["coords"], aat=z["aatype"], num=z["auth_num"], aoff=np.concatenate([[0], np.cumsum(mask.sum(1))]))
    return shard_cache[shard]


def cath_unit(uid):
    r = cidx.loc[uid]
    s = shard_arrays(r.shard)
    a, b = int(s["off"][r.row]), int(s["off"][r.row + 1])
    mask = s["mask"][a:b]
    coords = np.zeros((b - a, 37, 3), np.float32)
    coords[mask] = s["xyz"][s["aoff"][a]:s["aoff"][b]]
    return coords, mask, s["aat"][a:b], s["num"][a:b]


def parse_chop(ch):
    return [tuple(int(x) for x in re.match(r"^(-?\d+)-(-?\d+)$", p).groups()) for p in ch.split("_")]


def ted_unit(row):
    text = open(f"{D}/afdb_pdb/{row.af_id[3:5]}/{row.af_id}.pdb").read()
    arr = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)
    starts = list(get_residue_starts(arr)) + [len(arr)]
    segs = parse_chop(row.chopping) if row.kind == "domain" else None
    cs, ms, aa, nums = [], [], [], []
    for s, e in zip(starts[:-1], starts[1:]):
        rn = int(arr.res_id[s])
        name = str(arr.res_name[s])
        if name not in AA3 or (segs and not any(lo <= rn <= hi for lo, hi in segs)):
            continue
        names = arr.atom_name[s:e]
        if not {"N", "CA", "C"} <= set(names):
            continue
        xyz, msk = np.zeros((37, 3), np.float32), np.zeros(37, bool)
        for k, nm in enumerate(names):
            j = ATOM_IDX.get(nm)
            if j is not None and not msk[j]:
                xyz[j], msk[j] = arr.coord[s + k], True
        cs.append(xyz), ms.append(msk), aa.append(AA3[name]), nums.append(rn)
    return np.stack(cs), np.stack(ms), np.array(aa), np.array(nums)


n_ok = n_len_mismatch = 0
missing = []
for row in units.itertuples():
    if os.path.exists(f"{OUT}/{row.unit_id[1:3]}/{row.unit_id}.npz"):
        n_ok += 1
        continue
    if row.source == "ted" and not os.path.exists(f"{D}/afdb_pdb/{row.af_id[3:5]}/{row.af_id}.pdb"):
        missing.append(row.unit_id)
        continue
    coords, mask, aat, nums = cath_unit(row.unit_id) if row.source == "cath" else ted_unit(row)
    n_len_mismatch += int(len(aat) != row.n_res)
    save(row.unit_id, coords, mask, aat, nums)
    n_ok += 1
print(f"units written {n_ok} of {len(units)} | skipped for a missing AFDB PDB: {len(missing)} | length differs from the unit table's n_res: {n_len_mismatch}")
open(a.out + "_missing.txt", "w").write("".join(f"{u}\n" for u in missing))
