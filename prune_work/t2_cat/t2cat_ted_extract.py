"""TED units from the fetched AFDB v6 PDB tars (t2cat_afdb_rate_fetch.py) into the same shard layout as t2cat_cif_extract.py (<out>.npz flat arrays + offsets, <out>.json counters): whole parent chain (kind chain) or the TED domain (kind domain, residues inside the chopping segments, UniProt numbering); standard residues with N, CA, C (ProteinEBM build_tensors rule)."""
import argparse
import io
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from biotite.structure import get_residue_starts
from biotite.structure.io import pdb

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pp/src")
from protpardelle.common import residue_constants as rc

ap = argparse.ArgumentParser()
ap.add_argument("--tars", required=True, help="text file, one tar path per line")
ap.add_argument("--units", required=True, help="TSV with unit_id, af_id, kind, chopping")
ap.add_argument("--out", required=True)
ap.add_argument("--pdb-dir", default="", help="also read <pdb-dir>/<id[3:5]>/<id>.pdb for the AFDB ids listed in --pdb-ids (fetched earlier as single files, not in the tars)")
ap.add_argument("--pdb-ids", default="")
a = ap.parse_args()

AA3 = {rc.restype_1to3[x]: rc.restype_order[x] for x in rc.restypes}
ATOM_IDX = {n: i for i, n in enumerate(rc.atom_types)}
units = pd.read_csv(a.units, sep="\t", dtype=str, keep_default_na=False)
by_af = defaultdict(list)
for r in units.itertuples():
    by_af[r.af_id].append(r)
cnt = Counter()
out = []


def parse_chop(ch):
    return [tuple(int(x) for x in re.match(r"^(-?\d+)-(-?\d+)$", p).groups()) for p in ch.split("_")]


def process(af, text):
    arr = pdb.PDBFile.read(io.StringIO(text)).get_structure(model=1)
    starts = list(get_residue_starts(arr)) + [len(arr)]
    for u in by_af[af]:
        segs = parse_chop(u.chopping) if u.kind == "domain" else None
        rows, parent = [], 0
        for s, e in zip(starts[:-1], starts[1:]):
            name = str(arr.res_name[s])
            names = arr.atom_name[s:e]
            if name not in AA3 or not {"N", "CA", "C"} <= set(names):
                continue
            parent += 1
            rn = int(arr.res_id[s])
            if segs and not any(lo <= rn <= hi for lo, hi in segs):
                continue
            xyz, msk = np.zeros((37, 3), np.float32), np.zeros(37, bool)
            for k, nm in enumerate(names):
                j = ATOM_IDX.get(nm)
                if j is not None and not msk[j]:
                    xyz[j], msk[j] = arr.coord[s + k], True
            rows.append((rn, AA3[name], xyz, msk))
        cnt["units"] += 1
        if not 0 < len(rows) < 512:
            cnt["dropped_len"] += 1
            continue
        cnt["len_equals_table"] += int(len(rows) == int(u.n_res))
        out.append(dict(unit_id=u.unit_id, kind=u.kind, parent_len=parent, rows=rows))


for tp in [l.strip() for l in open(a.tars) if l.strip()]:
    with tarfile.open(tp, "r") as tf:
        for m in tf:
            af = m.name[:-4]
            if af not in by_af:
                cnt["not_requested"] += 1
                continue
            process(af, tf.extractfile(m).read().decode())
if a.pdb_dir:
    for af in [l.strip() for l in open(a.pdb_ids) if l.strip()]:
        if af in by_af:
            process(af, open(f"{a.pdb_dir}/{af[3:5]}/{af}.pdb").read())

lens = np.array([len(u["rows"]) for u in out], np.int64)
off = np.concatenate([[0], np.cumsum(lens)])
rows = [r for u in out for r in u["rows"]]
mask = np.stack([r[3] for r in rows])
coords = np.concatenate([r[2][r[3]] for r in rows])
np.savez(a.out + ".npz", unit_id=np.array([u["unit_id"] for u in out]), kind=np.array([u["kind"] for u in out]), parent_len=np.array([u["parent_len"] for u in out], np.int32), offsets=off,
         aatype=np.array([r[1] for r in rows], np.int8), auth_num=np.array([r[0] for r in rows], np.int32), auth_ins=np.zeros(len(rows), np.int8), atom_mask=mask, coords=coords)
json.dump(dict(counters=dict(cnt), n_units=len(out), n_res=int(off[-1])), open(a.out + ".json", "w"))
print(json.dumps(dict(cnt)), "units", len(out), "residues", int(off[-1]))
