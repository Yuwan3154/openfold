"""S2 of T2_CATTOPO_REGIME_PLAN.md: CATH v4.4.0 units from a streamed mmCIF tar(.zst) shard. Author chain ids and AUTHOR residue numbers + insertion codes (= CATH's numbering), model 1, first altloc, standard amino acids, residues need N, CA and C (ProteinEBM build_tensors rule). Unit = the whole chain if its parent length (kept residues) < 512 else each CATH domain with 1..511 kept residues. Writes <out>.npz (flat arrays + offsets) and <out>.json (annotations, counters)."""
import argparse
import io
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from biotite.structure import get_residue_starts
from biotite.structure.io import pdbx

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pp/src")
from protpardelle.common import residue_constants as rc

AA3 = {rc.restype_1to3[a]: rc.restype_order[a] for a in rc.restypes}
ATOM_IDX = {name: i for i, name in enumerate(rc.atom_types)}
MAXLEN = 512
LEGACY_RE = re.compile(r"^(-?\d+)([A-Za-z])$")
SEG_RE = re.compile(r"^(.):(-?\d+)([A-Za-z]?)-(-?\d+)([A-Za-z]?)$")

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True)
ap.add_argument("--cath", default="/home/gridsan/cou/t2cat_data/cath_v440_domains.tsv.gz")
ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0, help="stop after N CATH entries parsed (test)")
a = ap.parse_args()


def parse_segments(s):
    out = []
    for part in s.split(";"):
        m = SEG_RE.match(part)
        assert m, part
        out.append((m.group(1), (int(m.group(2)), m.group(3)), (int(m.group(4)), m.group(5))))
    return out


def split_legacy_auth_seq(cif):
    """Some obsolete entries served by RCSB carry the insertion code inside auth_seq_id ('226A'); move the trailing letter into pdbx_PDB_ins_code so that biotite can read the integer. Returns True when the entry needed it."""
    site = cif.block["atom_site"]
    vals = site["auth_seq_id"].as_array(str)
    legacy = np.array([bool(LEGACY_RE.match(v)) for v in vals])
    if not legacy.any():
        return False
    ins = site["pdbx_PDB_ins_code"].as_array(str) if "pdbx_PDB_ins_code" in site else np.full(len(vals), "?", dtype=object)
    new_vals = np.array([LEGACY_RE.match(v).group(1) if lg else v for v, lg in zip(vals, legacy)], dtype=object)
    new_ins = np.array([LEGACY_RE.match(v).group(2) if lg else i for v, i, lg in zip(vals, ins, legacy)], dtype=object)
    site["auth_seq_id"] = pdbx.CIFColumn(pdbx.CIFData(new_vals.astype(str)))
    site["pdbx_PDB_ins_code"] = pdbx.CIFColumn(pdbx.CIFData(new_ins.astype(str)))
    return True


def tar_members(path):
    proc = subprocess.Popen(["zstd", "-dc", path], stdout=subprocess.PIPE) if path.endswith(".zst") else None
    fileobj = proc.stdout if proc else open(path, "rb")
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for m in tf:
            if m.isfile():
                yield m.name, tf.extractfile(m).read()
    if proc:
        proc.stdout.close()
        assert proc.wait() == 0, "zstd failed"


def chain_residues(arr, chain):
    """-> list of (key=(res_id, ins), aa_index, coords37 f32, mask37 bool) of the standard residues of the author chain that have N, CA and C; plus the count of standard residues dropped for a missing backbone atom."""
    sub = arr[(arr.chain_id == chain) & np.isin(arr.res_name, list(AA3))]
    if len(sub) == 0:
        return None, 0
    starts = list(get_residue_starts(sub)) + [len(sub)]
    res, dropped = [], 0
    for s, e in zip(starts[:-1], starts[1:]):
        names = sub.atom_name[s:e]
        if not {"N", "CA", "C"} <= set(names):
            dropped += 1
            continue
        xyz = np.zeros((37, 3), np.float32)
        msk = np.zeros(37, bool)
        for k, nm in enumerate(names):
            j = ATOM_IDX.get(nm)
            if j is not None and not msk[j]:
                xyz[j] = sub.coord[s + k]
                msk[j] = True
        res.append(((int(sub.res_id[s]), str(sub.ins_code[s])), AA3[str(sub.res_name[s])], xyz, msk))
    return res, dropped


dom = pd.read_csv(a.cath, sep="\t", dtype=str)
dom["length"] = dom.length.astype(int)
by_entry = defaultdict(lambda: defaultdict(list))
for r in dom.itertuples():
    by_entry[r.domain_id[:4]][r.domain_id[4]].append(r)

cnt = Counter()
units = []
n_parsed = 0
for name, raw in tar_members(a.shard):
    pdb = name.rsplit("/", 1)[-1][:4].lower()
    cnt["entries_in_shard"] += 1
    if pdb not in by_entry:
        continue
    if a.limit and n_parsed >= a.limit:
        break
    n_parsed += 1
    cif = pdbx.CIFFile.read(io.StringIO(raw.decode()))
    if split_legacy_auth_seq(cif):
        cnt["entries_legacy_auth_seq_id"] += 1
    arr = pdbx.get_structure(cif, model=1, altloc="first", use_author_fields=True)
    for ch, doms in by_entry[pdb].items():
        res, dropped = chain_residues(arr, ch)
        cnt["chains"] += 1
        if res is None:
            cnt["chain_not_found"] += 1
            cnt["domains_in_missing_chain"] += len(doms)
            continue
        cnt["residues_dropped_backbone"] += dropped
        keys = [r[0] for r in res]
        members, ann = {}, []
        for d in doms:
            segs = parse_segments(d.segments)
            idx = [i for i, k in enumerate(keys) if any(c == ch and lo <= k <= hi for c, lo, hi in segs)]
            members[d.domain_id] = idx
            cnt["domains"] += 1
            cnt["domain_len_equal"] += int(len(idx) == d.length)
            cnt["domain_len_within_5pct"] += int(abs(len(idx) - d.length) <= 0.05 * d.length)
            cnt["domain_empty"] += int(len(idx) == 0)
            ann.append(dict(domain_id=d.domain_id, cat=d.cat, H=d.H, segments=d.segments, n_found=len(idx), list_length=d.length))
        if len(res) < MAXLEN:
            units.append(dict(unit_id=f"{pdb}{ch}", kind="chain", parent_len=len(res), rows=res, ann=ann))
            cnt["units_chain"] += 1
            continue
        cnt["chains_ge_512"] += 1
        for d, an in zip(doms, ann):
            idx = members[d.domain_id]
            if 0 < len(idx) < MAXLEN:
                units.append(dict(unit_id=d.domain_id, kind="domain", parent_len=len(res), rows=[res[i] for i in idx], ann=[an]))
                cnt["units_domain"] += 1
            else:
                cnt["domains_dropped_len"] += 1

lens = np.array([len(u["rows"]) for u in units], np.int64)
off = np.concatenate([[0], np.cumsum(lens)])
rows = [r for u in units for r in u["rows"]]
mask = np.stack([r[3] for r in rows]) if rows else np.zeros((0, 37), bool)
coords = np.concatenate([r[2][r[3]] for r in rows]) if rows else np.zeros((0, 3), np.float32)
np.savez(a.out + ".npz", unit_id=np.array([u["unit_id"] for u in units]), kind=np.array([u["kind"] for u in units]), parent_len=np.array([u["parent_len"] for u in units], np.int32), offsets=off,
         aatype=np.array([r[1] for r in rows], np.int8), auth_num=np.array([r[0][0] for r in rows], np.int32), auth_ins=np.array([ord(r[0][1]) if r[0][1] else 0 for r in rows], np.int8), atom_mask=mask, coords=coords)
json.dump(dict(counters=dict(cnt), n_units=len(units), n_res=int(off[-1]), ann={u["unit_id"]: u["ann"] for u in units}), open(a.out + ".json", "w"))
print(json.dumps(dict(cnt)), "units", len(units), "residues", int(off[-1]))
