"""Map every T8 chain (label chain id, natives_index.npz) to the CATH whole-chain unit of the same PDB entry (author chain letter) whose CA coordinates equal the native on the common residue numbers. Output ~/t2cat_data/t8_to_unit.tsv."""
import glob
from collections import defaultdict

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
by_pdb = defaultdict(list)
for f in sorted(glob.glob(f"{D}/cath_units/s????.npz")):
    z = np.load(f)
    kind, uid, off, mask, xyz, num, ins = z["kind"], z["unit_id"], z["offsets"], z["atom_mask"], z["coords"], z["auth_num"], z["auth_ins"]
    n_atoms = mask.sum(1)
    ca = xyz[np.concatenate([[0], np.cumsum(n_atoms)])[:-1] + mask[:, 0]]
    for i in np.flatnonzero(kind == "chain"):
        a, b = int(off[i]), int(off[i + 1])
        by_pdb[str(uid[i])[:4]].append((str(uid[i]), f[-9:-4], num[a:b], ins[a:b], ca[a:b]))
print("pdb entries with chain units", len(by_pdb))
nat = np.load(f"{D}/natives_index.npz")
ids, off, rnum, ca_n, nca = nat["ids"], nat["offsets"], nat["residue_pdb_idx"], nat["ca"], nat["nca_complete"]
rows = []
for k, cid in enumerate(ids):
    cid = str(cid)
    a, b = int(off[k]), int(off[k + 1])
    cands = by_pdb.get(cid[:4], [])
    ncomp = nca[a:b]
    nnum, nca_xyz = rnum[a:b][ncomp], ca_n[a:b][ncomp]
    nmap = {int(n): j for j, n in enumerate(nnum)}
    best = (None, 0.0, 0, "")
    for uid, shard, unum, uins, uca in cands:
        sel = [(r, nmap[int(n)]) for r, n in enumerate(unum) if uins[r] == 0 and int(n) in nmap]
        if not sel:
            continue
        r_idx, n_idx = np.array(sel).T
        frac = float((np.abs(uca[r_idx] - nca_xyz[n_idx]).max(1) < 0.01).mean())
        if frac > best[1] or best[0] is None:
            best = (uid, frac, len(sel), shard)
    rows.append((cid, best[0], best[1], best[2], b - a, int(ncomp.sum()), len(cands)))
df = pd.DataFrame(rows, columns=["t8_id", "unit_id", "ca_equal_frac", "n_common", "native_len", "native_ncomplete", "n_candidates"])
df.to_csv(f"{D}/t8_to_unit.tsv", sep="\t", index=False)
has = df.unit_id.notna()
print(f"T8 chains {len(df)} | PDB entry has chain units: {int((df.n_candidates > 0).sum())} | mapped with CA-equal >= 0.99: {int((df.ca_equal_frac >= 0.99).sum())} | >= 0.9: {int((df.ca_equal_frac >= 0.9).sum())} | candidates but best < 0.5: {int((has & (df.ca_equal_frac < 0.5)).sum())} | no unit candidate: {int((~has).sum())}")
print("same letter as the label id among the >= 0.99 mapped:", int(((df.ca_equal_frac >= 0.99) & (df.t8_id.str.replace('_', '') == df.unit_id)).sum()))
