"""Are the whole-chain mismatches of t2cat_val_extract.py label-vs-author chain-letter swaps? For each native whose own-letter unit has CA-equal < 0.5, look for another chain unit of the same PDB entry that matches it (CA equal >= 0.99 on the common residues)."""
import glob
from collections import defaultdict

import numpy as np

D = "/home/gridsan/cou/t2cat_data"
by_pdb = defaultdict(list)
shards = {}
for f in sorted(glob.glob(f"{D}/cath_units/s????.npz")):
    z = np.load(f)
    shards[f] = dict(unit_id=z["unit_id"], kind=z["kind"], offsets=z["offsets"], auth_num=z["auth_num"], atom_mask=z["atom_mask"], coords=z["coords"])
    for i, (u, k) in enumerate(zip(shards[f]["unit_id"], shards[f]["kind"])):
        if k == "chain":
            by_pdb[str(u)[:4]].append((str(u), f, i))


def unit_ca(f, i):
    z = shards[f]
    a, b = int(z["offsets"][i]), int(z["offsets"][i + 1])
    atom_off = np.concatenate([[0], np.cumsum(z["atom_mask"][: b].sum(1))])
    xyz = z["coords"][atom_off[a]:atom_off[b]]
    out, k = {}, 0
    for r in range(a, b):
        n = int(z["atom_mask"][r].sum())
        if z["atom_mask"][r, 1]:
            out[int(z["auth_num"][r])] = xyz[k + int(z["atom_mask"][r, :1].sum())]
        k += n
    return out


tot = dict(checked=0, swap_found=0, no_match=0)
for p in sorted(glob.glob(f"{D}/val_natives/*/*.npz")):
    cid = p.rsplit("/", 1)[-1][:-4]
    pdb = cid[:4]
    cands = by_pdb.get(pdb, [])
    own = [c for c in cands if c[0] == cid.replace("_", "")]
    if not own:
        continue
    nat = np.load(p)
    nca = {}
    for j, n in enumerate(nat["residue_pdb_idx"]):
        if nat["mask"][j, 1]:
            nca.setdefault(int(n), nat["coords"][j, 1])

    def frac(u):
        ca = unit_ca(u[1], u[2])
        common = [n for n in ca if n in nca]
        return (sum(np.abs(ca[n] - nca[n]).max() < 0.01 for n in common) / len(common), len(common)) if common else (0.0, 0)

    f_own, n_own = frac(own[0])
    if f_own >= 0.5:
        continue
    tot["checked"] += 1
    best = max(((frac(u), u[0]) for u in cands), key=lambda t: t[0][0])
    print(cid, "own-letter unit", own[0][0], f"{f_own:.2f} ({n_own} res)", "| best unit", best[1], f"{best[0][0]:.3f} ({best[0][1]} res)")
    tot["swap_found" if best[0][0] >= 0.99 else "no_match"] += 1
print(tot)
