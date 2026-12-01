"""Cross-check of the S2 extraction against the T8 natives (proteina-processed PDB chains, label chain ids, residue_pdb_idx): for chains whose label id equals the author id, the units' CA coordinates, residue numbers and amino-acid letters must match on the common residues."""
import glob

import numpy as np

AA = "ARNDCQEGHILKMFPSTWYV"
D = "/home/gridsan/cou/t2cat_data"
where = {}
shards = {}
for f in sorted(glob.glob(f"{D}/cath_units/s????.npz")):
    z = np.load(f)
    shards[f] = z
    for i, (u, k) in enumerate(zip(z["unit_id"], z["kind"])):
        if k == "chain":
            where[str(u)] = (f, i)
print("chain units indexed", len(where))
tot = dict(natives=0, matched=0, res_common=0, ca_equal=0, aa_equal=0, native_only_idx=0, unit_only_idx=0)
bad = []
per = []
for p in sorted(glob.glob(f"{D}/val_natives/*/*.npz")):
    cid = p.rsplit("/", 1)[-1][:-4]
    tot["natives"] += 1
    uid = cid.replace("_", "")
    if uid not in where:
        continue
    tot["matched"] += 1
    f, i = where[uid]
    z = shards[f]
    off = z["offsets"]
    a, b = int(off[i]), int(off[i + 1])
    num, aat, msk = z["auth_num"][a:b], z["aatype"][a:b], z["atom_mask"][a:b]
    atom_off = np.concatenate([[0], np.cumsum(z["atom_mask"].sum(1))])
    xyz = z["coords"][atom_off[a]:atom_off[b]]
    nat = np.load(p)
    nnum, nseq, nco, nmk = nat["residue_pdb_idx"], str(nat["sequence"]), nat["coords"], nat["mask"]
    pos_n = {}
    for j, n in enumerate(nnum):
        pos_n.setdefault(int(n), j)
    k = 0
    c_before, n_before = tot["ca_equal"], tot["res_common"]
    for r in range(b - a):
        n_atoms = int(msk[r].sum())
        rx = np.zeros((37, 3), np.float32)
        rx[msk[r]] = xyz[k:k + n_atoms]
        k += n_atoms
        j = pos_n.get(int(num[r]))
        if j is None:
            tot["unit_only_idx"] += 1
            continue
        tot["res_common"] += 1
        tot["ca_equal"] += int(nmk[j, 1] and msk[r, 1] and np.abs(nco[j, 1] - rx[1]).max() < 0.01)
        tot["aa_equal"] += int(AA[int(aat[r])] == nseq[j])
    per.append((cid, tot["res_common"] - n_before, tot["ca_equal"] - c_before, int((z["auth_ins"][a:b] != 0).sum())))
    tot["native_only_idx"] += len(pos_n) - sum(1 for r in range(b - a) if int(num[r]) in pos_n)
print(tot)
print(f"CA equal {tot['ca_equal'] / max(tot['res_common'], 1):.4f} | amino acid equal {tot['aa_equal'] / max(tot['res_common'], 1):.4f} | units residues absent from the native {tot['unit_only_idx']} | native residues absent from the unit {tot['native_only_idx']}")
fr = np.array([c / max(n, 1) for _, n, c, _ in per])
print(f"per-chain CA-equal fraction: chains with 1.0: {(fr == 1.0).sum()} of {len(fr)}; >= 0.99: {(fr >= 0.99).sum()}; < 0.9: {(fr < 0.9).sum()}; < 0.5: {(fr < 0.5).sum()}")
worst = sorted(per, key=lambda t: t[2] / max(t[1], 1))[:12]
print("worst chains (id, common residues, CA equal, residues with insertion code in the unit):", worst)
