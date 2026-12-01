"""Compact index of the T8 natives for the T8 -> CATH-unit mapping: per chain id, residue_pdb_idx, one-letter sequence, CA coordinates (zeros where no CA) and the N/CA/C-complete flag. Reads 73 k small npz (SLURM only)."""
import numpy as np

O = "/orcd/compute/so3/002/chenxi/t2_synth_v2"
ids = [l.split("\t")[0].strip() for l in open(f"{O}/survivors.tsv") if l.strip() and not l.startswith("chain")]
rows = []
for n, cid in enumerate(ids):
    z = np.load(f"{O}/work/natives/{cid[1:3]}/{cid}.npz")
    ca = np.where(z["mask"][:, 1:2], z["coords"][:, 1], 0.0).astype(np.float32)
    rows.append((cid, z["residue_pdb_idx"].astype(np.int32), str(z["sequence"]), ca, z["mask"][:, :3].all(1)))
    if n % 10000 == 0:
        print(n, flush=True)
lens = np.array([len(r[1]) for r in rows], np.int64)
np.savez("/orcd/compute/so3/002/chenxi/t2_cat/natives_index.npz", ids=np.array([r[0] for r in rows]), offsets=np.concatenate([[0], np.cumsum(lens)]), residue_pdb_idx=np.concatenate([r[1] for r in rows]),
         seq=np.frombuffer("".join(r[2] for r in rows).encode(), np.uint8), ca=np.concatenate([r[3] for r in rows]), nca_complete=np.concatenate([r[4] for r in rows]))
print("chains", len(rows), "residues", int(lens.sum()), "L quantiles 0/50/100", np.percentile(lens, [0, 50, 100]).tolist())
