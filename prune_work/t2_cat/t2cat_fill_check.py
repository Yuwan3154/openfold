"""Content check of sampled passing fill templates with the T2 reader: orig_idx strictly increasing over mapped residues and < the native length, array lengths consistent, mapped-position identity to the native sequence, atom_mask / coords consistent, residue_index 1..L."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/of_t2indel/prune_work/t2_indel")
import indel_pool as ip

D = "/home/gridsan/cou/t2cat_data"
AA = "ARNDCQEGHILKMFPSTWYV"
inv = pd.read_csv(f"{D}/fill_inventory.tsv.gz", sep="\t")
smp = inv.sample(n=300, random_state=0)
res = dict(n=0, mono=0, within=0, lens=0, mask=0, resid=0, Lnat=0)
ident = []
for r in smp.itertuples():
    z = np.load(r.npz)
    i = int(np.flatnonzero(z["draw"] == r.draw)[0])
    t = ip.read_template(r.npz, i)
    nat = np.load(f"{D}/natives_fill/{r.unit_id[1:3]}/{r.unit_id}.npz")
    seq = str(nat["sequence"])
    oi, L = t["orig_idx"], len(t["aatype"])
    m = oi >= 0
    res["n"] += 1
    res["mono"] += int(np.all(np.diff(oi[m]) > 0))
    res["within"] += int(oi[m].max() < len(seq) and t["L_native"] == len(seq))
    res["lens"] += int(len(oi) == L == len(t["residue_index"]) == len(t["atom_mask"]))
    res["mask"] += int(int(t["atom_mask"].sum()) == len(t["coords"]))
    res["resid"] += int(np.array_equal(t["residue_index"], np.arange(1, L + 1)))
    ident.append(np.mean([AA[a] == seq[o] for a, o in zip(t["aatype"][m], oi[m])]))
print(res)
print("identity to the native at mapped positions: mean %.3f min %.3f max %.3f" % (np.mean(ident), np.min(ident), np.max(ident)))
