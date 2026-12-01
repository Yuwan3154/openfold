"""FASTA of the unique CATH units (first copy by shard order) for the 40 % clustering, plus the unit index (unit_id, shard, row, kind, n_res, parent_len)."""
import glob

import numpy as np
import pandas as pd

AA = "ARNDCQEGHILKMFPSTWYV"
D = "/home/gridsan/cou/t2cat_data"
seen, rows = set(), []
with open(f"{D}/cath_units.fa", "w") as fa:
    for f in sorted(glob.glob(f"{D}/cath_units/s????.npz")):
        z = np.load(f)
        uid, kind, plen, off, aat = z["unit_id"], z["kind"], z["parent_len"], z["offsets"], z["aatype"]
        for i in range(len(uid)):
            u = str(uid[i])
            if u in seen:
                continue
            seen.add(u)
            a, b = int(off[i]), int(off[i + 1])
            fa.write(f">cath|{u}\n{''.join(AA[int(x)] for x in aat[a:b])}\n")
            rows.append((u, f[-9:-4], i, str(kind[i]), b - a, int(plen[i])))
df = pd.DataFrame(rows, columns=["unit_id", "shard", "row", "kind", "n_res", "parent_len"])
df.to_csv(f"{D}/cath_units_index.tsv.gz", sep="\t", index=False, compression="gzip")
print(f"unique CATH units {len(df)} | chain {int((df.kind == 'chain').sum())} | domain {int((df.kind == 'domain').sum())} | residues {int(df.n_res.sum())} | n_res quantiles 0/50/100 {np.percentile(df.n_res, [0, 50, 100]).tolist()}")
