"""Duplicate units across the extraction shards (the store streams 254,917 entries for 220,044 unique ids): count them and check whether duplicates are identical (residue count and a hash of the compact coordinates)."""
import glob
import hashlib
from collections import defaultdict

import numpy as np

D = "/home/gridsan/cou/t2cat_data/cath_units"
seen = defaultdict(list)
for f in sorted(glob.glob(f"{D}/s????.npz")):
    z = np.load(f)
    uid, off, mask, xyz = z["unit_id"], z["offsets"], z["atom_mask"], z["coords"]
    atom_off = np.concatenate([[0], np.cumsum(mask.sum(1))])
    for i in range(len(uid)):
        a, b = int(off[i]), int(off[i + 1])
        h = hashlib.md5(xyz[atom_off[a]:atom_off[b]].tobytes()).hexdigest()
        seen[str(uid[i])].append((f[-9:-4], b - a, h))
n_unique = len(seen)
dups = {u: v for u, v in seen.items() if len(v) > 1}
ident = sum(1 for v in dups.values() if len({(x[1], x[2]) for x in v}) == 1)
print(f"unit ids {sum(len(v) for v in seen.values())} unique {n_unique} duplicated ids {len(dups)} (copies {sum(len(v) for v in dups.values())}); identical copies: {ident}; differing: {len(dups) - ident}")
diff = [(u, v) for u, v in dups.items() if len({(x[1], x[2]) for x in v}) > 1][:8]
print("examples of differing duplicates:", diff)
print("example duplicate:", list(dups.items())[:3])
