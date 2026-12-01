"""Extract the requested AFDB PDBs from the fetched tar slices into ~/t2cat_data/afdb_pdb/<id[3:5]>/<id>.pdb (the layout t2cat_make_natives.py reads); existing files are kept."""
import argparse
import glob
import os
import tarfile

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--tars", default="/home/gridsan/cou/t2cat_data/afdb_tars")
ap.add_argument("--out", default="/home/gridsan/cou/t2cat_data/afdb_pdb")
a = ap.parse_args()
want = {l.strip() for l in open(a.ids) if l.strip()}
got = n_have = 0
for tp in sorted(glob.glob(f"{a.tars}/*.tar")):
    with tarfile.open(tp) as tf:
        for m in tf:
            uid = m.name[:-4]
            if uid not in want:
                continue
            d = f"{a.out}/{uid[3:5]}"
            os.makedirs(d, exist_ok=True)
            path = f"{d}/{uid}.pdb"
            if os.path.exists(path) and os.path.getsize(path) > 0:
                n_have += 1
                continue
            with open(path, "wb") as f:
                f.write(tf.extractfile(m).read())
            got += 1
have_all = sum(os.path.exists(f"{a.out}/{u[3:5]}/{u}.pdb") for u in want)
print(f"requested {len(want)} | extracted now {got} | already present {n_have} | present in total {have_all} | still missing {len(want) - have_all}")
