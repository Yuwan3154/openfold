"""S7 timing of the reference USalign in the training-time path: same-CAT query/template pairs from the T8 pack, per-sample cost = template read from the pack + CA extraction + CA-PDB write + USalign spawn + parse, measured inside DataLoader-like worker processes. Full chains (not domain cuts) so lengths upper-bound the domain case."""
import argparse
import multiprocessing as mp
import os
import pickle
import random
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, "/orcd/scratch/orcd/011/chenxiou/t2pipe/repo/prune_work/t2_indel")
from t2_pack_reader import TemplatePack

USALIGN = "/home/chenxiou/.local/bin/USalign"
O = "/orcd/compute/so3/002/chenxi/t2_synth_v2"
CAT_PKL = "/orcd/scratch/orcd/011/chenxiou/proteina_hot_data/cath_shared/pdb_chain_to_cat.pkl"
BINS = [(30, 100), (100, 200), (200, 300), (300, 400), (400, 480), (480, 512)]
SHM = os.path.join("/dev/shm", f"t2s7_{os.environ.get('SLURM_JOB_ID', os.getpid())}")

ap = argparse.ArgumentParser()
ap.add_argument("--per-bin", type=int, default=60)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

tp = None


def write_pdb(path, ca):
    with open(path, "w") as f:
        for i, (x, y, z) in enumerate(ca, 1):
            f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        f.write("END\n")


def query_ca(cid):
    z = np.load(f"{O}/work/natives/{cid[1:3]}/{cid}.npz")
    return z["coords"][z["mask"][:, 1], 1]


def run_pair(job):
    global tp
    if tp is None:
        tp = TemplatePack(f"{O}/pack")
    kind, bin_id, qid, tid, row = job
    qca = query_ca(qid)
    t0 = time.perf_counter()
    rec = tp._read(row)
    t1 = time.perf_counter()
    full = np.zeros((len(rec["aatype"]), 37, 3), np.float32)
    full[rec["atom_mask"]] = rec["coords"]
    tca = full[rec["atom_mask"][:, 1], 1]
    d = f"{SHM}/{os.getpid()}"
    os.makedirs(d, exist_ok=True)
    write_pdb(f"{d}/t.pdb", tca)
    write_pdb(f"{d}/q.pdb", qca)
    t2 = time.perf_counter()
    out = subprocess.run([USALIGN, f"{d}/t.pdb", f"{d}/q.pdb"], capture_output=True, text=True, check=True).stdout
    t3 = time.perf_counter()
    tm = next(float(l.split()[1]) for l in out.splitlines() if l.startswith("TM-score=") and "Structure_2" in l)
    t4 = time.perf_counter()
    return dict(kind=kind, bin=bin_id, q=qid, t=tid, Lq=len(qca), Lt=len(tca), tm_q=tm, read=t1 - t0, prep=t2 - t1, usalign=t3 - t2, parse=t4 - t3, total=t4 - t0)


def build_jobs():
    tpm = TemplatePack(f"{O}/pack")
    cats = pickle.load(open(CAT_PKL, "rb"))
    ln = tpm.col["L_native"]
    chains = {}
    for s, f, n in zip(tpm.stems, tpm.first, tpm.count):
        s = str(s)
        if n > 0 and s.lower() in cats and 30 <= int(ln[int(f)]) < 512:
            chains[s] = (int(ln[int(f)]), int(f), int(n), cats[s.lower()])
    by_cat = defaultdict(list)
    for s, (L, f, n, cs) in chains.items():
        for c in cs:
            by_cat[c].append(s)
    by_cat = {c: v for c, v in by_cat.items() if len(v) >= 2}
    cat_list = sorted(by_cat)
    print(f"chains {len(chains)} CATs with >=2 chains {len(cat_list)}", flush=True)
    rng = random.Random(a.seed)
    jobs = []
    for b, (lo, hi) in enumerate(BINS):
        got, tries = 0, 0
        while got < a.per_bin and tries < 200000:
            tries += 1
            c = rng.choice(cat_list)
            q, t = rng.sample(by_cat[c], 2)
            if not lo <= max(chains[q][0], chains[t][0]) < hi:
                continue
            row = chains[t][1] + rng.randrange(chains[t][2])
            jobs.append(("samecat", b, q, t, row))
            got += 1
        print(f"bin {lo}-{hi}: {got} same-CAT pairs after {tries} draws", flush=True)
    stress = rng.sample(sorted(chains), a.per_bin)
    for s in stress:
        jobs.append(("self_template", -1, s, s, chains[s][1] + rng.randrange(chains[s][2])))
    return jobs


if __name__ == "__main__":
    os.makedirs(SHM, exist_ok=True)
    jobs = build_jobs()
    rng = random.Random(a.seed + 1)
    rng.shuffle(jobs)
    t0 = time.perf_counter()
    with mp.Pool(a.workers) as p:
        rows = p.map(run_pair, jobs, chunksize=1)
    wall = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    df.to_csv(a.out, sep="\t", index=False)
    print(f"workers {a.workers} pairs {len(df)} wall {wall:.1f}s throughput {len(df) / wall:.2f}/s (needed 7.2/s per GPU stream at 0.139 s)")
    df["Lmax"] = df[["Lq", "Lt"]].max(axis=1)
    df["grp"] = df.kind + "_" + df.bin.astype(str)
    q = lambda c, p_: df.groupby("grp")[c].quantile(p_)
    print(pd.DataFrame({"n": df.groupby("grp").size(), "Lmax_max": df.groupby("grp").Lmax.max(), "tot_p50": q("total", .5), "tot_p95": q("total", .95), "tot_p99": q("total", .99), "tot_max": df.groupby("grp").total.max(), "usalign_p50": q("usalign", .5), "read_p50": q("read", .5), "read_max": df.groupby("grp").read.max()}).round(4).to_string())
    print("overall total p50/p95/p99/max", df.total.quantile([.5, .95, .99, 1.0]).round(4).tolist())
