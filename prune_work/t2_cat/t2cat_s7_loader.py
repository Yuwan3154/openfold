"""S7 closer-to-training test: a torch DataLoader (persistent workers) of same-CAT pair samples (pack read + CA + CA-PDB write + USalign spawn + parse) feeding a consumer that spends --step-sec per batch (stand-in for the GPU step). Reports the consumer's wait per step, i.e. how much the loader would stall training. Run as two concurrent ranks to match 16 CPUs / 2 GPUs."""
import argparse
import os
import pickle
import random
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/orcd/scratch/orcd/011/chenxiou/t2pipe/repo/prune_work/t2_indel")
from t2_pack_reader import TemplatePack

USALIGN = "/home/chenxiou/.local/bin/USalign"
O = "/orcd/compute/so3/002/chenxi/t2_synth_v2"
CAT_PKL = "/orcd/scratch/orcd/011/chenxiou/proteina_hot_data/cath_shared/pdb_chain_to_cat.pkl"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["mixed", "long"], required=True)
ap.add_argument("--rank", type=int, default=0)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--step-sec", type=float, default=0.139)
ap.add_argument("--prefetch", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def write_pdb(path, ca):
    with open(path, "w") as f:
        for i, (x, y, z) in enumerate(ca, 1):
            f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        f.write("END\n")


class Pairs(Dataset):
    def __init__(self, jobs):
        self.jobs, self.tp = jobs, None

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, i):
        if self.tp is None:
            self.tp = TemplatePack(f"{O}/pack")
        qid, row = self.jobs[i]
        z = np.load(f"{O}/work/natives/{qid[1:3]}/{qid}.npz")
        qca = z["coords"][z["mask"][:, 1], 1]
        rec = self.tp._read(row)
        full = np.zeros((len(rec["aatype"]), 37, 3), np.float32)
        full[rec["atom_mask"]] = rec["coords"]
        tca = full[rec["atom_mask"][:, 1], 1]
        d = f"/dev/shm/t2s7l_{os.environ.get('SLURM_JOB_ID', 'x')}_{a.rank}_{os.getpid()}"
        os.makedirs(d, exist_ok=True)
        write_pdb(f"{d}/t.pdb", tca)
        write_pdb(f"{d}/q.pdb", qca)
        out = subprocess.run([USALIGN, f"{d}/t.pdb", f"{d}/q.pdb"], capture_output=True, text=True, check=True).stdout
        tm = next(float(l.split()[1]) for l in out.splitlines() if l.startswith("TM-score=") and "Structure_2" in l)
        return torch.tensor([tm, max(len(qca), len(tca))], dtype=torch.float32)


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
    rng = random.Random(1000 + a.rank)
    jobs = []
    while len(jobs) < a.steps:
        c = rng.choice(cat_list)
        q, t = rng.sample(by_cat[c], 2)
        if a.mode == "long" and max(chains[q][0], chains[t][0]) < 400:
            continue
        jobs.append((q, chains[t][1] + rng.randrange(chains[t][2])))
    return jobs


if __name__ == "__main__":
    jobs = build_jobs()
    dl = DataLoader(Pairs(jobs), batch_size=1, shuffle=False, num_workers=a.workers, persistent_workers=True, prefetch_factor=a.prefetch)
    waits, lens = [], []
    t_start = time.perf_counter()
    it = iter(dl)
    for step in range(len(jobs)):
        t0 = time.perf_counter()
        b = next(it)
        waits.append(time.perf_counter() - t0)
        lens.append(float(b[0, 1]))
        time.sleep(a.step_sec)
    wall = time.perf_counter() - t_start
    w = np.array(waits)
    first = w[0]
    w = w[a.workers * a.prefetch:]
    print(f"rank {a.rank} mode {a.mode} steps {len(jobs)} wall {wall:.1f}s steps/s {len(jobs) / wall:.2f} (ideal {1 / a.step_sec:.2f}) first-batch wait {first:.2f}s")
    print(f"  steady wait (after first {a.workers * a.prefetch} batches) n={len(w)} mean {w.mean():.4f} p50 {np.median(w):.4f} p95 {np.percentile(w, 95):.4f} p99 {np.percentile(w, 99):.4f} max {w.max():.4f}; steps waiting > 0.01 s: {(w > 0.01).mean():.3f}; > {a.step_sec} s: {(w > a.step_sec).mean():.3f}")
    print(f"  Lmax mean {np.mean(lens):.0f} p95 {np.percentile(lens, 95):.0f} max {np.max(lens):.0f}")
    np.savetxt(a.out, np.array(waits))
