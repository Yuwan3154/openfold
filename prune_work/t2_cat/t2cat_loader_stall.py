"""Loader-vs-compiled-step test with the REAL loader (user RAW 503; same idea as the S7 stall test, RAW 309-310): 2 ranks (gloo, one process each) x num_workers persistent DataLoader workers on the real store, the production DataLoader settings of the T8 config (batch_size 2, prefetch 2, pin_memory False on CPU), a consumer that sleeps 0.139 s per item (H200 compiled micro-step, user's upper bound) and measures the time it WAITS for each batch. Also a free-run (no consumer sleep) for the peak items/s. Run under a 16-CPU cgroup to mimic 16 CPUs for 2 GPUs."""
import argparse
import faulthandler
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from proteinfoundation.datasets.cat_pair_data import CATPairLightningDataModule, CATPairReferenceTransform
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform

TR = dict(sse_types=[0, 1, 2], single_token_types=[0], element_types=[0, 1, 2], elem_features=True, max_topology_len=128, max_topology_he_len=96, sigma_frac=0.15, mutate_prob=0.3, type_mutate_prob=0.1, token_mask_prob=0.1, drop_prob=0.25, drop_ref_len_range=[14, 80], min_len=1)


def worker(rank, a):
    faulthandler.dump_traceback_later(a.hang_dump, repeat=True, file=sys.stderr)  # a hang prints every thread stack
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(a.port)
    dist.init_process_group("gloo", rank=rank, world_size=a.ranks)
    chain = [GlobalRotationTransform(), ChainBreakPerResidueTransform(), DSSPTargetTransform(), ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01),
             CATPairReferenceTransform(os.path.join(a.store, "cat_pair_index.pt"), usalign=os.environ["T2CAT_USALIGN"], seed=0, index_mmap=not a.optimised, **TR)]
    dm = CATPairLightningDataModule(a.store, cath_draw_prob=0.3, prime_store=bool(a.optimised), transforms=chain, batch_size=2, num_workers=a.workers, prefetch_factor=2, pin_memory=False, epoch_batch_plan=True,
                                    epoch_batch_plan_len_edges=[64, 128, 192, 256, 320, 384, 448, 512], cluster_sampler_seed=0)
    dm.setup("fit")
    progress = SimpleNamespace(current=SimpleNamespace(processed=0))
    dm.trainer = SimpleNamespace(current_epoch=0, fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=progress)), reload_dataloaders_every_n_epochs=0)
    for split in ([a.only] if a.only else ["train", "val"]):
        for mode, sleep_per_item in (("paced 0.139 s/item", 0.139), ("free-run", 0.0)):
            dl = dm.train_dataloader() if split == "train" else dm.val_dataloader()
            waits, n_items, t_start = [], 0, None
            it = iter(dl)
            t_prev = time.perf_counter()
            for step in range(a.steps + a.warm):
                b = next(it)
                t_got = time.perf_counter()
                bs = int(b["residue_type"].shape[0])
                if step >= a.warm:
                    if t_start is None:
                        t_start = t_got
                    waits.append(t_got - t_prev)
                    n_items += bs
                time.sleep(sleep_per_item * bs)
                t_prev = time.perf_counter()
            dt = t_prev - t_start
            w = np.array(waits)
            if rank == 0:
                print(f"[{split} | {mode} | ranks {a.ranks} | workers {a.workers}/rank | 2 ranks] steps {len(w)} | consumer wait per step: mean {w.mean() * 1000:.1f} ms, p50 {np.median(w) * 1000:.1f}, p99 {np.percentile(w, 99) * 1000:.1f}, max {w.max() * 1000:.1f} | steps waiting > 10 ms: {int((w > 0.01).sum())} ({(w > 0.01).mean():.3f}) | items/s per rank {n_items / dt:.2f}", flush=True)
            del it, dl
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--warm", type=int, required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ranks", type=int, default=2)
    ap.add_argument("--rank", type=int, default=-1, help=">= 0: run THIS rank in this process (launch one process per rank, as srun/torchrun do: the DataLoader then FORKS its workers); -1: torch.multiprocessing.spawn (workers are then spawned, not forked)")
    ap.add_argument("--hang-dump", type=int, default=240, help="seconds before faulthandler prints all stacks (repeat)")
    ap.add_argument("--only", default="", help="train or val: run that split only")
    ap.add_argument("--optimised", type=int, required=True, help="1: index in RAM (index_mmap=False) + page-cache priming (the optimised loader); 0: the first version")
    a = ap.parse_args()
    if a.rank >= 0:
        worker(a.rank, a)
    else:
        mp.spawn(worker, args=(a,), nprocs=a.ranks)
