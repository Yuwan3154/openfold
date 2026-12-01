"""Real-store shakedown of the CAT loader (user RAW 494: test the logic on the actual data): (1) sampler/plan simulation over many epochs: realised CATH share of the drawn members per split and the fraction of CATs whose draw never changes; (2) the real datamodule (workers, USalign per pair, epoch_batch_plan) over the first --batches batches of train and val: errors, missing-reference flag, aligned fraction, lengths, throughput, realised CATH share of those members, fixed-validation repeatability across two passes."""
import argparse
import os
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from proteinfoundation.datasets.cat_pair_data import CATPairLightningDataModule, CATPairReferenceTransform, CATUnitDataset
from proteinfoundation.datasets.epoch_batch_plan import build_epoch_plan
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--batches", type=int, required=True)
ap.add_argument("--sim-epochs", type=int, required=True)
a = ap.parse_args()

for split in ("train", "val"):
    ds = CATUnitDataset(a.store, split)
    by_cat, w = ds.members_by_cat(), ds.member_weights_by_cat(0.3)
    is_cath = (ds.members.kind == "cath").to_numpy()
    n_cats = len(by_cat)
    shares, fixed_cats = [], 0
    draws = [set() for _ in range(n_cats)]
    for ep in range(a.sim_epochs):
        plan = build_epoch_plan(by_cat, ds.lengths, 8, [64, 128, 192, 256, 320, 384, 448, 512], 0, ep, 1, cluster_weights=w)
        got = [i for b in plan[0] for i in b]
        shares.append(float(is_cath[got].mean()))
    print(f"[{split}] sim: CATs {n_cats} | epochs {a.sim_epochs} | realised CATH share mean {np.mean(shares):.4f} (min {min(shares):.4f}, max {max(shares):.4f}) | members {len(ds)}", flush=True)
    only_one = sum(1 for g in by_cat if len(g) == 1)
    print(f"[{split}] CATs with a single query member: {only_one}", flush=True)

TR = dict(sse_types=[0, 1, 2], single_token_types=[0], element_types=[0, 1, 2], elem_features=True, max_topology_len=128, max_topology_he_len=96, sigma_frac=0.15, mutate_prob=0.3, type_mutate_prob=0.1, token_mask_prob=0.1, drop_prob=0.25, drop_ref_len_range=[14, 80], min_len=1)
chain = [GlobalRotationTransform(), ChainBreakPerResidueTransform(), DSSPTargetTransform(), ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01),
         CATPairReferenceTransform(os.path.join(a.store, "cat_pair_index.pt"), usalign=os.environ["T2CAT_USALIGN"], seed=0, **TR)]
dm = CATPairLightningDataModule(a.store, cath_draw_prob=0.3, transforms=chain, batch_size=4, num_workers=4, epoch_batch_plan=True,
                                epoch_batch_plan_len_edges=[64, 128, 192, 256, 320, 384, 448, 512], cluster_sampler_seed=0)
dm.setup("fit")
progress = SimpleNamespace(current=SimpleNamespace(processed=0))
dm.trainer = SimpleNamespace(current_epoch=0, fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=progress)), reload_dataloaders_every_n_epochs=0)
for split, dl in (("train", dm.train_dataloader()), ("val", dm.val_dataloader())):
    kind = dl.dataset.members.set_index("member_id").kind
    miss, cov, lens, n, kinds, ids = 0, [], [], 0, Counter(), []
    t0 = time.time()
    for bi, b in enumerate(dl):
        if bi >= a.batches:
            break
        n += int(b["residue_type"].shape[0])
        lens += [int(x) for x in b["mask"].sum(1)] if "mask" in b else []
        miss += int(b["topology_missing_ref"].sum()) if "topology_missing_ref" in b else 0
        cov += [float((b["ref_align_target"][j] >= 0).float().mean()) for j in range(b["ref_align_target"].shape[0])]
        for pid in b["id"]:
            kinds[kind[pid]] += 1
            ids.append(pid)
    dt = time.time() - t0
    print(f"[{split}] real loader: batches {min(a.batches, bi + 1)} | items {n} | {n / dt:.2f} items/s | missing-reference flags {miss} | aligned fraction min/median/max {min(cov):.2f}/{np.median(cov):.2f}/{max(cov):.2f} | sources {dict(kinds)} | CATH share {kinds['cath'] / max(n, 1):.3f}", flush=True)
    if split == "val":
        first = ids
dl = dm.val_dataloader()
again = []
for bi, b in enumerate(dl):
    if bi >= a.batches:
        break
    again += list(b["id"])
print("[val] fixed set: member ids of two passes identical (as sets, first", len(first), "items):", sorted(first) == sorted(again[:len(first)]) if len(again) >= len(first) else "second pass shorter", flush=True)
