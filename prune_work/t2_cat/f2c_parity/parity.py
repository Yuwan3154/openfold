"""Frame2ConFind precision parity (user RAW 466 item 4): recompute the stored T8 maps on a SuperCloud V100 in fp16 / fp32 / bf16 (bf16 only if the GPU supports it) and compare. A: natives vs the stored float16 probability maps (winner checkpoint, Engaging); B: T8 template maps (stored thresholded bits) from the T8 pack; C: effect on the downstream element rows (topology_row on stored vs recomputed maps). Noise floor: every dtype vs fp32. Reports min / median / max and the sample size of each check."""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from proteinfoundation.utils.dssp_utils import compute_dssp_target
from proteinfoundation.utils.precompute_frame2confind_maps import _collate_items, _graph_to_f2s_item
from proteinfoundation.utils.precompute_synthetic_topology_index import CONFIND_THRESHOLD, PRO_IDX, _f2c_inputs, topology_row
from proteinfoundation.utils.t2_pack_reader import TemplatePack

ap = argparse.ArgumentParser()
ap.add_argument("--sample", required=True)
ap.add_argument("--pack", required=True)
ap.add_argument("--meta", required=True, help="t8_meta.json (element types, loop axis, min_len)")
ap.add_argument("--f2c-parent", required=True)
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--batch", type=int, required=True, help="entries per forward (T8 native check and the index build: 8)")
ap.add_argument("--n-rows", type=int, required=True, help="template chains for the element-row check")
ap.add_argument("--max-draws", type=int, required=True, help="template draws per chain in check B")
ap.add_argument("--out", required=True)
a = ap.parse_args()

sys.path.insert(0, os.path.expanduser(a.f2c_parent))
from Frame2ConFind.inference.api import Frame2ConFindPredictor

meta = json.load(open(a.meta))
ELEM, LOOP, MIN_LEN = tuple(int(t) for t in meta["element_types"]), meta["loop_axis"], int(meta["min_len"])
DTYPES = ["fp32", "fp16"] + (["bf16"] if torch.cuda.is_bf16_supported() else [])
print("GPU", torch.cuda.get_device_name(0), "| dtypes run:", DTYPES, "| bf16 supported:", torch.cuda.is_bf16_supported(), flush=True)
pred = {d: Frame2ConFindPredictor(checkpoint=os.path.expanduser(a.checkpoint), amp_dtype=d, compile_model=False) for d in DTYPES}
sample = pd.read_csv(a.sample, sep="\t")
D = os.path.dirname(a.sample)


def cmp(p, q, L):
    """p, q: bool [L, L] contact sets."""
    return dict(jac=float((p & q).sum() / max(int((p | q).sum()), 1)), flips=float((p ^ q).sum() / L), dens=float(p.sum() / L))


def summ(name, rows, key, n_note=""):
    v = np.array([r[key] for r in rows], float)
    return f"{name:<46} n={len(v):<4} min {v.min():.4g} | p5 {np.percentile(v, 5):.4g} | median {np.median(v):.4g} | p95 {np.percentile(v, 95):.4g} | max {v.max():.4g}"


# ---- A: natives vs stored probabilities
items, refs, ids = [], [], []
for cid in sample.chain:
    g = torch.load(f"{D}/natives/{cid}.pt", map_location="cpu", weights_only=False)
    it = _graph_to_f2s_item(g)
    if it is None:
        continue
    items.append(it)
    refs.append(g.contact_map_confind.float())
    ids.append(cid)
order = sorted(range(len(items)), key=lambda i: -items[i]["length"])
probs = {d: {} for d in DTYPES}
for d in DTYPES:
    for i in range(0, len(order), a.batch):
        chunk = [items[j] for j in order[i:i + a.batch]]
        col = _collate_items(chunk)
        pb = pred[d].predict_batch(col["x_f2s"], col["mask"]).float().cpu()
        for k, j in enumerate(order[i:i + a.batch]):
            L = items[j]["length"]
            probs[d][j] = pb[k, :L, :L]
resA = []
for j, cid in enumerate(ids):
    L = items[j]["length"]
    ref = refs[j]
    row = dict(chain=cid, L=L)
    for d in DTYPES:
        c = cmp(probs[d][j] >= CONFIND_THRESHOLD, ref >= CONFIND_THRESHOLD, L)
        row.update({f"{d}_vs_stored_jac": c["jac"], f"{d}_vs_stored_flips": c["flips"], f"{d}_vs_stored_maxdiff": float((probs[d][j] - ref).abs().max())})
        if d != "fp32":
            c2 = cmp(probs[d][j] >= CONFIND_THRESHOLD, probs["fp32"][j] >= CONFIND_THRESHOLD, L)
            row.update({f"{d}_vs_fp32_jac": c2["jac"], f"{d}_vs_fp32_flips": c2["flips"], f"{d}_vs_fp32_maxdiff": float((probs[d][j] - probs["fp32"][j]).abs().max())})
    row["stored_contacts_per_res"] = float((ref >= CONFIND_THRESHOLD).sum() / L)
    resA.append(row)
pd.DataFrame(resA).to_csv(f"{a.out}/parity_A_natives.tsv", sep="\t", index=False)
print("\n=== A: natives (stored float16 probability maps of the winner checkpoint) ===")
for sel_name, sel in (("all", lambda r: True), ("L > 300", lambda r: r["L"] > 300), ("L > 384", lambda r: r["L"] > 384)):
    sub = [r for r in resA if sel(r)]
    if not sub:
        continue
    print(f"-- subset {sel_name} (n={len(sub)})")
    for d in DTYPES:
        for k, lab in (("jac", "contact Jaccard"), ("flips", "flipped cells / residue"), ("maxdiff", "max |prob diff|")):
            print(summ(f"{d} vs STORED  {lab}", sub, f"{d}_vs_stored_{k}"))
    for d in DTYPES[1:]:
        for k, lab in (("jac", "contact Jaccard"), ("flips", "flipped cells / residue"), ("maxdiff", "max |prob diff|")):
            print(summ(f"{d} vs fp32 (noise floor) {lab}", sub, f"{d}_vs_fp32_{k}"))
    print(summ("stored contacts / residue", sub, "stored_contacts_per_res"))

# ---- B / C: T8 template maps (stored thresholded bits) from the T8 pack
pack = TemplatePack(a.pack)
maps_dir = f"{D}/maps"
resB, resC = [], []
n_rows_done = 0
for cid in sample[sample.has_template_maps == 1].chain:
    z = np.load(f"{maps_dir}/{cid}.npz")
    draws = [int(x) for x in z["draws"]]
    stored = {}
    for i, dr in enumerate(draws):
        L = int(z["L"][i])
        stored[dr] = np.unpackbits(z["packed"][int(z["byte_off"][i]):int(z["byte_off"][i + 1])], count=L * L).reshape(L, L).astype(bool)
    recs = [(dr, pack.get(cid, dr)) for dr in draws[:a.max_draws]]
    recs.sort(key=lambda x: -x[1]["atom_mask"].shape[0])
    new = {d: {} for d in DTYPES}
    inp = {}
    for d in DTYPES:
        for i in range(0, len(recs), a.batch):
            chunk = recs[i:i + a.batch]
            Lmax = max(int(rc["atom_mask"].shape[0]) for _, rc in chunk)
            full = torch.zeros(len(chunk), Lmax, 37, 3)
            amask = torch.zeros(len(chunk), Lmax, 37, dtype=torch.bool)
            for j, (_, rc) in enumerate(chunk):
                am = torch.from_numpy(rc["atom_mask"])
                L = int(am.shape[0])
                amask[j, :L] = am
                full[j, :L][am] = torch.from_numpy(rc["coords"]).float()
            xs, ms = zip(*(_f2c_inputs(full[j:j + 1], amask[j]) for j in range(len(chunk))))
            pb = pred[d].predict_batch(torch.cat(xs), torch.stack(ms)).float().cpu()
            for j, (dr, rc) in enumerate(chunk):
                L = int(rc["atom_mask"].shape[0])
                new[d][dr] = (pb[j, :L, :L] >= CONFIND_THRESHOLD).numpy()
    for dr, rc in recs:
        L = int(rc["atom_mask"].shape[0])
        row = dict(chain=cid, draw=dr, L=L)
        for d in DTYPES:
            c = cmp(new[d][dr], stored[dr], L)
            row.update({f"{d}_vs_stored_jac": c["jac"], f"{d}_vs_stored_flips": c["flips"]})
            if d != "fp32":
                c2 = cmp(new[d][dr], new["fp32"][dr], L)
                row.update({f"{d}_vs_fp32_jac": c2["jac"], f"{d}_vs_fp32_flips": c2["flips"]})
        resB.append(row)
    if n_rows_done < a.n_rows:  # C: element rows from the first draw of this chain
        dr, rc = recs[0]
        L = int(rc["atom_mask"].shape[0])
        am = torch.from_numpy(rc["atom_mask"])
        full = torch.zeros(L, 37, 3)
        full[am] = torch.from_numpy(rc["coords"]).float()
        aat = torch.from_numpy(rc["aatype"]).long()
        dssp = compute_dssp_target(full[None], am[:, 1][None], coord_mask=am[None], coord_layout="atom37", donor_mask=(aat != PRO_IDX)[None])
        if dssp is None:
            continue
        dssp = dssp[0]
        base = topology_row(torch.from_numpy(stored[dr]).float(), full, am, dssp, MIN_LEN, element_types=ELEM, loop_axis=LOOP)
        for d in DTYPES:
            got = topology_row(torch.from_numpy(new[d][dr]).float(), full, am, dssp, MIN_LEN, element_types=ELEM, loop_axis=LOOP)
            if base is None or got is None:
                resC.append(dict(chain=cid, draw=dr, L=L, dtype=d, none=int(base is None) + int(got is None)))
                continue
            fb = np.frombuffer(base[3], np.float16).astype(np.float32)
            fg = np.frombuffer(got[3], np.float16).astype(np.float32)
            resC.append(dict(chain=cid, draw=dr, L=L, dtype=d, none=0, runs_equal=int(list(base[0]) == list(got[0])), n_runs=len(base[0]), ref_bytes_equal=int(base[1] == got[1]),
                             elem_equal=int(np.array_equal(base[5], got[5])), feat_len_equal=int(fb.size == fg.size), feat_maxdiff=float(np.abs(fb - fg).max()) if fb.size == fg.size else float("nan"),
                             feat_frac_changed=float((fb != fg).mean()) if fb.size == fg.size else float("nan")))
        n_rows_done += 1
pd.DataFrame(resB).to_csv(f"{a.out}/parity_B_templates.tsv", sep="\t", index=False)
pd.DataFrame(resC).to_csv(f"{a.out}/parity_C_rows.tsv", sep="\t", index=False)
print("\n=== B: T8 template maps (stored thresholded, bf16 on Engaging) vs recomputed ===")
for sel_name, sel in (("all", lambda r: True), ("L > 300", lambda r: r["L"] > 300)):
    sub = [r for r in resB if sel(r)]
    if not sub:
        continue
    print(f"-- subset {sel_name} (n={len(sub)} maps, {len({r['chain'] for r in sub})} chains)")
    for d in DTYPES:
        for k, lab in (("jac", "contact Jaccard"), ("flips", "flipped cells / residue")):
            print(summ(f"{d} vs STORED  {lab}", sub, f"{d}_vs_stored_{k}"))
    for d in DTYPES[1:]:
        for k, lab in (("jac", "contact Jaccard"), ("flips", "flipped cells / residue")):
            print(summ(f"{d} vs fp32 (noise floor) {lab}", sub, f"{d}_vs_fp32_{k}"))
print("\n=== C: downstream element rows (topology_row on stored vs recomputed map; one draw per chain) ===")
for d in DTYPES:
    sub = [r for r in resC if r["dtype"] == d]
    ok = [r for r in sub if r["none"] == 0]
    print(f"-- {d}: n={len(sub)} chains, {len(sub) - len(ok)} with a None row")
    if ok:
        for k in ("runs_equal", "ref_bytes_equal", "elem_equal", "feat_len_equal"):
            print(f"   {k}: {sum(r[k] for r in ok)} of {len(ok)}")
        print(summ("   structural/pair feature max |diff| (fp16 bytes)", [r for r in ok if r["feat_len_equal"]], "feat_maxdiff"))
        print(summ("   fraction of feature values changed", [r for r in ok if r["feat_len_equal"]], "feat_frac_changed"))
