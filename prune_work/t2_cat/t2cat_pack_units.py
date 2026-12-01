"""S6/S8 packaging: the unit store (datasets/cat_unit_store.py layout) of the CAT-topology regime from the unit tables.

Entries = real units (store=1 rows of --units; arrays from the CATH extraction shards, the TED extraction shards (t2cat_ted_extract) or, when present, the native-format npz of t2cat_make_natives) and accepted synthetic templates (fill inventories, pass_all). Members = (entry, CAT, domain):
  CATH whole-chain unit : one member per CATH domain of the chain, residues = those with (auth_num, ins) inside the domain's
                          segments (the extractor's rule); CATH domain-cut unit: the whole unit
  TED whole-chain unit  : one member per TED domain, residues = residue_pdb_idx inside the chopping; TED domain unit: whole
  synthetic template    : one member per (CAT, split) of its base unit (store=0 bases are fill bases that are not dataset
                          entries: only their domain positions are used); domain residues of the base member carried over
                          through orig_idx (an inserted residue joins a domain iff both its flanking surviving native residues
                          are in it); a single-domain base keeps the whole template
Two domains of one chain with the same CAT are two members (suffix #k). A member's split is its unit's split; only real units are
queries. Shards are written as soon as SHARD_ENTRIES entries are buffered (memory bounded).
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

ap = argparse.ArgumentParser()
ap.add_argument("--units", required=True, help="TSV with src (cath|ted), unit_id, split and an optional store column (default 1)")
ap.add_argument("--natives", default="/home/gridsan/cou/t2cat_data/natives_fill", help="native-format npz tree (<id[1:3]>/<id>.npz), used when a unit has a file there")
ap.add_argument("--ted-shards", default="/home/gridsan/cou/t2cat_data/ted_shards", help="t2cat_ted_extract.py outputs (tNN.npz)")
ap.add_argument("--cat-splits", default="", help="optional TSV with cat, split columns: keep only members in these (CAT, split) pools")
ap.add_argument("--fill-inventory", action="append", default=[], help="fill_inventory*.tsv.gz: synthetic templates to add (pass_all rows); repeatable")
ap.add_argument("--fill-groups", default="", help="optional TSV with cat, split: keep synthetic members only in these (CAT, split) pools")
ap.add_argument("--out", required=True)
ap.add_argument("--store-module", required=True, help="path of datasets/cat_unit_store.py")
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("cat_unit_store", a.store_module)
cus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cus)

D = "/home/gridsan/cou/t2cat_data"
AA = "ARNDCQEGHILKMFPSTWYV"
SEG_RE = re.compile(r"^(.):(-?\d+)([A-Za-z]?)-(-?\d+)([A-Za-z]?)$")
units = pd.read_csv(a.units, sep="\t").drop_duplicates(["src", "unit_id"])
if "store" not in units:
    units["store"] = 1
keep_pool = None
if a.cat_splits:
    cs = pd.read_csv(a.cat_splits, sep="\t")
    keep_pool = set(zip(cs["cat"], cs["split"]))

cidx = pd.read_csv(f"{D}/cath_units_index.tsv.gz", sep="\t").set_index("unit_id")
shard_json, shard_npz, cath_arr, ted_arr = {}, {}, {}, {}
ted_loc = {}
for f in sorted(glob.glob(f"{a.ted_shards}/t*.npz")):
    z = np.load(f)
    for row, uid in enumerate(z["unit_id"]):
        ted_loc[str(uid)] = (f, row)
print("TED shard units indexed:", len(ted_loc), flush=True)


def cath_ann(uid):
    sh = cidx.loc[uid, "shard"]
    if sh not in shard_json:
        shard_json[sh] = json.load(open(f"{D}/cath_units/{sh}.json"))["ann"]
    return shard_json[sh][uid]


def cath_keys(uid):
    sh, row = cidx.loc[uid, "shard"], int(cidx.loc[uid, "row"])
    if sh not in shard_npz:
        z = np.load(f"{D}/cath_units/{sh}.npz")
        shard_npz[sh] = (z["offsets"], z["auth_num"], z["auth_ins"])
    off, num, ins = shard_npz[sh]
    s, e = int(off[row]), int(off[row + 1])
    return [(int(n), chr(i) if i else "") for n, i in zip(num[s:e], ins[s:e])]


def cath_positions(uid, segments):
    keys = cath_keys(uid)
    ch = uid[4]
    segs = []
    for part in segments.split(";"):
        m = SEG_RE.match(part)
        assert m, part
        segs.append((m.group(1), (int(m.group(2)), m.group(3)), (int(m.group(4)), m.group(5))))
    return np.array([i for i, k in enumerate(keys) if any(c == ch and lo <= k <= hi for c, lo, hi in segs)], np.int64)


def flat_unit(z, row):
    off = z["offsets"]
    s, e = int(off[row]), int(off[row + 1])
    mask = z["atom_mask"][s:e]
    aoff = z["_aoff"]
    coords = np.zeros((e - s, 37, 3), np.float32)
    coords[mask] = z["coords"][aoff[s]:aoff[e]]
    return z["aatype"][s:e].astype(np.int8), z["auth_num"][s:e].astype(np.int32), mask, coords


def cached(cache, key, path):
    if key not in cache:
        raw = np.load(path)
        z = {k: raw[k] for k in raw.files}
        z["_aoff"] = np.concatenate([[0], np.cumsum(z["atom_mask"].sum(1))])
        cache.clear()  # one shard at a time: units are visited in shard order
        cache[key] = z
    return cache[key]


def unit_arrays(src, uid):
    """(aatype int8 [L], resnum int32 [L], mask [L,37] bool, coords [L,37,3] f32) or None."""
    p = f"{a.natives}/{uid[1:3]}/{uid}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return np.array([AA.index(c) for c in str(z["sequence"])], np.int8), z["residue_pdb_idx"].astype(np.int32), z["mask"], z["coords"].astype(np.float32)
    if src == "cath":
        r = cidx.loc[uid]
        return flat_unit(cached(cath_arr, r.shard, f"{D}/cath_units/{r.shard}.npz"), int(r.row))
    if uid not in ted_loc:
        return None
    f, row = ted_loc[uid]
    return flat_unit(cached(ted_arr, f, f), row)


ted_ids = units[units.src == "ted"].unit_id.tolist()
con = duckdb.connect()
con.register("ted_want", pd.DataFrame({"unit_id": ted_ids}))
ted_annot = con.execute(f"select a.unit_id, a.cat, a.chopping, a.kind from read_parquet('{D}/ted_units/ted_annot.parquet') a semi join ted_want w on a.unit_id = w.unit_id").df()
ted_by_unit = {u: g for u, g in ted_annot.groupby("unit_id")}


def chop_positions(chopping, rpi):
    keep = np.zeros(len(rpi), bool)
    for part in chopping.split("_"):
        lo, hi = (int(x) for x in re.match(r"^(-?\d+)-(-?\d+)$", part).groups())
        keep |= (rpi >= lo) & (rpi <= hi)
    return np.flatnonzero(keep)


os.makedirs(f"{a.out}/shards", exist_ok=True)
entries, members, buf, log = [], [], [], {"skipped_members_empty": 0, "units_no_arrays": 0, "units_no_member": 0, "members_filtered_pool": 0, "shards": 0}
real_members = {}  # unit_id -> [(cat, split, positions, L)] for the synthetic carry-over


def emit(entry, arrays):
    entry["shard"], entry["row"] = log["shards"], len(buf)
    entries.append(entry)
    buf.append(arrays)
    if len(buf) == cus.SHARD_ENTRIES:
        flush()


def flush():
    if buf:
        cus.write_shard(f"{a.out}/shards/s{log['shards']:04d}", list(buf))
        log["shards"] += 1
        buf.clear()


def add_member(eid, cat, split, role, pos):
    if keep_pool is not None and (cat, split) not in keep_pool:
        log["members_filtered_pool"] += 1
        return False
    if len(pos) == 0:
        log["skipped_members_empty"] += 1
        return False
    members.append(dict(member_id="", entry_id=eid, cat=cat, split=split, role=role, seg=cus.positions_to_seg(pos), n_dom=len(pos)))
    return True


def member_ids():
    seen = {}
    for m in members:
        if m["member_id"]:
            continue
        k = f"{m['entry_id']}@{m['cat']}"
        seen[k] = seen.get(k, -1) + 1
        m["member_id"] = k if seen[k] == 0 else f"{k}#{seen[k]}"


# visit the units in shard order so the one-shard caches are effective
def sort_key(r):
    if r.src == "cath":
        return (0, str(cidx.loc[r.unit_id, "shard"]) if r.unit_id in cidx.index else "~", r.unit_id)
    return (1, ted_loc[r.unit_id][0] if r.unit_id in ted_loc else "~", r.unit_id)


rows_sorted = sorted(units.itertuples(), key=sort_key)
for r in rows_sorted:
    got = unit_arrays(r.src, r.unit_id)
    if got is None:
        log["units_no_arrays"] += 1
        continue
    aat, rpi, mask, coords = got
    L = int(mask.shape[0])
    if r.src == "cath":
        ann = cath_ann(r.unit_id)
        whole = len(r.unit_id) == 5
        dom_pos = [(d["cat"], cath_positions(r.unit_id, d["segments"]) if whole else np.arange(L)) for d in ann]
    else:
        g = ted_by_unit[r.unit_id]
        dom_pos = [(c, chop_positions(ch, rpi) if kind == "chain" else np.arange(L)) for c, ch, kind in zip(g.cat, g.chopping, g.kind)]
    added = [add_member(r.unit_id, cat, r.split, "query", pos) for cat, pos in dom_pos] if r.store else [True] * len(dom_pos)
    if not any(added):
        log["units_no_member"] += 1
        continue
    if r.store:
        emit(dict(entry_id=r.unit_id, kind=r.src, src_unit=r.unit_id, n_res=L), dict(aatype=aat, resnum=rpi, mask=mask, coords=coords))
    real_members[r.unit_id] = [(cat, r.split, pos, L) for (cat, pos), ok in zip(dom_pos, added) if ok]

n_real = len(entries)
n_syn = 0
if a.fill_inventory:
    inv = pd.concat([pd.read_csv(p, sep="\t") for p in a.fill_inventory], ignore_index=True)
    inv = inv[inv.pass_all.astype(str) == "True"]
    group_set = None
    if a.fill_groups:
        groups = pd.read_csv(a.fill_groups, sep="\t")
        group_set = set(zip(groups["cat"], groups["split"]))
    inv = inv[inv.unit_id.isin(real_members)]
    for npz_path, g in inv.groupby("npz"):
        z = np.load(npz_path)
        draws = z["draw"].tolist()
        res_off, atom_off = z["res_offsets"], z["atom_offsets"]
        for r in g.itertuples():
            k = draws.index(int(r.draw))
            s, e = int(res_off[k]), int(res_off[k + 1])
            mask = z["atom_mask"][s:e]
            coords = np.zeros((e - s, 37, 3), np.float32)
            coords[mask] = z["coords"][int(atom_off[k]):int(atom_off[k + 1])]
            orig = z["orig_idx"][s:e]
            eid = f"{r.unit_id}#syn{int(r.draw)}"
            ok_any = False
            for cat, split, pos, L_base in real_members[r.unit_id]:
                if (group_set is not None and (cat, split) not in group_set) or split != r.split:
                    continue
                if len(pos) == L_base:
                    spos = np.arange(e - s)
                else:
                    inside = np.isin(orig, pos)
                    surv = orig >= 0
                    prev_in = np.maximum.accumulate(np.where(surv, np.arange(len(orig)), -1))
                    nxt = np.minimum.accumulate(np.where(surv, np.arange(len(orig)), len(orig))[::-1])[::-1]
                    flank = (prev_in >= 0) & (nxt < len(orig)) & inside[np.clip(prev_in, 0, None)] & inside[np.clip(nxt, None, len(orig) - 1)]
                    spos = np.flatnonzero(inside | (~surv & flank))
                ok_any |= add_member(eid, cat, split, "template", spos)
            if ok_any:
                emit(dict(entry_id=eid, kind="synthetic", src_unit=r.unit_id, n_res=e - s), dict(aatype=z["aatype"][s:e].astype(np.int8), resnum=np.arange(e - s, dtype=np.int32), mask=mask, coords=coords))
                n_syn += 1

flush()
member_ids()
ent = pd.DataFrame(entries)
ent.to_csv(f"{a.out}/entries.tsv", sep="\t", index=False)
mem = pd.DataFrame(members)
assert mem.entry_id.isin(set(ent.entry_id)).all()
mem[["member_id", "entry_id", "cat", "split", "role", "seg"]].to_csv(f"{a.out}/members.tsv", sep="\t", index=False)
print(f"entries {len(ent)} (real {n_real}, synthetic {n_syn}) | members {len(mem)} | roles {mem.role.value_counts().to_dict()} | splits {mem.split.value_counts().to_dict()} | CAT-split pools {mem.groupby(['cat', 'split']).ngroups}")
print("log", log)
print("members per entry: max", int(mem.groupby('entry_id').size().max()), "| entries with > 1 member", int((mem.groupby('entry_id').size() > 1).sum()))
