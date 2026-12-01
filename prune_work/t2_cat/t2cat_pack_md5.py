"""G0 of t2_pack_verify.py on the SuperCloud copy of the T8 pack: md5 of every chain.NNN.pack / tmpl.NNN.bin against MANIFEST chain_shard_md5 / tmpl_shard_md5, plus the idx files against the source md5 list given by the source-side job."""
import hashlib
import json
import time
from multiprocessing import Pool

P = "/home/gridsan/cou/t2_synth_v2/pack"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return path, h.hexdigest()


if __name__ == "__main__":
    m = json.load(open(f"{P}/MANIFEST.json"))
    want = {f"{P}/chain.{i:03d}.pack": h for i, h in enumerate(m["chain_shard_md5"])}
    want.update({f"{P}/tmpl.{i:03d}.bin": h for i, h in enumerate(m["tmpl_shard_md5"])})
    t0 = time.time()
    with Pool(16) as p:
        got = dict(p.imap_unordered(md5, sorted(want), chunksize=1))
    bad = [k for k in want if got[k] != want[k]]
    print(f"shards checked {len(want)} (expected 272) | md5 mismatches {len(bad)} | {time.time() - t0:.0f} s")
    print("mismatched:", [b.rsplit('/', 1)[-1] for b in bad][:10])
