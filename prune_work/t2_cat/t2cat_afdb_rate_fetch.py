"""Rate-aware AFDB v6 PDB fetcher for ONE egress IP. The id list is cut into slices of --slice ids; a slice becomes <out>/<tag>_<k>.tar (written under a .part name and renamed when complete, so a restart redoes only unfinished slices). HTTP 429 -> sleep --backoff s and retry (AFDB per-IP token bucket: ~100-request burst, then ~1.3-2 files/s sustained, 429 for ~48 s once drained); 404 -> recorded in <tag>_missing.txt; other non-200 -> retried --retries times, then recorded in <tag>_failed.txt."""
import argparse
import http.client
import io
import os
import ssl
import tarfile
import threading
import time
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--threads", type=int, required=True)
ap.add_argument("--slice", type=int, required=True)
ap.add_argument("--backoff", type=float, required=True)
ap.add_argument("--retries", type=int, required=True)
ap.add_argument("--host", default="alphafold.ebi.ac.uk")
a = ap.parse_args()

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
ids = [l.strip() for l in open(a.ids) if l.strip()]
os.makedirs(a.out, exist_ok=True)
lock = threading.Lock()
stat = Counter()


def new_conn():
    return http.client.HTTPSConnection(a.host, timeout=60, context=ssl.create_default_context())


def fetch(conn, uid):
    for attempt in range(a.retries + 1):
        conn.request("GET", f"/files/{uid}-model_v6.pdb", headers={"User-Agent": UA, "Connection": "keep-alive"})
        r = conn.getresponse()
        body = r.read()
        if r.status == 200 and body.startswith((b"HEADER", b"TITLE", b"REMARK", b"MODEL", b"ATOM")):
            return 200, body
        with lock:
            stat[r.status] += 1
        if r.status == 404:
            return 404, b""
        if r.getheader("Connection") == "close":
            conn.close()
            conn = new_conn()
        time.sleep(a.backoff if r.status == 429 else 5)
        if r.status == 429:
            continue
    return -1, b""


def run_slice(k, sl):
    final = f"{a.out}/{a.tag}_{k:05d}.tar"
    if os.path.exists(final):
        return
    q, got, miss, fail = list(sl), [], [], []
    qlock = threading.Lock()

    def worker():
        conn = new_conn()
        while True:
            with qlock:
                if not q:
                    return
                uid = q.pop()
            code, body = fetch(conn, uid)
            with qlock:
                (got if code == 200 else miss if code == 404 else fail).append((uid, body) if code == 200 else uid)

    ts = [threading.Thread(target=worker) for _ in range(a.threads)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    with tarfile.open(final + ".part", "w") as tf:
        for uid, body in got:
            ti = tarfile.TarInfo(f"{uid}.pdb")
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
    os.rename(final + ".part", final)
    with open(f"{a.out}/{a.tag}_missing.txt", "a") as f:
        f.write("".join(f"{u}\n" for u in miss))
    with open(f"{a.out}/{a.tag}_failed.txt", "a") as f:
        f.write("".join(f"{u}\n" for u in fail))
    print(f"slice {k} ok {len(got)} missing {len(miss)} failed {len(fail)} statuses {dict(stat)} t={time.time() - T0:.0f}s", flush=True)


T0 = time.time()
for k in range(0, (len(ids) + a.slice - 1) // a.slice):
    run_slice(k, ids[k * a.slice:(k + 1) * a.slice])
print("done", len(ids), "ids", f"{time.time() - T0:.0f}s")
