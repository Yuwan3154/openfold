"""Experimental method (and resolution) per PDB entry from one mmCIF tar.zst shard: text regex on the header, no full parse."""
import argparse
import re
import subprocess
import tarfile

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

METHOD = re.compile(rb"^_exptl\.method\s+(?:'([^'\n]*)'|\"([^\"\n]*)\"|(\S[^\n]*))", re.M)
RES = re.compile(rb"^_refine\.ls_d_res_high\s+(\S+)", re.M)

proc = subprocess.Popen(["zstd", "-dc", a.shard], stdout=subprocess.PIPE)
n = 0
with open(a.out, "w") as fo, tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
    for m in tf:
        if not m.isfile():
            continue
        raw = tf.extractfile(m).read()
        mm = METHOD.search(raw)
        method = next(g for g in mm.groups() if g is not None).decode() if mm else "NA"
        r = RES.search(raw)
        fo.write(f"{m.name[:4].lower()}\t{method}\t{r.group(1).decode() if r else 'NA'}\n")
        n += 1
proc.stdout.close()
assert proc.wait() == 0, "zstd failed"
assert n > 0
print("entries", n)
