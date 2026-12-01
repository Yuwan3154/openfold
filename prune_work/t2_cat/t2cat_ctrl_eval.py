"""UNEDITED-control result: breaks / gate pass rates of the sampler on the unedited native of the hard units (rewind 125 and 100), versus the same units edited (round 1 rewind 125, round 2b rewind 100)."""
import glob

import numpy as np
import pandas as pd

G = "/home/gridsan/cou/t2cat_gen"
C = f"{G}/ctrl_unedited"
units = [l.strip() for l in open(f"{C}/units.txt")]
src = {"125": [f"{G}/fill_r1", f"{G}/fill_rounds/val_r1", f"{G}/fill_rounds/val_r1rest"], "100": [f"{G}/fill_rounds/train_r2b", f"{G}/fill_rounds/val_r2b"]}
for rw in ("125", "100"):
    rows = []
    for f in glob.glob(f"{C}/templates_rw{rw}/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        m = pd.read_csv(f, usecols=["n_broken", "pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all", "tm_native", "L"])
        rows.append(m.assign(unit=uid))
    c = pd.concat(rows)
    ed = []
    for d in src[rw]:
        for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
            uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
            if uid in set(c.unit):
                ed.append(pd.read_csv(f, usecols=["n_broken", "pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all"]).assign(unit=uid))
    e = pd.concat(ed)
    pc, pe = c.groupby("unit").n_broken.mean(), e.groupby("unit").n_broken.mean()
    j = pd.concat([pc.rename("unedited"), pe.rename("edited")], axis=1).dropna()
    print(f"== rewind {rw}: units {c.unit.nunique()} | UNEDITED draws {len(c)}: pass_tm {c.pass_tm.mean():.3f} bond {c.pass_bond.mean():.3f} loop {c.pass_loop.mean():.3f} break {c.pass_break.mean():.3f} all {c.pass_all.mean():.3f} | mean n_broken {c.n_broken.mean():.2f} median {c.n_broken.median():.0f}")
    print(f"   EDITED same units: draws {len(e)}: break {e.pass_break.mean():.3f} all {e.pass_all.mean():.3f} mean n_broken {e.n_broken.mean():.2f}")
    print(f"   per-unit mean n_broken, unedited vs edited: Spearman {j.unedited.corr(j.edited, method='spearman'):.2f}; units with unedited mean <= 1: {int((j.unedited <= 1).sum())} of {len(j)}; edited mean <= 1: {int((j.edited <= 1).sum())}")
