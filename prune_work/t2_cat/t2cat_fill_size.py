"""Size the next fill round from the evaluation of the previous rounds: per still-short group p_g = (passing / drawn) of the calibration round over its base units; d_g = min(cap, ceil(short / (n_units * p_g))), or --zero-draws per unit when p_g = 0; a unit takes the largest d of its short groups. Writes a fill_units-format table."""
import argparse

import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
ap = argparse.ArgumentParser()
ap.add_argument("--eval-combined", required=True, help="fill_eval table over all rounds so far (short column)")
ap.add_argument("--eval-calib", required=True, help="fill_eval table over the calibration round only (passed, drawn columns)")
ap.add_argument("--split", required=True)
ap.add_argument("--cap", type=int, required=True, help="max draws per unit (user top-up cap 1,024)")
ap.add_argument("--zero-draws", type=int, required=True, help="draws per unit for a group with no calibration pass (T8 rescue count 256)")
ap.add_argument("--out", required=True)
ap.add_argument("--units", default=f"{D}/fill_units.tsv")
a = ap.parse_args()
comb = pd.read_csv(a.eval_combined, sep="\t")
cal = pd.read_csv(a.eval_calib, sep="\t")[["cat", "passed", "drawn"]].rename(columns={"passed": "cal_pass", "drawn": "cal_drawn"})
g = comb[comb.short > 0].merge(cal, on="cat", how="left")
g["p"] = g.cal_pass / g.cal_drawn.replace(0, np.nan)
g["d"] = np.where(g.p > 0, np.minimum(a.cap, np.ceil(g.short / (g.n_units * g.p))), a.zero_draws).astype(int)
fu = pd.read_csv(a.units, sep="\t")
fu = fu[fu.split == a.split].copy()
dmap = dict(zip(g.cat, g.d))
fu["d"] = [max([dmap[c] for c in cs.split(";") if c in dmap] or [0]) for cs in fu.cats]
fu = fu[fu.d > 0]
fu.to_csv(a.out, sep="\t", index=False)
g.to_csv(a.out + ".groups", sep="\t", index=False)
print(f"short groups {len(g)} (zero calibration pass: {int((g.p.fillna(0) == 0).sum())}) | base units {len(fu)} | planned draws {int(fu.d.sum())} | d quantiles 0/50/95/100 {fu.d.quantile([0, .5, .95, 1]).tolist()} | p_g quantiles 5/50/95 {g.p.dropna().quantile([.05, .5, .95]).round(3).tolist()}")
