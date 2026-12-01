"""Which gate blocks the base units of the still-short groups? Per-gate pass rates of their draws by round (rewind), from the stage B metrics of every round."""
import glob

import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
G = "/home/gridsan/cou/t2cat_gen"
rounds = {("train", "r1"): f"{G}/fill_r1", ("train", "r2a"): f"{G}/fill_rounds/train_r2a", ("train", "r2b"): f"{G}/fill_rounds/train_r2b",
          ("val", "r1"): f"{G}/fill_rounds/val_r1", ("val", "r1rest"): f"{G}/fill_rounds/val_r1rest", ("val", "r2a"): f"{G}/fill_rounds/val_r2a", ("val", "r2b"): f"{G}/fill_rounds/val_r2b"}
st = pd.read_csv(f"{D}/fill_final_status.tsv", sep="\t")
short = st[st.short > 0]
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t")
rows = []
for (sp, rn), d in rounds.items():
    cats = set(short[short.split == sp].cat)
    units = {u for u, c in zip(fu[fu.split == sp].unit_id, fu[fu.split == sp].cats) if set(c.split(";")) & cats}
    for f in glob.glob(f"{d}/out_b*_s*/templates/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        if uid in units:
            m = pd.read_csv(f, usecols=["pass_tm", "pass_bond", "pass_loop", "pass_break", "pass_all", "tm_native", "n_broken"]).assign(split=sp, round=rn, unit=uid)
            rows.append(m)
m = pd.concat(rows)
g = m.groupby(["split", "round"]).agg(draws=("pass_all", "size"), units=("unit", "nunique"), tm=("pass_tm", "mean"), bond=("pass_bond", "mean"), loop=("pass_loop", "mean"), brk=("pass_break", "mean"), allp=("pass_all", "mean"), tm_median=("tm_native", "median")).round(3)
print("base units of the still-short groups only:")
print(g.to_string())
print("share of draws failing ONLY one gate (others passing), all rounds:", {c: round(float(((~m[c]) & m[[x for x in ['pass_tm', 'pass_bond', 'pass_loop', 'pass_break'] if x != c]].all(axis=1)).mean()), 3) for c in ["pass_tm", "pass_bond", "pass_loop", "pass_break"]})
print("tm_native < 0.4 share:", round(float((m.tm_native < 0.4).mean()), 3), "| > 0.9:", round(float((m.tm_native > 0.9).mean()), 3))
