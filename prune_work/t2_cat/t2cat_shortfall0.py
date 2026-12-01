"""Per-CAT unit counts of CATH (deduplicated) + TED (v6-filtered), before clustering and before any split: how many CATs are short of 64, with and without the 44 regenerated test CATs."""
import numpy as np
import pandas as pd

D = "/home/gridsan/cou/t2cat_data"
c = pd.read_csv(f"{D}/cath_unit_cat_counts.tsv", sep="\t").rename(columns={"n_units": "cath"}).set_index("cat")
t = pd.read_csv(f"{D}/ted_units/ted_cat_counts.tsv", sep="\t").rename(columns={"n_units": "ted"}).set_index("cat")
m = c.join(t, how="outer").fillna(0).astype(np.int64)
m["total"] = m.cath + m.ted
test = {x.strip() for x in open(f"{D}/strict_test_cats_regen.txt") if x.strip()}
m["test"] = m.index.isin(test)
m.to_csv(f"{D}/cat_counts_union.tsv", sep="\t")
print(f"CATs in the union {len(m)} (CATH {len(c)}, TED {len(t)}, both {int(((m.cath > 0) & (m.ted > 0)).sum())})")
for name, sub in [("all CATs", m), ("excluding the 44 regenerated test CATs", m[~m.test])]:
    sh = sub[sub.total < 64]
    print(f"{name}: {len(sub)} CATs | < 64 units: {len(sh)} | units to fill to 64 (sum of 64 - total): {int((64 - sh.total).sum())} | single-unit CATs: {int((sub.total == 1).sum())} | CATH-only CATs {int(((sub.cath > 0) & (sub.ted == 0)).sum())}")
print("total quantiles 0/5/25/50/75/100:", np.percentile(m.total, [0, 5, 25, 50, 75, 100]).tolist())
print("shortest CATs:\n", m.sort_values("total").head(12).to_string())
