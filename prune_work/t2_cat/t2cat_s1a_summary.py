"""Distribution of per-CAT TED counts from S1a cat_counts.tsv (tiny file)."""
import numpy as np
import pandas as pd

d = pd.read_csv("/orcd/compute/so3/002/chenxi/t2_cat/s1a/cat_counts.tsv", sep="\t", header=None, names=["cat", "n", "mean_len"])
n = d.n.to_numpy()
print("CATs", len(d), "total domains", n.sum())
for t in (64, 1000, 10_000, 100_000, 1_000_000):
    print(f"CATs with < {t}: {(n < t).sum()}")
print("quantiles 0/25/50/75/100", np.percentile(n, [0, 25, 50, 75, 100]))
print("share of domains in the 20 largest CATs", n[np.argsort(-n)[:20]].sum() / n.sum())
print(d.sort_values("n", ascending=False).head(5).to_string(index=False))
