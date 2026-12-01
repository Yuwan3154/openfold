"""Blocked units = ProteinEBM rule: nident / min(len) > 0.4 for a hit between a blocking target and a unit; nident = fident x alnlen from the mmseqs alignment."""
import pandas as pd

B = "/home/gridsan/cou/t2cat_data/block"
cols = ["query", "target", "fident", "alnlen", "qlen", "tlen", "qcov", "tcov", "evalue", "bits"]
h = pd.read_csv(f"{B}/hits.tsv", sep="\t", names=cols)
h["id2"] = h.fident * h.alnlen / h[["qlen", "tlen"]].min(axis=1)
b = h[h.id2 > 0.4].copy()
b["src"] = b.target.str.split("|").str[0]
b["unit_id"] = b.target.str.split("|").str[1]
u = b[["src", "unit_id"]].drop_duplicates()
u.to_csv(f"{B}/blocked_units.tsv", sep="\t", index=False)
b["kind"] = b["query"].str.split("|").str[0]
print("hits", len(h), "| hits with id2 > 0.4:", len(b), "| blocked units:", len(u), "| distinct targets with a hit:", b["query"].nunique(), "of", h["query"].nunique())
print(b.groupby("kind").agg(hits=("target", "size"), units=("target", "nunique"), targets=("query", "nunique")).to_string())
print(u.groupby("src").size().to_string())
