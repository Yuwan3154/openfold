"""Units of the CATs with < 64 units (union of CATH and TED): the base entries of the synthetic fill. Writes ~/t2cat_data/short_cat_units.tsv."""
import sys

import pandas as pd

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
cnt = pd.read_csv(f"{D}/cat_counts_union.tsv", sep="\t")
short = set(cnt[cnt.total < 64].cat)
con = duckdb.connect()
con.register("short", pd.DataFrame({"cat": sorted(short)}))
ted = con.execute(f"select cat, 'ted' as source, unit_id, kind, af_id, chopping, nres_dom, parent_nres, case when kind = 'chain' then parent_nres else nres_dom end as n_res from read_parquet('{D}/ted_units/ted_annot.parquet') where cat in (select cat from short)").df()
cath = pd.read_csv(f"{D}/cath_unit_annotations.tsv.gz", sep="\t")
cath = cath[cath.cat.isin(short) & (cath.n_found > 0)]
idx = pd.read_csv(f"{D}/cath_units_index.tsv.gz", sep="\t").set_index("unit_id")
seg = pd.read_csv(f"{D}/cath_v440_domains.tsv.gz", sep="\t", usecols=["domain_id", "segments"]).set_index("domain_id").segments
cath = cath.assign(source="cath", kind=cath.unit_id.map(idx.kind), af_id=None, chopping=cath.domain_id.map(seg), nres_dom=cath.n_found, parent_nres=cath.unit_id.map(idx.parent_len), n_res=cath.unit_id.map(idx.n_res))
cols = ["cat", "source", "unit_id", "kind", "af_id", "chopping", "nres_dom", "parent_nres", "n_res"]
out = pd.concat([ted[cols], cath[cols]], ignore_index=True)
out.to_csv(f"{D}/short_cat_units.tsv", sep="\t", index=False)
print(f"short CATs {len(short)} | annotation rows {len(out)} (ted {len(ted)}, cath {len(cath)}) | distinct units {out.unit_id.nunique()} | multi-CAT units {int((out.groupby('unit_id').cat.nunique() > 1).sum())}")
print("per-CAT unit counts (short CATs):", out.groupby("cat").unit_id.nunique().describe().to_dict())
print("n_res quantiles 0/50/100:", out.n_res.quantile([0, 0.5, 1]).tolist())
