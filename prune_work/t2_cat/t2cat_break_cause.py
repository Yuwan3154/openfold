"""Why do some base units break under the sampler? Per-unit rewind-125 break statistics (round 1, unedited-or-edited draws; the whole fill population) against: length, source / experimental method (NMR, X-ray, EM, AFDB), CAT size (rarity), native secondary structure (biotite P-SEA on CA), native CA-CA gaps and amino-acid composition. Also: dataset counts if NMR entries were excluded."""
import glob
import os
import sys

import numpy as np
import pandas as pd
from biotite.structure import AtomArray, Atom, annotate_sse
from scipy.stats import spearmanr

sys.path.insert(0, "/home/gridsan/cou/t2cat_gen/pylibs")
import duckdb

D = "/home/gridsan/cou/t2cat_data"
G = "/home/gridsan/cou/t2cat_gen"
fu = pd.read_csv(f"{D}/fill_units.tsv", sep="\t", dtype=str, keep_default_na=False)
fu["n_res"] = fu.n_res.astype(int)
st = pd.read_csv(f"{D}/fill_final_status.tsv", sep="\t")
short = {(r.cat, r.split) for r in st[st.short > 0].itertuples()}
fu["hard"] = [any((c, sp) in short for c in cats.split(";")) for cats, sp in zip(fu.cats, fu.split)]

meth = pd.concat([pd.read_csv(f, sep="\t", names=["pdb", "method", "res"]) for f in sorted(glob.glob(f"{D}/methods/m*.tsv"))]).drop_duplicates("pdb")
fu["pdb"] = fu.unit_id.str[:4].str.lower()
fu = fu.merge(meth[["pdb", "method"]], on="pdb", how="left")
fu["method"] = np.where(fu.src == "ted", "AFDB", fu.method.fillna("NA"))
fu["cls"] = fu.method.map(lambda m: "NMR" if "NMR" in m else ("EM" if "ELECTRON MICROSCOPY" in m else ("X-ray" if "X-RAY" in m or "NEUTRON" in m else m)))

dirs = {}
for d in ["fill_r1", "fill_rounds/val_r1", "fill_rounds/val_r1rest"]:
    for f in glob.glob(f"{G}/{d}/out_b*_s*/templates/*/*.metrics.csv"):
        uid = f.rsplit("/", 1)[-1][:-len(".metrics.csv")]
        dirs.setdefault(uid, []).append(f)
rows = []
for uid, fs in dirs.items():
    m = pd.concat([pd.read_csv(f, usecols=["n_broken", "L", "pass_break", "pass_tm", "pass_all"]) for f in fs])
    rows.append((uid, len(m), m.n_broken.mean(), (m.n_broken / m.L).mean(), m.pass_break.mean(), m.pass_tm.mean(), m.pass_all.mean()))
b = pd.DataFrame(rows, columns=["unit_id", "draws", "mean_broken", "rate", "pass_break", "pass_tm", "pass_all"])
u = fu.merge(b, on="unit_id", how="inner")
print("units with r1 draws:", len(u), "of", len(fu))

nat = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{D}/natives_fill/*/*.npz")}
AA = "ACDEFGHIKLMNPQRSTVWY"
feat = []
feat_sse = []
for uid in u.unit_id:
    z = np.load(nat[uid])
    coords, mask, seq = z["coords"], z["mask"], str(z["sequence"])
    ca = coords[:, 1]
    step = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    arr = AtomArray(len(ca))
    arr.coord = ca
    arr.atom_name[:] = "CA"
    arr.res_id[:] = np.arange(len(ca))
    arr.element[:] = "C"
    arr.chain_id[:] = "A"
    arr.hetero[:] = False
    sse = annotate_sse(arr)
    feat_sse.extend(sse.tolist()[:50])
    comp = [seq.count(a) / len(seq) for a in AA]
    feat.append([float((step > 4.0).sum()), float((sse == "a").mean()), float((sse == "b").mean()), float((sse == "c").mean())] + comp)
F = pd.DataFrame(feat, columns=["native_gaps", "helix", "strand", "coil"] + [f"f_{a}" for a in AA])
u = pd.concat([u.reset_index(drop=True), F], axis=1)
u["gaps_per_res"] = u.native_gaps / u.n_res

print("sse symbols:", pd.Series(feat_sse).value_counts().to_dict())
print("\n== per-class summary (all fill units, rewind-125 round 1) ==")
print(u.groupby("cls").agg(units=("unit_id", "size"), hard_frac=("hard", "mean"), median_len=("n_res", "median"), mean_broken=("mean_broken", "mean"), rate=("rate", "mean"), pass_break=("pass_break", "mean"), pass_tm=("pass_tm", "mean"), pass_all=("pass_all", "mean"), gaps_per_res=("gaps_per_res", "mean")).round(3).to_string())
print("\n== hard vs other units ==")
print(u.groupby("hard").agg(units=("unit_id", "size"), median_len=("n_res", "median"), mean_broken=("mean_broken", "mean"), rate=("rate", "mean"), pass_break=("pass_break", "mean"), helix=("helix", "mean"), strand=("strand", "mean"), coil=("coil", "mean"), gaps_per_res=("gaps_per_res", "mean"), nmr_frac=("cls", lambda s: (s == "NMR").mean())).round(3).to_string())
print("\n== Spearman of per-unit mean break rate (breaks/residue) / pass_break with features ==")
for c in ["n_res", "native_gaps", "gaps_per_res", "helix", "strand", "coil"] + [f"f_{a}" for a in AA]:
    print(f"{c:>13}: rate {spearmanr(u[c], u.rate)[0]:+.2f} | pass_break {spearmanr(u[c], u.pass_break)[0]:+.2f}")
con = duckdb.connect()
cs = con.execute(f"select cat, n_train, n_val from read_csv('{D}/split/cat_split_counts.tsv', delim='\t', header=true)").df().set_index("cat")
u["cat_n"] = [min(cs.loc[c, "n_train" if sp == "train" else "n_val"] for c in cats.split(";") if c in cs.index) for cats, sp in zip(u.cats, u.split)]
print("\nSpearman rate vs smallest CAT-split size (fold rarity):", round(spearmanr(u.cat_n, u.rate)[0], 2), "| pass_break:", round(spearmanr(u.cat_n, u.pass_break)[0], 2))
print("mean break rate by length bin:\n", u.groupby(pd.cut(u.n_res, [0, 50, 100, 150, 200, 300, 400, 512])).agg(units=("unit_id", "size"), rate=("rate", "mean"), pass_break=("pass_break", "mean"), mean_broken=("mean_broken", "mean")).round(3).to_string())
print("mean break rate by coil-fraction quartile:\n", u.groupby(pd.qcut(u.coil, 4, duplicates="drop")).agg(units=("unit_id", "size"), rate=("rate", "mean"), pass_break=("pass_break", "mean")).round(3).to_string())
print("mean break rate by native-gap presence:\n", u.groupby(u.native_gaps > 0).agg(units=("unit_id", "size"), rate=("rate", "mean"), pass_break=("pass_break", "mean")).round(3).to_string())
u.to_csv(f"{D}/break_cause_units.tsv", sep="\t", index=False)

print("\n== dataset counts with / without NMR (CATH side; current split, before the blocking re-split) ==")
con.execute(f"create table sp as select * from read_parquet('{D}/split/unit_split.parquet')")
con.execute(f"create table ann as select 'cath' as src, unit_id, cat from read_csv('{D}/cath_unit_annotations.tsv.gz', delim='\t', header=true, compression='gzip') where n_found > 0 union all select 'ted', unit_id, cat from read_parquet('{D}/ted_units/ted_annot.parquet')")
mt = meth[meth.method.str.contains("NMR")].pdb.tolist()
con.register("nmr", pd.DataFrame({"pdb": mt}))
con.execute("create table isnmr as select distinct unit_id from ann where src = 'cath' and lower(substr(unit_id, 1, 4)) in (select pdb from nmr)")
print("units by split, all vs NMR:")
print(con.execute("select s.split, count(*) as units, sum(case when n.unit_id is not null then 1 else 0 end) as nmr_units from sp s left join isnmr n on s.unit_id = n.unit_id and s.src = 'cath' group by 1 order by 1").df().to_string())
for lab, cond in (("with NMR", "true"), ("without NMR", "n.unit_id is null")):
    df = con.execute(f"""select a.cat, s.split, count(distinct a.src || a.unit_id) as n from ann a join sp s on a.src = s.src and a.unit_id = s.unit_id left join isnmr n on a.unit_id = n.unit_id and a.src = 'cath'
      where s.split in ('train', 'val') and {cond} group by 1, 2""").df()
    for sp, g in df.groupby("split"):
        print(f"{lab:>12} {sp:>5}: CATs {len(g)}, CATs < 64 members {int((g.n < 64).sum())}, fill need (sum 64-n) {int((64 - g.n[g.n < 64]).sum())}")
