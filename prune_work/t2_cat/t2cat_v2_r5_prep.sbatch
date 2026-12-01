#!/bin/bash
#SBATCH -J t2cat_v2r5prep
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/v2r5prep_%j.out
# round 5 (user RAW 483): only the groups 1-2 templates short (val 1.10.3170, val 1.25.20); calibration = round 4 alone; same sizing rules (cap 1,024, zero-pass 1,024)
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
V=$D/split_v2
G=/home/gridsan/cou/t2cat_gen
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
S=val
$P $D/t2cat_fill_eval.py --split $S --rounds $G/fill_v2_r4 --units $V/fill_units_v2.tsv --groups $V/fill_groups_v2.tsv --out $V/fill_eval_v2_r4only_$S.tsv || exit 1
$P $D/t2cat_fill_size.py --eval-combined $V/fill_eval_v2_r1234_$S.tsv --eval-calib $V/fill_eval_v2_r4only_$S.tsv --split $S --cap 1024 --zero-draws 1024 --units $V/fill_units_v2.tsv --out $V/fill_units_v2_r5_all.tsv || exit 1
$P - <<PY
import pandas as pd
u = pd.read_csv("$V/fill_units_v2_r5_all.tsv", sep="\t")
keep = u[u.cats.apply(lambda c: bool({"1.10.3170", "1.25.20"} & set(c.split(";"))))]
keep.to_csv("$V/fill_units_v2_r5.tsv", sep="\t", index=False)
print(keep[["unit_id", "d", "cats", "n_res"]].to_string(index=False))
PY
$P $D/t2cat_fill_buckets.py --shards 8 --units $V/fill_units_v2_r5.tsv --natives-dir $D/natives_fill --out $G/fill_v2_r5 || exit 1
exit 0
