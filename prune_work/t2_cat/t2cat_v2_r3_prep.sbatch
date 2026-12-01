#!/bin/bash
#SBATCH -J t2cat_v2r3prep
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/v2r3prep_%j.out
# rule-A fill, round 3 prep: calibration = round 2 alone (eval over fill_v2_r2), combined = r1 + r2; same sizing rules as round 2 (cap 1,024, zero-pass 256)
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
V=$D/split_v2
G=/home/gridsan/cou/t2cat_gen
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
for S in train val; do
  $P $D/t2cat_fill_eval.py --split $S --rounds $G/fill_v2_r2 --units $V/fill_units_v2.tsv --groups $V/fill_groups_v2.tsv --out $V/fill_eval_v2_r2only_$S.tsv || exit 1
  $P $D/t2cat_fill_size.py --eval-combined $V/fill_eval_v2_r1r2_$S.tsv --eval-calib $V/fill_eval_v2_r2only_$S.tsv --split $S --cap 1024 --zero-draws 256 --units $V/fill_units_v2.tsv --out $V/fill_units_v2_r3_$S.tsv || exit 1
done
{ head -1 $V/fill_units_v2_r3_train.tsv; tail -n +2 $V/fill_units_v2_r3_train.tsv; tail -n +2 $V/fill_units_v2_r3_val.tsv; } > $V/fill_units_v2_r3.tsv
$P $D/t2cat_fill_buckets.py --shards 8 --units $V/fill_units_v2_r3.tsv --natives-dir $D/natives_fill --out $G/fill_v2_r3 || exit 1
exit 0
