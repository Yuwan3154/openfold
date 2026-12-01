#!/bin/bash
#SBATCH -J t2cat_v2r4prep
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/v2r4prep_%j.out
# rule-A fill, round 4 prep: calibration = round 3 alone (eval over fill_v2_r3), combined = r1+r2+r3; cap 1,024, zero-pass draws 1,024 (user RAW 475: capped at 1,024 per unit)
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
V=$D/split_v2
G=/home/gridsan/cou/t2cat_gen
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
for S in train val; do
  $P $D/t2cat_fill_eval.py --split $S --rounds $G/fill_v2_r3 --units $V/fill_units_v2.tsv --groups $V/fill_groups_v2.tsv --out $V/fill_eval_v2_r3only_$S.tsv || exit 1
  $P $D/t2cat_fill_size.py --eval-combined $V/fill_eval_v2_r123_$S.tsv --eval-calib $V/fill_eval_v2_r3only_$S.tsv --split $S --cap 1024 --zero-draws 1024 --units $V/fill_units_v2.tsv --out $V/fill_units_v2_r4_$S.tsv || exit 1
done
{ head -1 $V/fill_units_v2_r4_train.tsv; tail -n +2 $V/fill_units_v2_r4_train.tsv; tail -n +2 $V/fill_units_v2_r4_val.tsv; } > $V/fill_units_v2_r4.tsv
$P $D/t2cat_fill_buckets.py --shards 8 --units $V/fill_units_v2_r4.tsv --natives-dir $D/natives_fill --out $G/fill_v2_r4 || exit 1
exit 0
