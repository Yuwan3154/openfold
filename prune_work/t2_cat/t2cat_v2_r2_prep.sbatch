#!/bin/bash
#SBATCH -J t2cat_v2r2prep
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/v2r2prep_%j.out
# rule-A fill, round 2 prep: (1) natives for the bases whose AFDB tar arrived late, (2) size the draws of the still-short groups from the round-1 pass rates (same protocol as round 1: rewind 125; cap 1,024 / zero-pass 256 as in the T8 top-up), (3) bucket lists
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
V=$D/split_v2
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
$P $D/t2cat_unpack_ids.py --ids $V/fill_v2_afids.txt || exit 1
$P $D/t2cat_make_natives.py --units $V/fill_units_v2.tsv --out $D/natives_fill || exit 1
for S in train val; do
  $P $D/t2cat_fill_size.py --eval-combined $V/fill_eval_v2_r1_$S.tsv --eval-calib $V/fill_eval_v2_r1_$S.tsv --split $S --cap 1024 --zero-draws 256 --units $V/fill_units_v2.tsv --out $V/fill_units_v2_r2_$S.tsv || exit 1
done
{ head -1 $V/fill_units_v2_r2_train.tsv; tail -n +2 $V/fill_units_v2_r2_train.tsv; tail -n +2 $V/fill_units_v2_r2_val.tsv; } > $V/fill_units_v2_r2.tsv
$P $D/t2cat_fill_buckets.py --shards 8 --units $V/fill_units_v2_r2.tsv --natives-dir $D/natives_fill --out /home/gridsan/cou/t2cat_gen/fill_v2_r2 || exit 1
exit 0
