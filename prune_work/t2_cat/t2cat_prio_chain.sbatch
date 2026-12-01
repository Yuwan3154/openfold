#!/bin/bash
#SBATCH -J t2cat_priochain
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/priochain_%j.out
# rule-A fill, step 1: unpack the base AFDB PDBs, make the natives of the bases, build the round-1 bucket lists (resumable; units without a native are listed in no_native.txt)
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
$P $D/t2cat_unpack_ids.py --ids $D/split_v2/fill_v2_afids.txt || exit 1
$P $D/t2cat_make_natives.py --units $D/split_v2/fill_units_v2.tsv --out $D/natives_fill || exit 1
$P $D/t2cat_fill_buckets.py --shards 8 --units $D/split_v2/fill_units_v2.tsv --natives-dir $D/natives_fill --out /home/gridsan/cou/t2cat_gen/fill_v2_r1 || exit 1
exit 0
