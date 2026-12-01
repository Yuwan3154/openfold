#!/bin/bash
#SBATCH -J t2cat_buckets
#SBATCH -p xeon-p8
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0:10:00
#SBATCH -o /home/gridsan/cou/t2cat_data/buckets_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_fill_buckets.py --shards 8 --units ${UNITS:-/home/gridsan/cou/t2cat_data/fill_units.tsv} ${SPLIT:+--split $SPLIT} ${NATDIR:+--natives-dir $NATDIR} --out ${OUTD:?}
