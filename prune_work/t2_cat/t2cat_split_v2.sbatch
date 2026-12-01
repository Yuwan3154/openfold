#!/bin/bash
#SBATCH -J t2cat_splitv2
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 6:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/splitv2_%j.out
# re-split with sequence blocking + validation-decoy H exclusion (RAW 450/451/459), then the K=128 per-CAT-split selection
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
mkdir -p $D/split_v2 $D/duck_tmp
$P $D/t2cat_block_apply.py || exit 1
$P $D/t2cat_split.py --clu $D/mm_full/clu.tsv --block-units $D/block/blocked_units.tsv --val-h $D/val_decoy_h_regen.txt --val-frac 0.019 --seed 42 --out $D/split_v2 --mem-gb 150 --threads 16 || exit 1
$P $D/t2cat_select_k.py --k 128 --seed 42 --split-dir $D/split_v2 --out $D/split_v2 --mem-gb 150 --threads 16 || exit 1
exit 0
