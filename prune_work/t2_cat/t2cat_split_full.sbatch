#!/bin/bash
#SBATCH -J t2cat_splitfull
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 6:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/splitfull_%j.out
source /etc/profile
mkdir -p /home/gridsan/cou/t2cat_data/split /home/gridsan/cou/t2cat_data/duck_tmp
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_split.py --clu /home/gridsan/cou/t2cat_data/mm_full/clu.tsv --val-frac 0.019 --seed 42 --out /home/gridsan/cou/t2cat_data/split --mem-gb 150 --threads 16
