#!/bin/bash
#SBATCH -J t2cat_splittest
#SBATCH -p xeon-p8
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/splittest_%j.out
source /etc/profile
mkdir -p /home/gridsan/cou/t2cat_data/split_test /home/gridsan/cou/t2cat_data/duck_tmp
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_split.py --clu /home/gridsan/cou/t2cat_data/mm_test_5989873/clu.tsv --only-present --val-frac 0.019 --seed 42 --out /home/gridsan/cou/t2cat_data/split_test --mem-gb 48 --threads 8
