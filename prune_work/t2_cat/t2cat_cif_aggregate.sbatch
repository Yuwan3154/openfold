#!/bin/bash
#SBATCH -J t2cat_agg
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/agg_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_cif_aggregate.py
