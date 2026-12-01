#!/bin/bash
#SBATCH -J t2cat_natchk
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/natchk_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_natfill_check.py
