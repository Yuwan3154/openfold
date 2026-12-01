#!/bin/bash
#SBATCH -J t2cat_s1d0
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/s1d0_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_s1d0_diffs.py
