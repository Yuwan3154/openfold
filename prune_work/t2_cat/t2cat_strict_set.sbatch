#!/bin/bash
#SBATCH -J t2cat_strict
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0:15:00
#SBATCH -o /home/gridsan/cou/t2cat_data/strict_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_strict_set.py
