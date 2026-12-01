#!/bin/bash
#SBATCH -J t2cat_valx2
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/valx2_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_val_extract2.py
