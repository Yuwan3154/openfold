#!/bin/bash
#SBATCH -J t2cat_fillchk
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/fillchk_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_fill_check.py
