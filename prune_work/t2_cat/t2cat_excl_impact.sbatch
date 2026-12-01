#!/bin/bash
#SBATCH -J t2cat_exclimp
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/exclimp_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_excl_impact.py
exit $?
