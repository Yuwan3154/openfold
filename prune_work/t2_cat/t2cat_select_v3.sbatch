#!/bin/bash
#SBATCH -J t2cat_selv3
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/selv3_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_select_v3.py --k 128 --seed 42
exit $?
