#!/bin/bash
#SBATCH -J t2cat_bcause2
#SBATCH -p xeon-p8
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/bcause_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_break_cause2.py
exit $?
