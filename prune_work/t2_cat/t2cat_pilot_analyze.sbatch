#!/bin/bash
#SBATCH -J t2cat_pilotan
#SBATCH -p xeon-p8
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0:10:00
#SBATCH -o /home/gridsan/cou/t2cat_gen/pilotan_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_pilot_analyze.py 5989641
