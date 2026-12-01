#!/bin/bash
#SBATCH -J t2cat_s1d_full
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 6:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/s1d_full_%j.out
source /etc/profile
mkdir -p /home/gridsan/cou/t2cat_data/ted_units /home/gridsan/cou/t2cat_data/duck_tmp
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_s1d_ted_units.py --changed-statuses REMOVED,CHANGED --out /home/gridsan/cou/t2cat_data/ted_units --mem-gb 150 --threads 16
