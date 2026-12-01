#!/bin/bash
#SBATCH -J t2cat_s1d_test
#SBATCH -p xeon-p8
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/s1d_test_%j.out
source /etc/profile
mkdir -p /home/gridsan/cou/t2cat_data/ted_test /home/gridsan/cou/t2cat_data/duck_tmp
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_s1d_ted_units.py --changed-statuses REMOVED,CHANGED --out /home/gridsan/cou/t2cat_data/ted_test --limit 5000000 --mem-gb 48 --threads 8
