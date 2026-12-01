#!/bin/bash
#SBATCH -J t2cat_fillplan
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/fillplan_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_fill_plan.py
