#!/bin/bash
#SBATCH -J t2cat_map8
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/map8_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_map_t8.py
