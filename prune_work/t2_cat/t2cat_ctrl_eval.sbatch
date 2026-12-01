#!/bin/bash
#SBATCH -J t2cat_ctrleval
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/ctrleval_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_ctrl_eval.py
