#!/bin/bash
#SBATCH -J t2cat_packmd5
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/packmd5_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_pack_md5.py
