#!/bin/bash
#SBATCH -J t2cat_fillnext
#SBATCH -p xeon-p8
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 0:10:00
#SBATCH -o /home/gridsan/cou/t2cat_data/fillnext_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_fill_next.py --eval ${EVAL:?} --split ${SPLIT:?} --out ${OUTD:?} --shards 8
