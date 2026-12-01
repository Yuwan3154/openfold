#!/bin/bash
#SBATCH -J t2cat_tedfa
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=150G
#SBATCH -t 12:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/tedfa_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_ted_fasta.py --out ${OUT:-/home/gridsan/cou/t2cat_data/ted_units.fa} ${EXTRA:-}
