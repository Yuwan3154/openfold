#!/bin/bash
#SBATCH -J t2cat_natfill
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=64G
#SBATCH -t 3:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/natfill_%j.out
source /etc/profile
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_make_natives.py --units /home/gridsan/cou/t2cat_data/fill_units.tsv --out /home/gridsan/cou/t2cat_data/natives_fill ${EXTRA:-}
