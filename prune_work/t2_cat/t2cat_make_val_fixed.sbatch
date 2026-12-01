#!/bin/bash
#SBATCH -J t2cat_valfix
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/valfix_%j.out
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
cd $R && git fetch -q origin t2cat-loader && git checkout -q --detach FETCH_HEAD && git log --oneline -1
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign OMP_NUM_THREADS=1
/home/gridsan/cou/.conda/envs/proteina/bin/python -u $D/t2cat_make_val_fixed.py --store $D/cat_store --out $D/cat_store/val_fixed32_cat.txt --seed 0
