#!/bin/bash
#SBATCH -J t2cat_prof
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/prof_%j.out
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader OMP_NUM_THREADS=1
cd $R
/home/gridsan/cou/.conda/envs/proteina/bin/python $D/t2cat_loader_profile.py --store $D/cat_store --n 300 --seed 0
exit $?
