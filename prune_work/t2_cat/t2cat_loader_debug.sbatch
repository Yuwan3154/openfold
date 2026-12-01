#!/bin/bash
#SBATCH -J t2cat_dbg
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/dbg_%j.out
# hang diagnosis of the optimised loader: 1 rank, 4 workers, python -u, no grep pipe, faulthandler stacks after 120 s
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader OMP_NUM_THREADS=1
cd $R
date; /home/gridsan/cou/.conda/envs/proteina/bin/python -u $D/t2cat_loader_stall.py --store $D/cat_store --workers 4 --steps 40 --warm 5 --port 29777 --optimised 1 --ranks 1 --hang-dump 120 --only train
date
