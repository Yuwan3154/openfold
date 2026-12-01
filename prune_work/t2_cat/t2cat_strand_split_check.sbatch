#!/bin/bash
#SBATCH -J t2cat_strand
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/strand_%j.out
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay
cd $R
/home/gridsan/cou/.conda/envs/proteina/bin/python $D/t2cat_strand_split_check.py $D/cat_store
exit $?
