#!/bin/bash
#SBATCH -J t2cat_variants
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 1:30:00
#SBATCH -o /home/gridsan/cou/t2cat_data/variants_%j.out
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=${LOADER_DIR:-/home/gridsan/cou/t2cat_gen/proteina_loader}
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader OMP_NUM_THREADS=1
cd $R
/home/gridsan/cou/.conda/envs/proteina/bin/python $D/t2cat_loader_variants.py --store $D/cat_store --n 200 2>&1 | grep -v "Warning\|INFO"
