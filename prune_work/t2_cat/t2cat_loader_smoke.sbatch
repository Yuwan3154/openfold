#!/bin/bash
#SBATCH -J t2cat_smoke
#SBATCH -p xeon-p8
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/smoke_%j.out
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader
cd $R
$PY $D/t2cat_loader_smoke.py --store $D/cat_store --batches 150 --sim-epochs 30
exit $?
