#!/bin/bash
#SBATCH -J t2cat_bench
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/bench_%j.out
# loader vs compiled step, real store, 16 CPUs (like 16 CPUs / 2 GPUs): warm profile, then the 2-rank x W-worker stall test at W = 8 and 4
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=${LOADER_DIR:-/home/gridsan/cou/t2cat_gen/proteina_loader}
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader OMP_NUM_THREADS=1
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
cd $R
echo "### warm profile"; $PY $D/t2cat_loader_warm_profile.py --store ${STORE:-$D/cat_store} --n 200 2>&1 | grep -v "Warning\|INFO"
for W in 8 4; do echo "### stall test, workers $W"; $PY $D/t2cat_loader_stall.py --store ${STORE:-$D/cat_store} --workers $W --steps 300 --warm 30 --port $((29500 + W)) 2>&1 | grep -v "Warning\|INFO"; done
