#!/bin/bash
#SBATCH -J t2cat_bench2
#SBATCH -p xeon-p8
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/bench2_%j.out
# loader vs compiled step, real store, 16 CPUs (like 16 CPUs / 2 GPUs): the 2-rank x W-worker stall test at W = 8 and 4 with the optimised loader (RAM index preloaded in setup, primed page cache)
source /etc/profile
D=/home/gridsan/cou/t2cat_data
R=${LOADER_DIR:-/home/gridsan/cou/t2cat_gen/proteina_loader}
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/pytest_overlay
export T2CAT_USALIGN=/home/gridsan/cou/USalign/USalign DATA_PATH=$D/toy_loader OMP_NUM_THREADS=1
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
cd $R
for W in 8 4; do
  echo "### stall test (optimised loader, one process per rank = forked workers), workers $W"
  for R in 0 1; do $PY -u $D/t2cat_loader_stall.py --store ${STORE:-$D/cat_store} --workers $W --steps 250 --warm 30 --port $((29700 + W)) --optimised 1 --ranks 2 --rank $R > $D/bench2_w${W}_r$R.log 2>&1 & done
  wait
  grep -v "Warning\|INFO" $D/bench2_w${W}_r0.log | cut -c1-400
done
