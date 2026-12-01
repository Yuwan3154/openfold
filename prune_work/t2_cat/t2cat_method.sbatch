#!/bin/bash
#SBATCH -J t2cat_method
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 4:00:00
#SBATCH --array=0-51
#SBATCH -o /home/gridsan/cou/t2cat_data/cif_logs/method_%A_%a.out
source /etc/profile
set -u
N=$(printf "%04d" $SLURM_ARRAY_TASK_ID)
mkdir -p /home/gridsan/cou/t2cat_data/methods
OUT=/home/gridsan/cou/t2cat_data/methods/m$N.tsv
[ -s $OUT.done ] && exit 0
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_method.py --shard /home/gridsan/cou/xfer_mmcif/mmcif_$N.tar.zst --out $OUT
rc=$?
[ $rc -eq 0 ] && touch $OUT.done
exit $rc
