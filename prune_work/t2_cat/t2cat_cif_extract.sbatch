#!/bin/bash
#SBATCH -J t2cat_cif
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH --array=0-50
#SBATCH -o /home/gridsan/cou/t2cat_data/cif_logs/cif_%A_%a.out
# One mmCIF tar.zst shard per array task -> ~/t2cat_data/cath_units/sNNNN.{npz,json}; shards 0..50 = ~/xfer_mmcif/mmcif_00NN.tar.zst. Resumable (skips a finished shard).
source /etc/profile
set -u
N=$(printf "%04d" $SLURM_ARRAY_TASK_ID)
OUT=/home/gridsan/cou/t2cat_data/cath_units/s$N
mkdir -p /home/gridsan/cou/t2cat_data/cath_units
[ -s $OUT.json ] && { echo "shard $N done"; exit 0; }
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_cif_extract.py --shard /home/gridsan/cou/xfer_mmcif/mmcif_$N.tar.zst --out $OUT
exit $?
