#!/bin/bash
#SBATCH -J t2cat_cifm
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH --array=0-2
#SBATCH -o /home/gridsan/cou/t2cat_data/cif_logs/cifm_%A_%a.out
# The 3 tar shards of the obsolete entries fetched from RCSB (~/xfer_mmcif_missing/mmcif_miss_0N.tar) -> ~/t2cat_data/cath_units/s005(1+N).{npz,json}; same extractor as the store shards.
source /etc/profile
set -u
OUT=/home/gridsan/cou/t2cat_data/cath_units/s$(printf "%04d" $((51 + SLURM_ARRAY_TASK_ID)))
[ -s $OUT.json ] && { echo "done"; exit 0; }
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_cif_extract.py --shard /home/gridsan/cou/xfer_mmcif_missing/mmcif_miss_0${SLURM_ARRAY_TASK_ID}.tar --out $OUT
exit $?
