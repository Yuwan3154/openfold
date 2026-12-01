#!/bin/bash
#SBATCH -J t2cat_tedx
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 4:00:00
#SBATCH --array=0-18
#SBATCH -o /home/gridsan/cou/t2cat_data/ted_shards/log_%a_%A.out
# selected TED units from the fetched AFDB tars into npz shards (t2cat_ted_extract.py): tasks 0-17 = 12 tars each, task 18 = the ids fetched earlier as single PDB files (afdb_pdb). Resumable (skips a finished shard).
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
T=$SLURM_ARRAY_TASK_ID
N=$(printf "%02d" $T)
OUT=$D/ted_shards/t$N
mkdir -p $D/ted_shards
[ -s $OUT.json ] && { echo "shard $N done"; exit 0; }
if [ $T -lt 18 ]; then
  ls $D/afdb_tars/*.tar | sed -n "$((T * 12 + 1)),$((T * 12 + 12))p" > $D/ted_shards/tars_$N.txt
  EXTRA=""
else
  : > $D/ted_shards/tars_$N.txt
  EXTRA="--pdb-dir $D/afdb_pdb --pdb-ids $D/split_v2/have_ids.txt"
fi
/home/gridsan/cou/.conda/envs/protpardelle/bin/python $D/t2cat_ted_extract.py --tars $D/ted_shards/tars_$N.txt --units $D/split_v2/selected_k128_ted_units.tsv --out $OUT $EXTRA
exit $?
