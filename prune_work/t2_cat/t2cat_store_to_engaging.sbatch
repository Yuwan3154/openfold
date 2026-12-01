#!/bin/bash
#SBATCH --job-name=t2cat_store2eng
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0-12:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/store2eng_%j.log
# SuperCloud ~/t2cat_data/cat_store (35 GB shards + 2.4 GB index + tables) -> Engaging so3/002 (hot training data); resumable; sizes verified afterwards
set -u
DST=/orcd/compute/so3/002/chenxi/t2_cat/cat_store
mkdir -p $DST
SRC=SuperCloud:t2cat_data/cat_store/
s=$(date +%s)
rsync -a --partial --inplace -e "ssh -o BatchMode=yes" $SRC $DST/
rc=$?
echo "rsync rc=$rc sec $(( $(date +%s) - s ))"
ssh -o BatchMode=yes SuperCloud "cd ~/t2cat_data/cat_store && find . -type f -printf '%P\t%s\n' | sort" > $DST/../store_src_sizes.tsv
(cd $DST && find . -type f -printf '%P\t%s\n' | sort) > $DST/../store_dst_sizes.tsv
diff -q $DST/../store_src_sizes.tsv $DST/../store_dst_sizes.tsv && echo "SIZES MATCH: $(wc -l < $DST/../store_dst_sizes.tsv) files, $(du -sh $DST | cut -f1)" || rc=1
exit $rc
