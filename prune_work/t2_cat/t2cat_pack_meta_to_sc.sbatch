#!/bin/bash
#SBATCH --job-name=t2cat_meta2sc
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-12:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/meta2sc_%j.log
set -u
SRC=/orcd/compute/so3/002/chenxi/t2_synth_v2/pack/meta
DST=/home/gridsan/cou/t2_synth_v2/pack/meta
L=/orcd/compute/so3/002/chenxi/t2_cat
ssh -o BatchMode=yes SuperCloud "mkdir -p $DST" || exit 1
(cd "$SRC" && find . -type f -printf '%P\t%s\n' | sort) > "$L/meta_src_sizes.tsv"
rsync -a --inplace --partial -e "ssh -o BatchMode=yes" "$SRC/" "SuperCloud:$DST/"
rc=$?
ssh -o BatchMode=yes SuperCloud "cd $DST && find . -type f -printf '%P\t%s\n' | sort" > "$L/meta_dst_sizes.tsv"
diff -q "$L/meta_src_sizes.tsv" "$L/meta_dst_sizes.tsv" && echo "META SIZES MATCH: $(wc -l < "$L/meta_dst_sizes.tsv") files" || rc=1
exit $rc
