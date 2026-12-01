#!/bin/bash
#SBATCH --job-name=t2cat_pack2sc
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/pack2sc_%j.log
# T8 template pack (read-only source) -> SuperCloud, 8 parallel rsync streams, no compression (float32 shards); *.pre-append backups excluded. Pass only if every file's size matches on the destination.
set -u
set -o pipefail
SRC=/orcd/compute/so3/002/chenxi/t2_synth_v2/pack
DST=/home/gridsan/cou/t2_synth_v2/pack
L=/orcd/compute/so3/002/chenxi/t2_cat
cd "$SRC" || exit 1
find . -maxdepth 1 -type f ! -name '*.pre-append*' -printf '%f\t%s\n' | sort > "$L/pack_src_sizes.tsv"
echo "files $(wc -l < "$L/pack_src_sizes.tsv") bytes $(awk -F'\t' '{s+=$2} END{print s}' "$L/pack_src_sizes.tsv")"
ssh -o BatchMode=yes SuperCloud "mkdir -p $DST" || exit 1
t0=$(date +%s)
cut -f1 "$L/pack_src_sizes.tsv" | xargs -P 8 -I{} rsync -a --inplace --partial -e "ssh -o BatchMode=yes" "$SRC/{}" "SuperCloud:$DST/{}"
rc=$?
echo "rsync xargs rc=$rc sec=$(( $(date +%s) - t0 ))"
ssh -o BatchMode=yes SuperCloud "cd $DST && find . -maxdepth 1 -type f -printf '%f\t%s\n' | sort" > "$L/pack_dst_sizes.tsv"
if diff -q "$L/pack_src_sizes.tsv" "$L/pack_dst_sizes.tsv" > /dev/null; then echo "SIZES MATCH: $(wc -l < "$L/pack_dst_sizes.tsv") files"; else echo "SIZE MISMATCH"; diff "$L/pack_src_sizes.tsv" "$L/pack_dst_sizes.tsv" | head -20; rc=1; fi
exit $rc
