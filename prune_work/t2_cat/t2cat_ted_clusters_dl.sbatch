#!/bin/bash
#SBATCH --job-name=t2cat_tedclu
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-06:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/tedclu_%j.log
# TED's own published sequence clustering (Zenodo 13908086, ted_324m_seq_clustering.cathlabels.tsv.gz, 3,300,397,998 B, md5 0bafd4153561ef34d25efe5e56a882ed) to cross-check our cluster counts: parallel ranged download with resume (no pipe), md5, then head + counts.
set -u
CH=268435456
export CH
URL="https://zenodo.org/records/13908086/files/ted_324m_seq_clustering.cathlabels.tsv.gz?download=1"
W=/orcd/compute/so3/002/chenxi/t2_cat/tedclu
OUT=$W/ted_324m_seq_clustering.cathlabels.tsv.gz
mkdir -p $W $OUT.parts
want=$(curl -sIL "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
n=$(( (want + CH - 1) / CH ))
export URL OUT want
fetch_chunk() {
  local i=$1 a b size have try tmp
  [ -f "$OUT.parts/$i.ok" ] && return 0
  a=$((i * CH)); b=$((a + CH - 1)); [ $b -ge $want ] && b=$((want - 1))
  size=$((b - a + 1)); tmp="$OUT.parts/$i.tmp"
  for try in $(seq 1 60); do
    have=$(stat -c %s "$tmp" 2>/dev/null || echo 0)
    [ "$have" -ge "$size" ] && break
    curl -sSf -L -r "$((a + have))-$b" "$URL" >> "$tmp" || echo "chunk $i resume (try $try)"
  done
  [ "$(stat -c %s "$tmp")" -eq "$size" ] || return 1
  dd if="$tmp" of="$OUT" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none && rm -f "$tmp" && touch "$OUT.parts/$i.ok"
}
export -f fetch_chunk
seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c 'fetch_chunk {}'
echo "size $(stat -c %s $OUT) want $want md5 $(md5sum $OUT | cut -d' ' -f1) (published 0bafd4153561ef34d25efe5e56a882ed)"
zcat $OUT | head -5 | cut -c1-300
echo "lines $(zcat $OUT | wc -l)"
zcat $OUT | awk -F'\t' '{print NF}' | sort -n | uniq -c | head
