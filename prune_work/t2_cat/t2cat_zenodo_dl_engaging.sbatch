#!/bin/bash
#SBATCH --job-name=t2cat_zdl_eng
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/zdl_eng_%j.log
# Repair download of ted_214m_per_chain_segmentation.tsv.gz on an Engaging compute node: 16 parallel 256 MiB ranges, each range resumes from the bytes already received (no pipe), size + md5 checked, then rsync to SuperCloud.
set -u
CH=268435456
export CH
URL="https://zenodo.org/records/13908086/files/ted_214m_per_chain_segmentation.tsv.gz?download=1"
MD5=99b6afad9d670aa51813397d58f8e7c6
W=/orcd/compute/so3/002/chenxi/t2_cat/ted
OUT=$W/ted_214m_per_chain_segmentation.tsv.gz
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
    curl -sSf -L -r "$((a + have))-$b" "$URL" >> "$tmp" || echo "chunk $i resume after $(stat -c %s "$tmp") of $size (try $try)"
  done
  [ "$(stat -c %s "$tmp")" -eq "$size" ] || return 1
  dd if="$tmp" of="$OUT" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none && rm -f "$tmp" && touch "$OUT.parts/$i.ok"
}
export -f fetch_chunk
t0=$(date +%s)
seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c 'fetch_chunk {}'
have=$(stat -c %s "$OUT")
echo "xargs_rc=$? chunks=$n markers=$(ls $OUT.parts | grep -c ok) want=$want have=$have sec=$(( $(date +%s) - t0 ))"
got=$(md5sum "$OUT" | cut -d' ' -f1)
echo "md5 want=$MD5 got=$got"
[ "$got" = "$MD5" ] && [ "$have" = "$want" ] || exit 1
ssh -o BatchMode=yes SuperCloud 'mv -n /home/gridsan/cou/ted/ted_214m_per_chain_segmentation.tsv.gz /home/gridsan/cou/ted/ted_214m_per_chain_segmentation.tsv.gz.corrupt'
rsync -a -e "ssh -o BatchMode=yes" $OUT SuperCloud:/home/gridsan/cou/ted/ted_214m_per_chain_segmentation.tsv.gz
echo "rsync rc=$?"
ssh -o BatchMode=yes SuperCloud 'md5sum /home/gridsan/cou/ted/ted_214m_per_chain_segmentation.tsv.gz'
