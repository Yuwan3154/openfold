#!/bin/bash
#SBATCH --job-name=t2cat_dl_eng
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/dl_eng_%j.log
# Remaining downloads for SuperCloud on an Engaging compute node (the repair of the 214m file ran at ~38 MB/s here vs ~7 MB/s on the SuperCloud download node): 256 MiB ranges, 16 in flight, each range resumes from the bytes received (no pipe), size check per range and per file, md5 where the source publishes one, then rsync to SuperCloud.
set -u
CH=268435456
export CH
W=/orcd/compute/so3/002/chenxi/t2_cat/dl
mkdir -p $W

fetch_chunk() {
  local i=$1 a b size have try tmp
  [ -f "$OUT.parts/$i.ok" ] && return 0
  a=$((i * CH)); b=$((a + CH - 1)); [ $b -ge $want ] && b=$((want - 1))
  size=$((b - a + 1)); tmp="$OUT.parts/$i.tmp"
  for try in $(seq 1 60); do
    have=$(stat -c %s "$tmp" 2>/dev/null || echo 0)
    [ "$have" -ge "$size" ] && break
    curl -sSf -L -r "$((a + have))-$b" "$URL" >> "$tmp" || echo "$OUT chunk $i resume after $(stat -c %s "$tmp") of $size (try $try)"
  done
  [ "$(stat -c %s "$tmp")" -eq "$size" ] || return 1
  dd if="$tmp" of="$OUT" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none && rm -f "$tmp" && touch "$OUT.parts/$i.ok"
}
export -f fetch_chunk

pdl() {  # url name sc_dir [md5]
  local name=$2 dst=$3 md5=${4:-} want n t0 have got
  export URL=$1 OUT=$W/$name
  want=$(curl -sIL "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  export want
  n=$(( (want + CH - 1) / CH ))
  mkdir -p "$OUT.parts"
  t0=$(date +%s)
  seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c 'fetch_chunk {}'
  have=$(stat -c %s "$OUT")
  echo "$name chunks=$n markers=$(ls $OUT.parts | grep -c '\.ok$') want=$want have=$have sec=$(( $(date +%s) - t0 ))"
  [ "$have" = "$want" ] && [ "$(ls $OUT.parts | grep -c '\.ok$')" = "$n" ] || return 1
  if [ -n "$md5" ]; then
    got=$(md5sum "$OUT" | cut -d' ' -f1)
    echo "$name md5 want=$md5 got=$got"
    [ "$got" = "$md5" ] || return 1
  fi
  rsync -a -e "ssh -o BatchMode=yes" "$OUT" "SuperCloud:$dst/$name.new" && ssh -o BatchMode=yes SuperCloud "mv $dst/$name.new $dst/$name && stat -c '%s' $dst/$name"
  echo "$name rsync rc=$?"
}

rc=0
pdl "https://zenodo.org/records/13908086/files/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz?download=1" ted_365m.domain_summary.cath.globularity.taxid.tsv.gz /home/gridsan/cou/ted 51468b8ec6c74388085ebe0f66f973c5 || rc=1
pdl https://ftp.ebi.ac.uk/pub/databases/alphafold/accession_ids.csv accession_ids.csv /home/gridsan/cou/afdb_v6 || rc=1
pdl https://ftp.ebi.ac.uk/pub/databases/alphafold/sequences.fasta sequences.fasta /home/gridsan/cou/afdb_v6 || rc=1
exit $rc
