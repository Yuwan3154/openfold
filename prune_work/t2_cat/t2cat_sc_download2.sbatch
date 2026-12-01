#!/bin/bash
#SBATCH --job-name=t2cat_sc_dl2
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/gridsan/cou/afdb_v6/scdl2_%j.log
# Everything the T2 CAT-topology regime needs on SuperCloud. Each file is a work queue of 256 MiB byte ranges (16 in flight, markers make a rerun resume); a file passes only if all markers exist, size == Content-Length and (where given) md5 matches.
set -u
set -o pipefail
H=/home/gridsan/cou
CH=268435456
export CH

pdl() {  # url outfile [md5]
  local url=$1 out=$2 md5=${3:-} want n have t0 ok xrc
  mkdir -p "$(dirname "$out")"
  want=$(curl -sIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  if [ -f "$out" ] && [ ! -d "$out.parts" ] && [ "$(stat -c %s "$out")" = "$want" ]; then echo "$out already complete ($want B), skipped"; return 0; fi
  n=$(( (want + CH - 1) / CH ))
  mkdir -p "$out.parts"
  export url out want
  t0=$(date +%s)
  seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c 'fetch_chunk {}'
  xrc=$?
  ok=$(ls "$out.parts" | wc -l)
  have=$(stat -c %s "$out")
  echo "$out xargs_rc=$xrc chunks=$n markers=$ok want=$want have=$have sec=$(( $(date +%s) - t0 ))"
  if [ "$xrc" -ne 0 ] || [ "$ok" -ne "$n" ] || [ "$want" != "$have" ]; then return 1; fi
  if [ -n "$md5" ]; then
    got=$(md5sum "$out" | cut -d' ' -f1)
    echo "$out md5 want=$md5 got=$got"
    [ "$got" = "$md5" ] || return 1
  fi
  rm -rf "$out.parts"
}

fetch_chunk() {
  local i=$1 a b size have try tmp
  [ -f "$out.parts/$i.ok" ] && return 0
  a=$((i * CH)); b=$((a + CH - 1)); [ $b -ge $want ] && b=$((want - 1))
  size=$((b - a + 1)); tmp="$out.parts/$i.tmp"
  for try in $(seq 1 60); do
    have=$(stat -c %s "$tmp" 2>/dev/null || echo 0)
    [ "$have" -ge "$size" ] && break
    curl -sSf -L -r "$((a + have))-$b" "$url" >> "$tmp" || echo "$out chunk $i resume after $(stat -c %s "$tmp") of $size (try $try)"
  done
  [ "$(stat -c %s "$tmp")" -eq "$size" ] || return 1
  dd if="$tmp" of="$out" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none && rm -f "$tmp" && touch "$out.parts/$i.ok"
}
export -f fetch_chunk

rc=0
C=https://download.cathdb.info/cath/releases/all-releases/v4_4_0/cath-classification-data
for f in cath-domain-list-v4_4_0.txt cath-domain-boundaries-v4_4_0.txt cath-domain-boundaries-seqreschopping-v4_4_0.txt cath-names-v4_4_0.txt cath-chain-list-v4_4_0.txt; do
  pdl "$C/$f" "$H/cath_v4_4_0/$f" || rc=1
done
Z=https://zenodo.org/records/13908086/files
pdl "$Z/ted_214m_per_chain_segmentation.tsv.gz?download=1" "$H/ted/ted_214m_per_chain_segmentation.tsv.gz" 99b6afad9d670aa51813397d58f8e7c6 || rc=1
pdl "$Z/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz?download=1" "$H/ted/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz" 51468b8ec6c74388085ebe0f66f973c5 || rc=1
pdl https://ftp.ebi.ac.uk/pub/databases/alphafold/accession_ids.csv "$H/afdb_v6/accession_ids.csv" || rc=1
pdl https://ftp.ebi.ac.uk/pub/databases/alphafold/sequences.fasta "$H/afdb_v6/sequences.fasta" || rc=1
exit $rc
