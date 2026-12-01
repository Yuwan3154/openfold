#!/bin/bash
#SBATCH --job-name=t2cat_afdb_dl2
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/gridsan/cou/afdb_v6/dl2_%j.log
# Parallel byte-range download (the single-stream rate was ~0.9 MB/s). Each range is written in place with dd; a range is retried whole, and the job fails unless every range exits 0 and the final size == Content-Length.
set -u
set -o pipefail
B=https://ftp.ebi.ac.uk/pub/databases/alphafold
D=/home/gridsan/cou/afdb_v6
N=${N:-16}
cd "$D" || exit 1

fetch_range() {
  local f=$1 a=$2 b=$3 try
  for try in 1 2 3 4 5; do
    if curl -sSf -L -r "$a-$b" "$B/$f" | dd of="$f" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none; then return 0; fi
    echo "$f range $a-$b try $try failed"
  done
  return 1
}

rc=0
for f in diffs.ndjson.gz CHANGELOG.txt README.txt accession_ids.csv sequences.fasta; do
  want=$(curl -sIL "$B/$f" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  start=0
  if [ "$f" = accession_ids.csv ] && [ -f "$f" ]; then start=$(( $(stat -c %s "$f") / 4194304 * 4194304 )); fi
  chunk=$(( (want - start + N - 1) / N ))
  t0=$(date +%s)
  pids=()
  for i in $(seq 0 $((N-1))); do
    a=$((start + i*chunk)); b=$((a + chunk - 1)); [ $b -ge $want ] && b=$((want-1)); [ $a -ge $want ] && continue
    fetch_range "$f" "$a" "$b" &
    pids+=($!)
  done
  frc=0
  for p in "${pids[@]}"; do wait "$p" || frc=1; done
  have=$(stat -c %s "$f")
  echo "$f ranges_rc=$frc want=$want have=$have sec=$(( $(date +%s) - t0 ))"
  if [ "$frc" -ne 0 ] || [ "$want" != "$have" ]; then rc=1; fi
done
exit $rc
