#!/bin/bash
#SBATCH --job-name=t2cat_afdb_dl
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/gridsan/cou/afdb_v6/dl_%j.log
# AFDB v6 index files for the T2 CAT-topology regime: which TED entries still exist (accession_ids.csv), what changed vs v4 (diffs.ndjson.gz), sequences (sequences.fasta, 110 GB).
set -u
B=https://ftp.ebi.ac.uk/pub/databases/alphafold
D=/home/gridsan/cou/afdb_v6
cd "$D" || exit 1
rc=0
for f in accession_ids.csv diffs.ndjson.gz CHANGELOG.txt README.txt sequences.fasta; do
  curl -sS -L --retry 20 --retry-delay 30 -C - -o "$f" "$B/$f"
  r=$?
  want=$(curl -sIL "$B/$f" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
  have=$(stat -c %s "$f")
  echo "$f curl_rc=$r want=$want have=$have"
  if [ "$r" -ne 0 ] || [ "$want" != "$have" ]; then rc=1; fi
done
exit $rc
