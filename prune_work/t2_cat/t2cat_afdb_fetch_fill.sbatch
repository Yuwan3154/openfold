#!/bin/bash
#SBATCH --job-name=t2cat_afdbfill
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/gridsan/cou/t2cat_data/afdbfill_%j.log
# AFDB v6 PDBs of the TED base units of the fill (not already fetched): 2 parallel fetches, a browser-style User-Agent (the default curl one gets HTTP 403), up to 6 passes over the still-missing ids (the server fails a few percent of requests transiently).
set -u
D=/home/gridsan/cou/t2cat_data
OUT=$D/afdb_pdb
mkdir -p $OUT
awk -F'\t' 'NR>1 && $1=="ted" {print $7}' $D/fill_units.tsv | sort -u > $D/afdb_fill_ids.txt
export OUT
fetch() {
  local id=$1 d=$OUT/${1:3:2}
  mkdir -p $d
  [ -s $d/$id.pdb ] && grep -q '^ATOM' $d/$id.pdb && return 0
  curl -sSf --retry 2 --max-time 120 -A "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36" -o $d/$id.pdb https://alphafold.ebi.ac.uk/files/$id-model_v6.pdb && grep -q '^ATOM' $d/$id.pdb || echo $id >> $OUT/fail_fill.txt
}
export -f fetch
echo "ids $(wc -l < $D/afdb_fill_ids.txt)"
for pass in 1 2 3 4 5 6; do
  rm -f $OUT/fail_fill.txt
  xargs -P 2 -I{} bash -c 'fetch {}' < $D/afdb_fill_ids.txt
  nf=$(cat $OUT/fail_fill.txt 2>/dev/null | wc -l)
  echo "pass $pass failures $nf present $(find $OUT -name '*.pdb' -size +0 | wc -l)"
  [ "$nf" -eq 0 ] && break
  sleep 30
done
[ ! -s $OUT/fail_fill.txt ]
