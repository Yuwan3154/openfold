#!/bin/bash
#SBATCH --job-name=t2cat_afdbpdb
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=0-06:00:00
#SBATCH --output=/home/gridsan/cou/t2cat_data/afdbpdb_%j.log
# AFDB v6 PDB files of the TED units in the short CATs (the default curl user agent gets HTTP 403 from alphafold.ebi.ac.uk; a browser-style one works). 4 parallel fetches, 3 retries, each file must contain ATOM records.
set -u
D=/home/gridsan/cou/t2cat_data
OUT=$D/afdb_pdb
mkdir -p $OUT
awk -F'\t' 'NR>1 && $2=="ted" {print $5}' $D/short_cat_units.tsv | sort -u > $D/afdb_short_ids.txt
echo "ids $(wc -l < $D/afdb_short_ids.txt)"
export OUT
fetch() {
  local id=$1 d=$OUT/${1:3:2}
  mkdir -p $d
  [ -s $d/$id.pdb ] && grep -q '^ATOM' $d/$id.pdb && return 0
  curl -sSf --retry 3 --max-time 120 -A "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36" -o $d/$id.pdb https://alphafold.ebi.ac.uk/files/$id-model_v6.pdb && grep -q '^ATOM' $d/$id.pdb || echo $id >> $OUT/fail.txt
}
export -f fetch
rm -f $OUT/fail.txt
xargs -P 4 -n 1 -I{} bash -c 'fetch {}' < $D/afdb_short_ids.txt
got=$(find $OUT -name '*.pdb' -size +0 | wc -l)
echo "fetched $got failures $(cat $OUT/fail.txt 2>/dev/null | wc -l)"
head -5 $OUT/fail.txt 2>/dev/null
[ ! -s $OUT/fail.txt ]
