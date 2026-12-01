#!/bin/bash
# AFDB v6 PDB fetch of one half (A on SuperCloud, B on Engaging) of the fill's TED base units: train list first, then val; ONE sequential fetch per host (the server answers HTTP 429 to parallel fetches), browser-style User-Agent, up to 6 passes over the still-missing ids. HALF=A|B ; OUTDIR ; RSYNC_TO (optional, host:dir) after each list.
set -u
D=/home/gridsan/cou/t2cat_data
HALF=${HALF:?}
OUT=${OUTDIR:?}
mkdir -p $OUT
export OUT
fetch() {
  local id=$1 d=$OUT/${1:3:2}
  mkdir -p $d
  [ -s $d/$id.pdb ] && grep -q '^ATOM' $d/$id.pdb && return 0
  curl -sSf --retry 2 --max-time 120 -A "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36" -o $d/$id.pdb https://alphafold.ebi.ac.uk/files/$id-model_v6.pdb && grep -q '^ATOM' $d/$id.pdb || echo $id >> $OUT/fail_$HALF.txt
}
export -f fetch export HALF
for sp in train val; do
  L=$OUT/ids_${sp}_$HALF.txt
  if [ -n "${RSYNC_TO:-}" ]; then ssh -o BatchMode=yes SuperCloud "cat $D/fetch_${sp}_$HALF.txt" > $L; else cp $D/fetch_${sp}_$HALF.txt $L; fi
  echo "$sp list $(wc -l < $L)"
  for pass in 1 2 3 4 5 6; do
    rm -f $OUT/fail_$HALF.txt
    xargs -P 1 -I{} bash -c 'fetch {}' < $L
    nf=$(cat $OUT/fail_$HALF.txt 2>/dev/null | wc -l)
    echo "$sp pass $pass failures $nf"
    [ "$nf" -eq 0 ] && break
    sleep 30
  done
  if [ -n "${RSYNC_TO:-}" ]; then rsync -a -e "ssh -o BatchMode=yes" $OUT/ $RSYNC_TO/ --exclude='*.txt'; echo "$sp rsync rc=$?"; fi
  echo "$sp done at $(date +%T)"
done
