#!/bin/bash
#SBATCH --job-name=t2cat_afdb_dl3
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/gridsan/cou/afdb_v6/dl3_%j.log
# sequences.fasta as a work queue of 256 MiB byte ranges (16 in flight) so one slow connection cannot hold the tail; a done-marker per range makes a rerun resume; fails unless all markers exist and size == Content-Length.
set -u
set -o pipefail
B=https://ftp.ebi.ac.uk/pub/databases/alphafold
D=/home/gridsan/cou/afdb_v6
F=sequences.fasta
CH=268435456
cd "$D" || exit 1
want=$(curl -sIL "$B/$F" | tr -d '\r' | awk 'tolower($1)=="content-length:"{v=$2} END{print v}')
n=$(( (want + CH - 1) / CH ))
mkdir -p parts
export B F CH want
fetch_chunk() {
  local i=$1 a b try
  [ -f "parts/$i.ok" ] && return 0
  a=$((i * CH)); b=$((a + CH - 1)); [ $b -ge $want ] && b=$((want - 1))
  for try in 1 2 3 4 5; do
    if curl -sSf -L -r "$a-$b" "$B/$F" | dd of="$F" bs=4M seek="$a" oflag=seek_bytes conv=notrunc status=none; then touch "parts/$i.ok"; return 0; fi
    echo "chunk $i try $try failed"
  done
  return 1
}
export -f fetch_chunk
t0=$(date +%s)
seq 0 $((n - 1)) | xargs -P 16 -I{} bash -c 'fetch_chunk {}'
xrc=$?
ok=$(ls parts | wc -l)
have=$(stat -c %s "$F")
echo "$F xargs_rc=$xrc chunks=$n markers=$ok want=$want have=$have sec=$(( $(date +%s) - t0 ))"
[ "$xrc" -eq 0 ] && [ "$ok" -eq "$n" ] && [ "$want" = "$have" ] && rm -rf parts
exit $?
