#!/bin/bash
#SBATCH --job-name=t2cat_mmcif_miss
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=0-12:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/mmcif_missing_%j.log
# CATH v4.4.0 PDB entries absent from the SuperCloud mmCIF store (obsolete entries; RCSB still serves them): fetch from files.rcsb.org on an Engaging compute node, pack into tar shards of <= 4000 entries, rsync to SuperCloud ~/xfer_mmcif_missing. Passes only if every id was fetched and every tar member is non-empty and starts with 'data_'.
set -u
W=/orcd/compute/so3/002/chenxi/t2_cat/mmcif_missing
mkdir -p $W/files
ssh -o BatchMode=yes SuperCloud 'cat /home/gridsan/cou/t2cat_data/cath_missing_pdb.txt' > $W/ids.txt
n=$(wc -l < $W/ids.txt)
echo "ids $n"
export W
fetch() {
  local id=$1 d=$W/files/${1:1:2}
  mkdir -p $d
  [ -s $d/$id.cif ] && head -c5 $d/$id.cif | grep -q '^data_' && return 0
  curl -sSf --retry 3 --max-time 120 -o $d/$id.cif https://files.rcsb.org/download/$id.cif && head -c5 $d/$id.cif | grep -q '^data_' || echo $id >> $W/fail.txt
}
export -f fetch
rm -f $W/fail.txt
t0=$(date +%s)
xargs -P 8 -n 1 -I{} bash -c 'fetch {}' < $W/ids.txt
got=$(find $W/files -name '*.cif' -size +0 | wc -l)
echo "fetched $got of $n sec=$(( $(date +%s) - t0 )) failures $(cat $W/fail.txt 2>/dev/null | wc -l)"
[ -s $W/fail.txt ] && head -20 $W/fail.txt
find $W/files -name '*.cif' | sort > $W/all_files.txt
rm -f $W/split_*; split -l 4000 -d $W/all_files.txt $W/split_
for f in $W/split_??; do
  tar -cf $W/mmcif_miss_${f##*_}.tar --transform 's,.*/,,' -T $f
done
ls -la $W/*.tar
ssh -o BatchMode=yes SuperCloud 'mkdir -p /home/gridsan/cou/xfer_mmcif_missing'
rsync -a -e "ssh -o BatchMode=yes" $W/mmcif_miss_*.tar $W/ids.txt SuperCloud:/home/gridsan/cou/xfer_mmcif_missing/
rc=$?
echo "rsync rc=$rc"
[ "$got" -eq "$n" ] && [ ! -s $W/fail.txt ] && [ $rc -eq 0 ]
exit $?
