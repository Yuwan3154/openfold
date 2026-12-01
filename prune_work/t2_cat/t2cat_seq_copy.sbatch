#!/bin/bash
#SBATCH --job-name=t2cat_seqcopy
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/seqcopy_%j.log
# Parallel copy of the 118 GB sequences.fasta Engaging -> SuperCloud (a single rsync stream ran at ~3 MB/s): 256 MiB ranges, 32 ssh streams, 'dd | ssh dd' with pipefail inside the function, md5 of both ends compared at the end.
set -u
SRC=/orcd/compute/so3/002/chenxi/t2_cat/dl/sequences.fasta
DST=/home/gridsan/cou/afdb_v6/sequences.fasta
CH=268435456
export SRC DST CH
size=$(stat -c %s $SRC)
n=$(( (size + CH - 1) / CH ))
echo "size $size chunks $n"
ssh -o BatchMode=yes SuperCloud "rm -f /home/gridsan/cou/afdb_v6/.sequences.fasta.new.*; truncate -s $size $DST.part"
copy_chunk() {
  set -o pipefail
  local i=$1 try
  for try in 1 2 3 4 5; do
    if dd if=$SRC bs=4M skip=$((i * CH)) iflag=skip_bytes,count_bytes count=$CH status=none | ssh -o BatchMode=yes SuperCloud "dd of=$DST.part bs=4M seek=$((i * CH)) oflag=seek_bytes conv=notrunc status=none"; then return 0; fi
    echo "chunk $i try $try failed"
  done
  return 1
}
export -f copy_chunk
t0=$(date +%s)
seq 0 $((n - 1)) | xargs -P 32 -I{} bash -c 'copy_chunk {}'
echo "copy rc=$? sec=$(( $(date +%s) - t0 ))"
a=$(md5sum $SRC | cut -d' ' -f1) &
b=$(ssh -o BatchMode=yes SuperCloud "md5sum $DST.part | cut -d' ' -f1")
wait
a=$(md5sum $SRC | cut -d' ' -f1)
echo "md5 src=$a dst=$b"
[ "$a" = "$b" ] && ssh -o BatchMode=yes SuperCloud "mv $DST.part $DST && stat -c %s $DST"
