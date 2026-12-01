#!/bin/bash
#SBATCH --job-name=t2cat_dl_speed
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=/home/gridsan/cou/afdb_v6/speed_%j.log
U=https://ftp.ebi.ac.uk/pub/databases/alphafold/sequences.fasta
for n in 1 8 16; do
  s=$(date +%s.%N)
  for i in $(seq 0 $((n-1))); do
    a=$((20000000000 + i*60000000)); b=$((a + 59999999))
    curl -sS -r $a-$b -o /dev/null $U &
  done
  wait
  e=$(date +%s.%N)
  echo "parallel=$n bytes=$((n*60000000)) sec=$(echo "$e - $s" | bc) MB/s=$(echo "$n*60/($e - $s)" | bc -l)"
done
