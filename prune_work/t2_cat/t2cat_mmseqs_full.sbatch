#!/bin/bash
#SBATCH -J t2cat_mmfull
#SBATCH -p xeon-p8
#SBATCH -c 48
#SBATCH --mem=185G
#SBATCH -t 24:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/mmfull_%j.out
# 40 % identity / 90 % coverage / coverage mode 5 (shorter sequence) linclust of ALL units: CATH units + TED units (user: 40 %, mode 5, 90 %). --split-memory-limit 150G bounds the memory (operational value: node RAM 188 GB minus headroom; the 3.6 M-sequence test peaked at 4.87 GB = ~207 GB linear extrapolation to 154 M).
source /etc/profile
set -u
M=/home/gridsan/cou/.conda/envs/cathfold/bin/mmseqs
D=/home/gridsan/cou/t2cat_data
W=$D/mm_full
mkdir -p $W $W/tmp
for f in $D/cath_units.fa $D/ted_units.fa; do [ -s $f ] || { echo "missing $f"; exit 1; }; done
s=$(date +%s)
cat $D/cath_units.fa $D/ted_units.fa > $W/in.fa
echo "records $(grep -c '^>' $W/in.fa) cat sec $(( $(date +%s) - s ))"
s=$(date +%s)
$M createdb $W/in.fa $W/db --dbtype 1 > $W/createdb.log 2>&1 || exit 1
echo "createdb sec $(( $(date +%s) - s ))"
rm -f $W/in.fa
s=$(date +%s)
$M linclust $W/db $W/clu $W/tmp --min-seq-id 0.4 -c 0.9 --cov-mode 5 --threads 48 --split-memory-limit 150G > $W/linclust.log 2>&1
echo "linclust rc=$? sec $(( $(date +%s) - s ))"
s=$(date +%s)
$M createtsv $W/db $W/db $W/clu $W/clu.tsv --threads 48 > $W/createtsv.log 2>&1
echo "createtsv rc=$? sec $(( $(date +%s) - s )) pairs $(wc -l < $W/clu.tsv) clusters $(cut -f1 $W/clu.tsv | uniq | wc -l)"
tail -3 $W/linclust.log
