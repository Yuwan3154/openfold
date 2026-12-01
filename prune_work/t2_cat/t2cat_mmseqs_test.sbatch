#!/bin/bash
#SBATCH -J t2cat_mmtest
#SBATCH -p xeon-p8
#SBATCH -c 48
#SBATCH --mem=180G
#SBATCH -t 6:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/mmtest_%j.out
# Scale test of the 40 % identity / 90 % coverage / coverage mode 5 (shorter sequence) linclust on CATH units + a TED subsample (SUB=<fasta>). Prints wall time and cluster counts; sacct gives MaxRSS.
source /etc/profile
set -u
M=/home/gridsan/cou/.conda/envs/cathfold/bin/mmseqs
D=/home/gridsan/cou/t2cat_data
W=$D/mm_test_$SLURM_JOB_ID
mkdir -p $W $W/tmp
cat $D/cath_units.fa ${SUB:?set SUB} > $W/in.fa
echo "records $(grep -c '^>' $W/in.fa)"
s=$(date +%s)
$M createdb $W/in.fa $W/db --dbtype 1 > $W/createdb.log 2>&1 || exit 1
echo "createdb sec $(( $(date +%s) - s ))"
s=$(date +%s)
$M linclust $W/db $W/clu $W/tmp --min-seq-id 0.4 -c 0.9 --cov-mode 5 --threads 48 > $W/linclust.log 2>&1
echo "linclust rc=$? sec $(( $(date +%s) - s ))"
$M createtsv $W/db $W/db $W/clu $W/clu.tsv --threads 48 > /dev/null 2>&1
echo "pairs $(wc -l < $W/clu.tsv) clusters $(cut -f1 $W/clu.tsv | sort -u | wc -l)"
tail -3 $W/linclust.log
