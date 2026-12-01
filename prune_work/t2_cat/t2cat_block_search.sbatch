#!/bin/bash
#SBATCH -J t2cat_block
#SBATCH -p xeon-p8
#SBATCH -c 48
#SBATCH --mem=185G
#SBATCH -t 24:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/block_%j.out
# ProteinEBM sequence blocking: mmseqs search of the target sequences against ALL unit sequences (mm_full/db); identity = fident x alnlen / min(qlen, tlen) > 0.4 evaluated afterwards (t2cat_block_apply.py). -e 10000 / -s 7.5 / --max-seqs 100000 only widen the candidate set (never narrow it).
source /etc/profile
set -u
M=/home/gridsan/cou/.conda/envs/cathfold/bin/mmseqs
D=/home/gridsan/cou/t2cat_data
W=$D/block
mkdir -p $W $W/tmp
/home/gridsan/cou/.conda/envs/protpardelle/bin/python $D/t2cat_block_targets.py || exit 1
rm -rf $W/qdb* $W/res* $W/tmp/*
$M createdb $W/targets.fa $W/qdb --dbtype 1 || exit 1
s=$(date +%s)
$M search $W/qdb $D/mm_full/db $W/res $W/tmp -e 10000 -s 7.5 --max-seqs 100000 --threads 48 --split-memory-limit 150G -a > $W/search.log 2>&1
rc=$?
echo "search rc=$rc sec $(( $(date +%s) - s ))"
[ $rc -eq 0 ] || exit $rc
$M convertalis $W/qdb $D/mm_full/db $W/res $W/hits.tsv --format-output "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue,bits" --threads 48 || exit 1
echo "hits $(wc -l < $W/hits.tsv)"
exit 0
