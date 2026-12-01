#!/bin/bash
#SBATCH --job-name=t2cat_tedclucnt
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/tedclucnt_%j.log
# Count TED's own sequence clusters (Zenodo ted_324m_seq_clustering.cathlabels.tsv.gz: columns rep, member, CATH label, method): distinct reps, distinct reps with a CATH label on the REP row, and rep rows whose label is assigned.
W=/orcd/compute/so3/002/chenxi/t2_cat/tedclu
F=$W/ted_324m_seq_clustering.cathlabels.tsv.gz
echo "lines $(zcat $F | wc -l)"
echo "distinct reps $(zcat $F | cut -f1 | sort -u -S 40G --parallel=8 -T $W | wc -l)"
echo "distinct members $(zcat $F | cut -f2 | sort -u -S 40G --parallel=8 -T $W | wc -l)"
echo "rows with a CATH label (col 3 != '-'): $(zcat $F | awk -F'\t' '$3 != "-"' | wc -l)"
echo "distinct reps among rows with a CATH label: $(zcat $F | awk -F'\t' '$3 != "-" {print $1}' | sort -u -S 40G --parallel=8 -T $W | wc -l)"
zcat $F | awk -F'\t' '{print $4}' | sort | uniq -c | sort -rn | head -6
