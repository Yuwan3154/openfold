#!/bin/bash
#SBATCH -J t2cat_acccheck
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/acccheck_%j.out
F=/home/gridsan/cou/afdb_v6/accession_ids.csv
echo "size $(stat -c %s $F)"
echo "NUL bytes: $(tr -cd '\000' < $F | wc -c)"
awk -F, '{n++} NF != 5 {bad++; if (bad <= 5) print "line " NR " fields " NF ": " substr($0, 1, 150)} $4 !~ /^AF-[A-Z0-9]+-F[0-9]+$/ {badid++; if (badid <= 5) print "line " NR " bad id: " substr($0, 1, 150)} END {print "lines " n " rows with NF != 5: " bad+0 " rows with a malformed AF id: " badid+0}' $F
tail -c 300 $F | cat -A | tail -3
