#!/bin/bash
#SBATCH --job-name=t2cat_afdbxfer
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-06:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/afdbxfer_%j.log
# ship the finished Engaging tar slices (not .part) to SuperCloud; rerunnable
R=/orcd/compute/so3/002/chenxi/t2_cat/afdb_rate/eng_out
rsync -a --partial --include='*.tar' --exclude='*' -e "ssh -o BatchMode=yes" $R/ SuperCloud:t2cat_data/afdb_tars/
rc=$?
echo "rsync rc=$rc tars $(ls $R/*.tar | wc -l)"
exit $rc
