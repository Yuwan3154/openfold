#!/bin/bash
#SBATCH --job-name=t2cat_afdbrate
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=0-12:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/afdbrate_%j.log
# resumable: finished slices (tars) are skipped
R=/orcd/compute/so3/002/chenxi/t2_cat/afdb_rate
python3 $R/t2cat_afdb_rate_fetch.py --ids $R/ids_2.txt --out $R/eng_out --tag eng --threads 4 --slice 1000 --backoff 50 --retries 4
exit $?
