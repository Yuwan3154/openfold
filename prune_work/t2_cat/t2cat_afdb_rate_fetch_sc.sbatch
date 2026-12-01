#!/bin/bash
#SBATCH --job-name=t2cat_afdbrate
#SBATCH --partition=download
#SBATCH --cpus-per-task=4
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/gridsan/cou/t2cat_data/afdbrate_%j.log
# resumable: finished slices (tars) are skipped
source /etc/profile
D=/home/gridsan/cou/t2cat_data
mkdir -p $D/afdb_tars
/home/gridsan/cou/.conda/envs/protpardelle/bin/python $D/t2cat_afdb_rate_fetch.py --ids $D/afdb_ids_3.txt --out $D/afdb_tars --tag sc --threads 4 --slice 1000 --backoff 50 --retries 4
exit $?
