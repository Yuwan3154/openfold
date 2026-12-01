#!/bin/bash
#SBATCH --job-name=t2cat_afdbA
#SBATCH --partition=download
#SBATCH --cpus-per-task=2
#SBATCH --time=0-12:00:00
#SBATCH --output=/home/gridsan/cou/t2cat_data/afdbA_%j.log
HALF=A OUTDIR=/home/gridsan/cou/t2cat_data/afdb_pdb bash /home/gridsan/cou/t2cat_data/t2cat_afdb_fetch_half.sh
