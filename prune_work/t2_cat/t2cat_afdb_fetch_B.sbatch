#!/bin/bash
#SBATCH --job-name=t2cat_afdbB
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0-12:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/afdbB_%j.log
HALF=B OUTDIR=/orcd/compute/so3/002/chenxi/t2_cat/afdb_pdb RSYNC_TO=SuperCloud:/home/gridsan/cou/t2cat_data/afdb_pdb bash $HOME/t2cat/t2cat_afdb_fetch_half.sh
