#!/bin/bash
#SBATCH --job-name=t2cat_s1a
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/s1a_%j.log
bash $HOME/t2cat/t2cat_s1a_ted_counts.sh
exit $?
