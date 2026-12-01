#!/bin/bash
#SBATCH --job-name=t2cat_usbase
#SBATCH --partition=mit_quicktest
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/usbase_%j.log
/orcd/scratch/orcd/011/chenxiou/pp1c/env/bin/python $HOME/t2cat/t2cat_usalign_baseline.py --pairs 40 --out /orcd/compute/so3/002/chenxi/t2_cat/usalign_baseline.tsv
exit $?
