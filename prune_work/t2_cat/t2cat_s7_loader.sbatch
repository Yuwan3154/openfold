#!/bin/bash
#SBATCH --job-name=t2cat_s7l
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/s7l_%j.log
P=/orcd/scratch/orcd/011/chenxiou/pp1c/env/bin/python
R=/orcd/compute/so3/002/chenxi/t2_cat
for mode in mixed long; do
  for rank in 0 1; do
    $P $HOME/t2cat/t2cat_s7_loader.py --mode $mode --rank $rank --out $R/s7_loader_${mode}_r$rank.txt &
  done
  wait
done
exit 0
