#!/bin/bash
#SBATCH --job-name=t2cat_s0
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/s0_%j.log
/orcd/scratch/orcd/011/chenxiou/pp1c/env/bin/python $HOME/t2cat/t2cat_s0_inventory.py
exit $?
