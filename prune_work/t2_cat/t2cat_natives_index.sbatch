#!/bin/bash
#SBATCH --job-name=t2cat_natidx
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/natidx_%j.log
/orcd/scratch/orcd/011/chenxiou/pp1c/env/bin/python $HOME/t2cat/t2cat_natives_index.py
