#!/bin/bash
#SBATCH --job-name=t2cat_s7
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/s7_%j.log
P=/orcd/scratch/orcd/011/chenxiou/pp1c/env/bin/python
R=/orcd/compute/so3/002/chenxi/t2_cat
$P $HOME/t2cat/t2cat_s7_bench.py --workers 1 --per-bin 20 --out $R/s7_bench_w1.tsv || exit 1
$P $HOME/t2cat/t2cat_s7_bench.py --workers 8 --per-bin 60 --out $R/s7_bench_w8.tsv
exit $?
