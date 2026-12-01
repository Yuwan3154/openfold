#!/bin/bash
#SBATCH -J t2cat_cif_test
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 0:20:00
#SBATCH -o /home/gridsan/cou/t2cat_data/cif_test_%j.out
source /etc/profile
mkdir -p /home/gridsan/cou/t2cat_data/test_extract
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_cif_extract.py --shard /home/gridsan/cou/xfer_mmcif/mmcif_0000.tar.zst --out /home/gridsan/cou/t2cat_data/test_extract/s0000 --limit 150
