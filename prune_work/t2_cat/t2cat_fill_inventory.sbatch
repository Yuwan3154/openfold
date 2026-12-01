#!/bin/bash
#SBATCH -J t2cat_inventory
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/inventory_%j.out
source /etc/profile
G=/home/gridsan/cou/t2cat_gen
R=$G/fill_rounds
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_fill_inventory.py --out /home/gridsan/cou/t2cat_data --round train:r1:$G/fill_r1 --round train:r2a:$R/train_r2a --round train:r2b:$R/train_r2b --round val:r1:$R/val_r1 --round val:r1rest:$R/val_r1rest --round val:r2a:$R/val_r2a --round val:r2b:$R/val_r2b
