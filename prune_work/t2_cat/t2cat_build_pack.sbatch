#!/bin/bash
#SBATCH -J t2cat_pack
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=150G
#SBATCH -t 12:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/pack_%j.out
# unit store of the CAT regime (selection v3: CATH pool + TED pool): v2 fill inventory (r1-r5), then the packer (selected entries + fill bases, v1 + v2 synthetic templates, dropped CAT-splits excluded)
source /etc/profile
set -u
D=/home/gridsan/cou/t2cat_data
V=$D/split_v2
G=/home/gridsan/cou/t2cat_gen
P=/home/gridsan/cou/.conda/envs/protpardelle/bin/python
$P $D/t2cat_fill_inventory_v2.py --round r1:$G/fill_v2_r1 --round r2:$G/fill_v2_r2 --round r3:$G/fill_v2_r3 --round r4:$G/fill_v2_r4 --round r5:$G/fill_v2_r5 --out $V/fill_inventory_v2.tsv.gz || exit 1
$P $D/t2cat_pack_units.py --units $V/pack_units.tsv --cat-splits $V/pack_keep_pools.tsv --fill-inventory $D/fill_inventory.tsv.gz --fill-inventory $V/fill_inventory_v2.tsv.gz --store-module /home/gridsan/cou/t2cat_gen/proteina_loader/proteinfoundation/datasets/cat_unit_store.py --out $D/cat_store
exit $?
