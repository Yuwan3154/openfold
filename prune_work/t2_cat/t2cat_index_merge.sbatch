#!/bin/bash
#SBATCH -J t2cat_idxmerge
#SBATCH -p xeon-p8
#SBATCH -c 4
#SBATCH --mem=150G
#SBATCH -t 6:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/idxmerge_%j.out
# merge the 32 index parts into cat_store/cat_pair_index.pt and write the bit-packed contact maps into the store shards
source /etc/profile
set -uo pipefail
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/f2c_eng/Frame2seq
cd $R
$PY -m proteinfoundation.utils.precompute_cat_pair_index merge --store $D/cat_store --meta $D/t8_meta.json --parts-dir $D/cat_index_parts --n-parts 32 --out $D/cat_store/cat_pair_index.pt
exit $?
