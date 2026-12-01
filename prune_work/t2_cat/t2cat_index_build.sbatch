#!/bin/bash
#SBATCH -J t2cat_idxbuild
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
#SBATCH --array=0-31
#SBATCH -o /home/gridsan/cou/t2cat_data/cat_index_parts/log_%a_%A.out
# per-member topology index of the CAT store: Frame2ConFind (fp16: parity vs the stored T8 maps in RAW 492) + whole-chain DSSP + T8 element rows; part P of 32 (resumable); then t2cat_index_merge.sbatch
source /etc/profile
set -uo pipefail
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
P=$SLURM_ARRAY_TASK_ID
OUT=$D/cat_index_parts
mkdir -p $OUT
PART=$(printf "%04d" $P)
[ -s $OUT/part_$PART.pt ] && { echo "part $PART done"; exit 0; }
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/f2c_eng/Frame2seq
export FRAME2SEQ_HOME=/home/gridsan/cou/t2cat_gen/f2c_eng/Frame2seq
cd $R
$PY -m proteinfoundation.utils.precompute_cat_pair_index build --store $D/cat_store --meta $D/t8_meta.json --part $P --n-parts 32 --out-dir $OUT \
    --f2c-parent /home/gridsan/cou/t2cat_gen/f2c_eng --f2c-checkpoint ~/Frame2ConFind/runs/f2s_v384_smoothap-pearson/best.pt --amp-dtype fp16
exit $?
