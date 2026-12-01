#!/bin/bash
#SBATCH -J t2cat_fillrnd
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH --array=0-7
#SBATCH -o /home/gridsan/cou/t2cat_gen/fill_rounds/log_%a_%A.out
# One fill round on SuperCloud V100s: RDIR=<dir with s0..s7.txt>, N draws per unit, DSTART first draw id, REWIND of STEPS=250 (T8 rescue protocol: rewind 100), outputs RDIR/out/{stageA,templates}. Same code/settings as round 1 otherwise (commit d1a1d07, esm 3.3.0 overlay, no --fast, store passing).
source /etc/profile
set -uo pipefail
S=$SLURM_ARRAY_TASK_ID
G=/home/gridsan/cou/t2cat_gen
CODE=/home/gridsan/cou/of_t2indel/prune_work/t2_indel
ESMC=/home/gridsan/cou/.cache/huggingface/hub/models--EvolutionaryScale--esmc-300m-2024-12/snapshots/a19d363f07313a10a64d08a2d6b41376a73df5c8/data/weights/esmc_300m_2024_12_v0.pth
NAT=/home/gridsan/cou/t2cat_data/natives_fill
L=${RDIR:?}/s$S.txt
OUT=$RDIR/out_b${N:?}_s$S
[ -s $L ] || exit 0
[ -f $OUT/done ] && exit 0
cd $G/work
s=$(date +%s)
HF_HUB_OFFLINE=1 PYTHONPATH=$G/esm330:$CODE /home/gridsan/cou/.conda/envs/esmfold2/bin/python $CODE/t2_stage_a.py --chains-file $L --natives-dir $NAT --out-dir $OUT/stageA --n-draws $N --draw-start ${DSTART:?} --esmc-pth $ESMC --batch-size 64 --esmc-dtype fp16 || { echo "stage A failed"; exit 1; }
PYTHONPATH=$G/pp/src:$G/extra:$CODE PYTHONUNBUFFERED=1 PROTPARDELLE_KEEP_TRAJECTORY=0 PROTPARDELLE_EMPTY_CACHE_PER_STEP=0 HF_HUB_OFFLINE=1 /home/gridsan/cou/.conda/envs/protpardelle/bin/python $CODE/t2_stage_b.py --stage-a-dir $OUT/stageA --chains-file $L --natives-dir $NAT --out-dir $OUT/templates --geom-ref $G/data/geom_pools.csv --num-steps 250 --rewind ${REWIND:?} --seed-offset ${DSTART} --store passing --procs 4 || { echo "stage B failed"; exit 1; }
touch $OUT/done
echo "round $RDIR: $(wc -l < $L) units x $N draws rewind $REWIND, $(( $(date +%s) - s )) s"
