#!/bin/bash
#SBATCH -J t2cat_fillr1
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH --array=0-7
#SBATCH -o /home/gridsan/cou/t2cat_gen/fill_r1/log_%a_%A.out
# Round 1 of the synthetic fill on SuperCloud V100s (commit d1a1d07, esm 3.3.0 overlay, no --fast): for every draw-count bucket, stage A (ESMC fill, N draws per unit) then stage B (cc89 partial diffusion rewind 125 / 250 steps + the T8 gates, store passing); array task S processes the S-th shard list of each bucket. Resumable per (bucket, shard) via the metrics files of stage B.
source /etc/profile
set -uo pipefail
S=$SLURM_ARRAY_TASK_ID
G=/home/gridsan/cou/t2cat_gen
CODE=/home/gridsan/cou/of_t2indel/prune_work/t2_indel
ESMC=/home/gridsan/cou/.cache/huggingface/hub/models--EvolutionaryScale--esmc-300m-2024-12/snapshots/a19d363f07313a10a64d08a2d6b41376a73df5c8/data/weights/esmc_300m_2024_12_v0.pth
NAT=/home/gridsan/cou/t2cat_data/natives_fill
R=${ROUND_DIR:-$G/fill_r1}
cd $G/work
for B in 001 002 003 004 006 008 012 016 024 032 048 064 096 128 192 256 384 512 768 1024; do
  L=$R/b${B}_s$S.txt
  [ -s $L ] || continue
  N=$((10#$B))
  OUT=$R/out_b${B}_s$S
  [ -f $OUT/done ] && continue
  s=$(date +%s)
  HF_HUB_OFFLINE=1 PYTHONPATH=$G/esm330:$CODE /home/gridsan/cou/.conda/envs/esmfold2/bin/python $CODE/t2_stage_a.py --chains-file $L --natives-dir $NAT --out-dir $OUT/stageA --n-draws $N --draw-start ${DSTART:-0} --esmc-pth $ESMC --batch-size 64 --esmc-dtype fp16 || { echo "stage A failed b$B s$S"; exit 1; }
  PYTHONPATH=$G/pp/src:$G/extra:$CODE PYTHONUNBUFFERED=1 PROTPARDELLE_KEEP_TRAJECTORY=0 PROTPARDELLE_EMPTY_CACHE_PER_STEP=0 HF_HUB_OFFLINE=1 /home/gridsan/cou/.conda/envs/protpardelle/bin/python $CODE/t2_stage_b.py --stage-a-dir $OUT/stageA --chains-file $L --natives-dir $NAT --out-dir $OUT/templates --geom-ref $G/data/geom_pools.csv --num-steps 250 --rewind ${REWIND:-125} --seed-offset ${DSTART:-0} --store passing --procs 4 || { echo "stage B failed b$B s$S"; exit 1; }
  touch $OUT/done
  echo "bucket $B shard $S: $(wc -l < $L) units x $N draws, $(( $(date +%s) - s )) s"
done
