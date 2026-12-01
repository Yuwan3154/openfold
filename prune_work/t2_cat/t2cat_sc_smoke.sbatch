#!/bin/bash
#SBATCH -J t2cat_smoke
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH -t 1:00:00
#SBATCH -o /home/gridsan/cou/t2cat_gen/smoke_%j.out
# SuperCloud smoke test of the T2 generation stack (stage A ESMC fill + stage B partial diffusion + gates) on 3 T8 chains x 8 draws, V100, no --fast (no torch.compile cache files). Same code (commit d1a1d07) and settings as the Engaging top-up (P-round: --num-steps 250 --rewind 125).
source /etc/profile
set -uo pipefail
G=/home/gridsan/cou/t2cat_gen
CODE=/home/gridsan/cou/of_t2indel/prune_work/t2_indel
ESMC=/home/gridsan/cou/.cache/huggingface/hub/models--EvolutionaryScale--esmc-300m-2024-12/snapshots/a19d363f07313a10a64d08a2d6b41376a73df5c8/data/weights/esmc_300m_2024_12_v0.pth
OUT=$G/out_smoke_$SLURM_JOB_ID
mkdir -p $OUT $G/work
git -C /home/gridsan/cou/of_t2indel rev-parse HEAD
~/.local/bin/USalign -h 2>&1 | grep -i "version" | head -1
nvidia-smi -L
cd $G/work
s=$(date +%s)
HF_HUB_OFFLINE=1 PYTHONPATH=$G/esm330:$CODE /home/gridsan/cou/.conda/envs/esmfold2/bin/python $CODE/t2_stage_a.py --chains-file $G/data/smoke_chains.txt --natives-dir $G/work/natives --out-dir $OUT/stageA --n-draws 8 --draw-start 0 --esmc-pth $ESMC --batch-size 64 --esmc-dtype fp16
rc=$?; echo "stage A rc=$rc sec=$(( $(date +%s) - s ))"
[ $rc -eq 0 ] || exit $rc
s=$(date +%s)
export PYTHONPATH=$G/pp/src:$G/extra:$CODE PYTHONUNBUFFERED=1 PROTPARDELLE_KEEP_TRAJECTORY=0 PROTPARDELLE_EMPTY_CACHE_PER_STEP=0 HF_HUB_OFFLINE=1
/home/gridsan/cou/.conda/envs/protpardelle/bin/python $CODE/t2_stage_b.py --stage-a-dir $OUT/stageA --chains-file $G/data/smoke_chains.txt --natives-dir $G/work/natives --out-dir $OUT/templates --geom-ref $G/data/geom_pools.csv --num-steps 250 --rewind 125 --seed-offset 0 --store passing --procs 4
rc=$?; echo "stage B rc=$rc sec=$(( $(date +%s) - s ))"
ls -la $OUT/templates
exit $rc
