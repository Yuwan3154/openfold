#!/bin/bash
#SBATCH -J t2cat_ctrl
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_gen/ctrl_unedited_%j.out
# UNEDITED control: stage B (cc89 partial diffusion + the same gates) on the native itself (no edits) for the hard base units at rewind 125 and 100: separates edit-induced breaks from breaks of the sampler on the unit.
source /etc/profile
set -uo pipefail
G=/home/gridsan/cou/t2cat_gen
CODE=/home/gridsan/cou/of_t2indel/prune_work/t2_indel
NAT=/home/gridsan/cou/t2cat_data/natives_fill
C=$G/ctrl_unedited
/home/gridsan/cou/.conda/envs/protpardelle/bin/python /home/gridsan/cou/t2cat_data/t2cat_ctrl_build.py $C 16 || exit 1
cd $G/work
for RW in 125 100; do
  PYTHONPATH=$G/pp/src:$G/extra:$CODE PYTHONUNBUFFERED=1 PROTPARDELLE_KEEP_TRAJECTORY=0 PROTPARDELLE_EMPTY_CACHE_PER_STEP=0 HF_HUB_OFFLINE=1 /home/gridsan/cou/.conda/envs/protpardelle/bin/python $CODE/t2_stage_b.py --stage-a-dir $C/stageA --chains-file $C/units.txt --natives-dir $NAT --out-dir $C/templates_rw$RW --geom-ref $G/data/geom_pools.csv --num-steps 250 --rewind $RW --seed-offset 0 --store passing --procs 4 || exit 1
done
echo ctrl done
