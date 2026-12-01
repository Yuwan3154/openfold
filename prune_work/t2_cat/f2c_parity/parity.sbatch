#!/bin/bash
#SBATCH -J t2cat_f2cparity
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /home/gridsan/cou/t2cat_data/f2c_parity/parity_%j.out
source /etc/profile
set -uo pipefail
D=/home/gridsan/cou/t2cat_data
R=/home/gridsan/cou/t2cat_gen/proteina_loader
PY=/home/gridsan/cou/.conda/envs/proteina/bin/python
export PYTHONPATH=$R:/home/gridsan/cou/t2cat_gen/dssp_overlay:/home/gridsan/cou/t2cat_gen/f2c_eng/Frame2seq
export FRAME2SEQ_HOME=/home/gridsan/cou/t2cat_gen/f2c_eng/Frame2seq
cd $R
git log --oneline -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
md5sum ~/Frame2ConFind/runs/f2s_v384_smoothap-pearson/best.pt
$PY $D/f2c_parity/parity.py --sample $D/f2c_parity/sample.tsv --pack /home/gridsan/cou/t2_synth_v2/pack --meta $D/t8_meta.json --f2c-parent /home/gridsan/cou/t2cat_gen/f2c_eng --checkpoint ~/Frame2ConFind/runs/f2s_v384_smoothap-pearson/best.pt --batch 8 --n-rows 50 --max-draws 8 --out $D/f2c_parity
exit $?
