#!/bin/bash
#SBATCH --job-name=f2cpar_sample
#SBATCH --partition=pi_so3
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=/orcd/compute/so3/002/chenxi/t2_cat/logs/f2cpar_sample_%j.log
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"; conda deactivate 2>/dev/null; conda activate cue_openfold
mkdir -p /orcd/compute/so3/002/chenxi/t2_cat/f2c_parity
python /orcd/compute/so3/002/chenxi/t2_cat/f2c_parity/sample_t8.py || exit 1
ssh -o BatchMode=yes SuperCloud "mkdir -p t2cat_data/f2c_parity" || exit 1
rsync -a -e "ssh -o BatchMode=yes" /orcd/compute/so3/002/chenxi/t2_cat/f2c_parity/ SuperCloud:t2cat_data/f2c_parity/ --exclude='*.py' --exclude='*.sbatch'
exit $?
