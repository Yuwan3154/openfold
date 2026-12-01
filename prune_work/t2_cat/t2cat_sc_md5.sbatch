#!/bin/bash
#SBATCH -J t2cat_md5
#SBATCH -p xeon-p8
#SBATCH -c 2
#SBATCH -t 0:15:00
#SBATCH -o /home/gridsan/cou/t2_cat_work/md5_%j.out
H=/home/gridsan/cou/.cache/huggingface/hub
md5sum /home/gridsan/cou/protpardelle-1c/model_params/weights/cc89_epoch415.pth /home/gridsan/cou/protpardelle-1c/model_params/configs/cc89.yaml $H/models--EvolutionaryScale--esmc-300m-2024-12/snapshots/*/data/weights/esmc_300m_2024_12_v0.pth
