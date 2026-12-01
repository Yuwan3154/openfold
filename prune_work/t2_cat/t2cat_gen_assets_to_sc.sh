#!/bin/bash
# Copy the T2 generation assets (patched protpardelle src, the extra site-packages overlay, geom_pools.csv, 3 smoke natives) Engaging -> SuperCloud ~/t2cat_gen.
set -eu
R=/orcd/scratch/orcd/011/chenxiou/t2pipe
W=/orcd/compute/so3/002/chenxi/t2_synth_v2/work
G=$HOME/orcd/scratch/t2pipe_data/geom_pools.csv
SSH="ssh -o BatchMode=yes SuperCloud"
$SSH 'mkdir -p /home/gridsan/cou/t2cat_gen/work/natives /home/gridsan/cou/t2cat_gen/data'
tar -C $R -cf - --exclude=pp/model_params --exclude=pp/results pp extra | $SSH 'tar -xf - -C /home/gridsan/cou/t2cat_gen'
rsync -a -e "ssh -o BatchMode=yes" $G SuperCloud:/home/gridsan/cou/t2cat_gen/data/
for id in 1a09_A 1a28_A 1a4e_A; do
  d=${id:1:2}
  rsync -a -e "ssh -o BatchMode=yes" --relative "$W/natives/$d/$id.npz" SuperCloud:/home/gridsan/cou/t2cat_gen/tmp_rel/
done
$SSH 'cd /home/gridsan/cou/t2cat_gen && cp -r tmp_rel'"$W"'/natives/* work/natives/ && rm -rf tmp_rel && ln -sfn /home/gridsan/cou/protpardelle-1c/model_params pp/model_params && printf "1a09_A\n1a28_A\n1a4e_A\n" > data/smoke_chains.txt && find work/natives -type f && ls pp extra | head -5 && find pp extra -type f | wc -l'
