#!/bin/bash
# 600 random T8 natives (label-chain ids) -> SuperCloud ~/t2cat_data/val_natives for the extraction cross-check.
set -eu
O=/orcd/compute/so3/002/chenxi/t2_synth_v2
shuf -n 600 --random-source=<(yes) $O/survivors.tsv | cut -f1 | grep -v '^chain$' > /tmp/val_ids_$$.txt
ssh -o BatchMode=yes SuperCloud 'mkdir -p /home/gridsan/cou/t2cat_data/val_natives'
(cd $O/work/natives && sed 's#^\(.\)\(..\)\(.*\)$#\1\2\3#' /tmp/val_ids_$$.txt | while read id; do echo "${id:1:2}/$id.npz"; done | tar -cf - -T -) | ssh -o BatchMode=yes SuperCloud 'tar -xf - -C /home/gridsan/cou/t2cat_data/val_natives && find /home/gridsan/cou/t2cat_data/val_natives -name "*.npz" | wc -l'
