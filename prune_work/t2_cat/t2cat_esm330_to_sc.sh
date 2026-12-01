#!/bin/bash
# Copy the exact esm 3.3.0 package of the Engaging stage-A env (esmfold2_env) to SuperCloud ~/t2cat_gen/esm330 (the SC esmfold2 env has esm 3.4.1 whose ESMC state-dict layout rejects the 3.3.0 weights file); used via PYTHONPATH, the env itself stays untouched.
set -eu
SP=/orcd/scratch/orcd/011/chenxiou/envs/esmfold2_env/lib/python3.12/site-packages
du -sh $SP/esm | tail -1
find $SP/esm -type f | wc -l
ls -d $SP/esm-*.dist-info
ssh -o BatchMode=yes SuperCloud 'mkdir -p /home/gridsan/cou/t2cat_gen/esm330'
tar -C $SP -cf - esm $(cd $SP && ls -d esm-*.dist-info) | ssh -o BatchMode=yes SuperCloud 'tar -xf - -C /home/gridsan/cou/t2cat_gen/esm330 && ls /home/gridsan/cou/t2cat_gen/esm330 && find /home/gridsan/cou/t2cat_gen/esm330 -type f | wc -l'
