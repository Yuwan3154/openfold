#!/bin/bash
#SBATCH -J t2cat_envprobe
#SBATCH -p xeon-g6-volta
#SBATCH --gres=gpu:volta:1
#SBATCH -c 4
#SBATCH -t 0:15:00
#SBATCH -o /home/gridsan/cou/t2_cat_work/envprobe_%j.out
# SuperCloud probe for the T2 generation stack: stage A (ESMC fill) env and stage B (protpardelle) env.
source /etc/profile
nvidia-smi -L
for e in esmfold2 protpardelle; do
  echo "== env $e"
  /home/gridsan/cou/.conda/envs/$e/bin/python - <<PY
import importlib, sys
print(sys.version.split()[0])
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "", "bf16", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else "")
for m in ["numpy", "scipy", "pandas", "mdtraj", "pydssp", "esm", "hydra", "omegaconf", "protpardelle", "transformers"]:
    try:
        mod = importlib.import_module(m)
        print("OK ", m, getattr(mod, "__version__", "?"))
    except Exception as ex:
        print("MISSING", m, type(ex).__name__, str(ex)[:100])
PY
done
exit 0
