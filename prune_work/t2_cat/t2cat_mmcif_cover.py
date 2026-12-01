"""Does the SuperCloud mmCIF store (xfer_mmcif/mmcif_cache_a6000.json keys) cover the PDB entries of the CATH v4.4.0 domains?"""
import json

import pandas as pd

store = set(json.load(open("/home/gridsan/cou/xfer_mmcif/mmcif_cache_a6000.json")))
dom = pd.read_csv("/home/gridsan/cou/t2cat_data/cath_v440_domains.tsv.gz", sep="\t", usecols=["domain_id", "length", "cat"])
dom["pdb"] = dom.domain_id.str[:4]
cath = set(dom.pdb)
miss = sorted(cath - store)
open("/home/gridsan/cou/t2cat_data/cath_missing_pdb.txt", "w").write("\n".join(miss) + "\n")
print(f"store entries {len(store)} | CATH v4.4.0 PDB entries {len(cath)} | missing from the store {len(miss)} e.g. {miss[:10]}")
print(f"domains whose entry is missing: {int(dom.pdb.isin(miss).sum())} of {len(dom)}; of those with length < 512: {int((dom.pdb.isin(miss) & (dom.length < 512)).sum())}")
