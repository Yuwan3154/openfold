"""Regenerate ProteinEBM's structural hold-out from its own rule (filter_cath.py): test-decoy PDB -> all CATH 3-level (C.A.T) codes of that PDB's domains in the v4.4.0 list; validation-decoy PDB -> 4-level (C.A.T.H) codes; membrane PDBs listed in membrane_pdbs.txt. Counts only; the original strict_test_set.txt is not available."""
import pandas as pd

L = "/home/gridsan/cou/t2cat_data/proteinebm_lists"
O = "/home/gridsan/cou/t2cat_data"
dom = pd.read_csv(f"{O}/cath_v440_domains.tsv.gz", sep="\t", dtype=str)
dom["pdb"] = dom.domain_id.str[:4]
dom["cath4"] = dom["cat"] + "." + dom["H"]
test = [x.strip() for x in open(f"{L}/test_decoys.txt") if x.strip()]
val = [x.strip() for x in open(f"{L}/validation_decoys.txt") if x.strip()]
mem = {x.strip() for x in open(f"{L}/membrane_pdbs.txt") if x.strip()}
tdom = dom[dom.pdb.isin(test)]
vdom = dom[dom.pdb.isin(val)]
print(f"test decoy PDBs {len(test)}: found in the v4.4.0 list {tdom.pdb.nunique()} ({tdom.shape[0]} domains), not found: {sorted(set(test) - set(tdom.pdb))[:10]}")
print(f"validation decoy PDBs {len(val)}: found {vdom.pdb.nunique()} ({vdom.shape[0]} domains), not found: {sorted(set(val) - set(vdom.pdb))[:10]}")
test_cats = sorted(set(tdom["cat"]))
val_h = sorted(set(vdom["cath4"]) - set(f for f in []))
print(f"strict test CATs {len(test_cats)} -> domains in those CATs: {int(dom['cat'].isin(test_cats).sum())} of {len(dom)}")
print(f"validation-decoy H-level groups {len(val_h)} -> domains in those H groups (not in test CATs): {int((dom.cath4.isin(val_h) & ~dom['cat'].isin(test_cats)).sum())}")
print(f"membrane PDB list {len(mem)} entries -> CATH domains from those PDBs: {int(dom.pdb.isin(mem).sum())}; CATH PDB entries {dom.pdb.nunique()}; sample membrane ids {sorted(mem)[:3]}")
open(f"{O}/strict_test_cats_regen.txt", "w").write("\n".join(test_cats) + "\n")
open(f"{O}/val_decoy_h_regen.txt", "w").write("\n".join(val_h) + "\n")
