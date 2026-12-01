"""Sequence-blocking targets (user RAW 450/451/459): ProteinEBM validation proteins (decoy natives of test_decoys + validation_decoys, fast-folder experimental structures) plus the bad_afdb-42 monomers. Decoy natives = every CATH unit of those PDB ids (chain sequences from the extracted store)."""
import glob
import os

D = "/home/gridsan/cou/t2cat_data"
AA = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M"}

decoy = {l.strip().lower() for f in ("test_decoys.txt", "validation_decoys.txt") for l in open(f"{D}/proteinebm_lists/{f}") if l.strip()}
out, n = [], {"decoy": 0, "ff": 0, "badafdb": 0}

name, seq = None, []
for line in open(f"{D}/cath_units.fa"):
    if line.startswith(">"):
        if name and name[5:9].lower() in decoy:
            out.append((f"decoy|{name[5:]}", "".join(seq)))
            n["decoy"] += 1
        name, seq = line[1:].strip(), []
    else:
        seq.append(line.strip())
if name and name[5:9].lower() in decoy:
    out.append((f"decoy|{name[5:]}", "".join(seq)))
    n["decoy"] += 1

for f in sorted(glob.glob(f"{D}/ff_structures/*.pdb")):
    res = {}
    for line in open(f):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            res[(line[21], line[22:27])] = AA[line[17:20]]
    out.append((f"ff|{os.path.basename(f)[:-4]}", "".join(res.values())))
    n["ff"] += 1

for f in sorted(glob.glob("/home/gridsan/cou/af2ctrl_badafdb/fasta/*.fasta")):
    s = "".join(l.strip() for l in open(f) if not l.startswith(">"))
    out.append((f"badafdb|{os.path.basename(f)[:-6]}", s))
    n["badafdb"] += 1

assert n["badafdb"] == 42 and n["ff"] >= 10 and n["decoy"] > 0, n
with open(f"{D}/block/targets.fa", "w") as fo:
    for k, s in out:
        fo.write(f">{k}\n{s}\n")
print(n, "pdb ids requested", len(decoy), "decoy PDB ids with a unit", len({k.split('|')[1][:4].lower() for k, _ in out if k.startswith('decoy')}))
