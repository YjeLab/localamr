"""Verify the GigaDB-distributed Morgan fingerprints against RDKit recomputation.

The distribution documents the column (`morgan_1024_fp`) but not the radius or
toolkit.  This script fetches canonical SMILES from PubChem, rebuilds 1024-bit
Morgan fingerprints with RDKit at radii 1-4, and reports the Jaccard overlap
with the stored bit strings.
"""
from __future__ import annotations

import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data", "raw_gigadb", "drug_fingerprints_Mol_selfies.csv")
OUT = os.path.join(ROOT, "results", "diag", "morgan_verification.csv")
RADII = [1, 2, 3, 4]


def bits_from_fp(fp, n=1024):
    return np.array([bool(fp.GetBit(i)) for i in range(n)])


def main() -> None:
    df = pd.read_csv(SRC)
    rows = []
    for _, row in df.iterrows():
        name = row["drug"]
        stored = np.array([c == "1" for c in str(row["morgan_1024_fp"])])
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               + urllib.parse.quote(name) + "/property/CanonicalSMILES/TXT")
        try:
            smi = urllib.request.urlopen(url, timeout=20).read().decode().strip().split("\n")[0]
            mol = Chem.MolFromSmiles(smi)
        except Exception:
            continue
        if mol is None:
            continue
        rec = {"drug": name, "stored_ones": int(stored.sum())}
        for r in RADII:
            gen = bits_from_fp(AllChem.GetMorganFingerprintAsBitVect(mol, r, nBits=1024))
            rec[f"jaccard_r{r}"] = float((gen & stored).sum() / max((gen | stored).sum(), 1))
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.round(3).to_string(index=False))
    print("\nrows matched:", len(out), "| radius-2 exact matches:",
          int((out.jaccard_r2 > 0.999).sum()))


if __name__ == "__main__":
    main()