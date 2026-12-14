"""Build per-species meta-learning tables.

For every isolate of the three target species across all 7 site-years:
  - embedding h (256-d) from the frozen Hours base trunk (bn_raw ckpt)
  - base model logits for each panel drug (zero-shot reference feature)
  - panel label matrix (NaN where unmeasured)
  - clone cluster ids (fine/coarse) from results/diag/clusters_*.npz
  - site-year label

Output: results/meta/meta_<species>.npz
"""
import os, sys
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pilots"))

from utils.data import get_year, official_year_map, YEARS
from pilot_hours_base import Model, load_fingerprints

PANEL = {
    "Escherichia coli": ["Ciprofloxacin", "Ceftriaxone", "Cefepime", "Ceftazidime"],
    "Klebsiella pneumoniae": ["Ciprofloxacin", "Ceftriaxone", "Ceftazidime"],
    "Staphylococcus aureus": ["Oxacillin", "Clindamycin"],
}
CKPT = os.path.join(ROOT, "results", "pilots", "hours_base_mt_bn_raw.pt")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    drugs_all = ck["drugs"]
    fp = torch.from_numpy(load_fingerprints(drugs_all)).float().to(DEV)
    model = Model(6000, 1024, len(ck["species"]), ck["hidden"], ck["dropout"], ck["norm"])
    model.load_state_dict(ck["state_dict"])
    model.to(DEV).eval()
    year_map = official_year_map()

    for species, panel in PANEL.items():
        z = np.load(os.path.join(ROOT, "results", "diag", f"clusters_{species.replace(' ', '_')}.npz"), allow_pickle=True)
        clu = pd.DataFrame({"sample_id": z["sample_id"].astype(str), "cf": z["cluster_fine"], "cc": z["cluster_coarse"]})
        clu = clu.drop_duplicates("sample_id").set_index("sample_id")

        sids_all, X_all, site_all = [], [], []
        for site in YEARS:
            yd = get_year(site)
            t = yd.table
            t = t[(t.species == species) & (t.sample_id.map(year_map) == site)]
            # one row per isolate; labels filled below
            for sid in sorted(t.sample_id.unique()):
                sids_all.append(sid)
                X_all.append(np.asarray(yd.raw[yd.index[sid]], dtype=np.float32))
                site_all.append(site)
        X = np.stack(X_all)
        n = len(sids_all)
        Y = np.full((n, len(panel)), np.nan, dtype=np.float32)
        sidx = {s: i for i, s in enumerate(sids_all)}
        for site in YEARS:
            yd = get_year(site)
            t = yd.table
            t = t[(t.species == species) & (t.sample_id.map(year_map) == site)]
            for _, r in t.iterrows():
                if r.drug in panel and r.sample_id in sidx:
                    Y[sidx[r.sample_id], panel.index(r.drug)] = float(r.response)

        # embeddings + base logits
        H = np.zeros((n, ck["hidden"] // 2), dtype=np.float32)
        logits = np.zeros((n, len(panel)), dtype=np.float32)
        sp_i = ck["sp_idx"][species]
        with torch.no_grad():
            for i0 in range(0, n, 512):
                xb = torch.from_numpy(X[i0:i0 + 512]).to(DEV)  # raw preproc per ckpt
                H[i0:i0 + 512] = model.spec(xb).cpu().numpy()
                for j, d in enumerate(panel):
                    di = torch.full((xb.shape[0],), ck["dr_idx"][d], dtype=torch.long, device=DEV)
                    fpv = fp[di]
                    si = torch.full((xb.shape[0],), sp_i, dtype=torch.long, device=DEV)
                    logits[i0:i0 + 512, j] = model(xb, fpv, si).cpu().numpy()

        cf = np.array([clu.at[s, "cf"] if s in clu.index else -1 for s in sids_all], dtype=np.int32)
        cc = np.array([clu.at[s, "cc"] if s in clu.index else -1 for s in sids_all], dtype=np.int32)
        out = os.path.join(ROOT, "results", "meta", f"meta_{species.replace(' ', '_')}.npz")
        np.savez(out, sample_id=np.array(sids_all, dtype=object), site=np.array(site_all, dtype=object),
                 H=H, logits=logits, Y=Y, cf=cf, cc=cc, drugs=np.array(panel, dtype=object))
        miss = (cf < 0).mean()
        print(f"{species}: n={n} sites={dict(pd.Series(site_all).value_counts())} cluster-missing={miss:.3f} -> {out}")


if __name__ == "__main__":
    main()
