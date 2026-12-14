"""Extract learned gate curves for interpretability analysis.

Retrains representative cells (cheap: ~10s each) and saves gate vectors.
Then analyzes: do different sites learn different reweightings? Are they
stable across k/seeds? Which m/z regions are up/down-weighted?
"""
import copy, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "meta"))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pilots"))

from pilot_gate_adapt import GatedModel, build_species_site, adapt_and_eval, PANEL, DEV
from pilot_hours_base import Model, load_fingerprints
from utils.data import official_year_map

def main():
    ck = torch.load(os.path.join(ROOT, "results", "pilots", "hours_base_mt_bn_raw.pt"),
                    map_location="cpu", weights_only=False)
    base = Model(6000, 1024, len(ck["species"]), ck["hidden"], ck["dropout"], ck["norm"])
    base.load_state_dict(ck["state_dict"])
    fp = torch.from_numpy(load_fingerprints(ck["drugs"])).float()
    year_map = official_year_map()
    out = {}
    for species in ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]:
        src = build_species_site(species, "A2017", year_map)
        for site in ["B2018", "C2018", "D2018"]:
            tgt = build_species_site(species, site, year_map)
            if tgt is None or len(tgt["samples"]) < 250:
                continue
            n = len(tgt["samples"])
            for k in [50, 200]:
                for seed in [0, 1]:
                    rng = np.random.default_rng(seed * 1000 + k)
                    perm = rng.permutation(n)
                    ctx_iso, test_idx = perm[:k], perm[k:]
                    gm = GatedModel(base, 6000, 200)
                    res, m = adapt_and_eval(gm, "gate_head", src, tgt, ctx_iso, test_idx,
                                            fp, ck, species, 12, 3e-3, 0.7, seed)
                    key = f"{species[:2]}_{site}_k{k}_s{seed}"
                    out[key] = m.gate_ctrl.detach().cpu().numpy()
                    print(key, "mean|ctrl|", np.abs(out[key]).mean().round(3), flush=True)
    np.savez(os.path.join(ROOT, "results", "meta", "gate_curves.npz"), **out)
    # analysis: cross-site correlation of gate directions
    keys = sorted(out)
    print("\ncross-site gate correlations (same species,k,seed):")
    for sp in ["Es", "Kl", "St"]:
        for k in [50, 200]:
            ks2 = [kk for kk in keys if kk.startswith(f"{sp}_") and f"_k{k}_" in kk]
            for a in ks2:
                for b in ks2:
                    if a < b and a.split("_")[-1] == b.split("_")[-1]:
                        ca, cb = out[a], out[b]
                        r = np.corrcoef(ca, cb)[0, 1]
                        print(f"  {a} vs {b}: r={r:.2f}")

if __name__ == "__main__":
    main()
