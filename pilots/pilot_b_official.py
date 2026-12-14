"""Pilot B on official ZeroShotAMR predictions."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
from sklearn.metrics import roc_auc_score

from pilots.pilot_b_risk_coverage import selective
from utils.tasks import ALL_TASKS, SHORT

BASE = os.path.join(ROOT, "results", "official_zsamr", "outputs", "official")
SITES = ["A2018", "B2018", "C2018", "D2018"]
COVS = [1.0, 0.9, 0.85, 0.8]


def path_for(site: str) -> str:
    name = f"resmlp_to_{site}_DRIAMS-any_specific_results" if site != "A2017" else "resmlp_A2017_e20_DRIAMS-any_specific_results"
    return os.path.join(BASE, name, "test_set_seed0.csv")


def main() -> None:
    rows = []
    for site in ["A2017"] + SITES:
        p = path_for(site)
        if not os.path.exists(p):
            print("missing", p)
            continue
        df = pd.read_csv(p)
        if site == "A2017":
            off = pd.read_csv(os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv"),
                              usecols=["sample_id", "dataset_year"])
            ym = dict(zip(off.sample_id, off.dataset_year))
            df = df[df.sample_id.map(ym) == "A2017"]
        for species, drug in ALL_TASKS:
            g = df[(df.species == species) & (df.drug == drug)]
            if len(g) < 50 or g.response.nunique() < 2:
                continue
            y = g.response.to_numpy()
            prob = g.Predictions.to_numpy()
            full = roc_auc_score(y, prob)
            for cov in COVS:
                a, e, ra, re = selective(y, prob, cov)
                rows.append({"task": SHORT[(species, drug)], "test_site": site, "coverage": cov,
                             "n": len(g), "auroc_full": full, "auroc_accepted": a,
                             "auroc_random": ra, "error_accepted": e, "error_random": re})
    out = os.path.join(ROOT, "results", "pilots", "risk_coverage_official.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()