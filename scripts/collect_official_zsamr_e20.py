"""Collect unified 20-epoch ZeroShotAMR transfer reruns into baseline format.

The initial results/baselines/official_resmlp_results.csv mixed the 20-epoch
in-domain run with earlier 2-epoch transfer runs.  This collector uses only the
unified patience-5 transfer outputs under outputs/official_e20 plus the matching
20-epoch in-domain reference.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, SHORT

OUTDIR = os.path.join(ROOT, "results", "official_zsamr", "outputs")
BASE_OUT = os.path.join(ROOT, "results", "baselines", "official_resmlp_results.csv")


def score_predictions(path: str, site: str, year_map: dict[str, str]) -> list[dict]:
    df = pd.read_csv(path)
    df = df[df.sample_id.map(year_map) == site]
    rows = []
    for species, drug in ALL_TASKS:
        g = df[(df.species == species) & (df.drug == drug)]
        if len(g) < 20 or g.response.nunique() < 2:
            continue
        m = compute_metrics(g.response.values, g.Predictions.values)
        rows.append({
            "model": "ResMLP-official",
            "task": SHORT[(species, drug)],
            "species": species,
            "drug": drug,
            "protocol": "in_domain" if site == "A2017" else ("temporal" if site == "A2018" else "cross_site"),
            "test_site": site,
            "n": len(g),
            "n_pos": int(g.response.sum()),
            **m,
        })
    return rows


def main() -> None:
    meta = pd.read_csv(os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv"),
                       usecols=["sample_id", "dataset_year"], low_memory=False)
    year_map = dict(zip(meta.sample_id, meta.dataset_year))
    rows = []
    rows.extend(score_predictions(
        os.path.join(OUTDIR, "official", "resmlp_A2017_e20_DRIAMS-any_specific_results", "test_set_seed0.csv"),
        "A2017", year_map))
    for site in ["A2018", "B2018", "C2018", "D2018"]:
        rows.extend(score_predictions(
            os.path.join(OUTDIR, "official_e20", f"resmlp_to_{site}_e20_DRIAMS-any_specific_results", "test_set_seed0.csv"),
            site, year_map))
    out = pd.DataFrame(rows)
    cols = ["model", "task", "species", "drug", "protocol", "test_site", "n", "n_pos",
            "auroc", "auprc", "bacc", "mcc", "brier", "ece"]
    out = out[cols]
    out.to_csv(os.path.join(ROOT, "results", "official_zsamr", "official_resmlp_results_unified_e20.csv"), index=False)
    out.to_csv(BASE_OUT, index=False)
    p = out.pivot_table(index="task", columns="test_site", values="auroc", aggfunc="first")
    print(p.round(3).to_string(), flush=True)
    print("site macro:", p.mean().round(4).to_dict(), flush=True)
    print("strict BCD macro:", round(p[["B2018", "C2018", "D2018"]].mean().mean(), 4), flush=True)
    print("wrote", BASE_OUT, flush=True)


if __name__ == "__main__":
    main()
