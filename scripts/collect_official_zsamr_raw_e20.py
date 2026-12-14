"""Collect raw-spectra ZeroShotAMR sensitivity reruns.

The official distributed MAE matrices are trained independently within each
year and are not cross-year comparable.  As a sensitivity analysis, the
official ResMLP trainer was rerun with exactly aligned 6000-dimensional binned
spectra under the same custom split, seed, 20-epoch cap, and patience-5 rule.
This script scores those predictions on the nine core species--drug tasks and
also decomposes pooled metrics into full-matrix versus core-row pooling.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, SHORT

OUTDIR = os.path.join(ROOT, "results", "official_zsamr", "outputs", "official_raw_e20")
BASE = os.path.join(ROOT, "results", "official_zsamr")
SITES = ["A2017", "A2018", "B2018", "C2018", "D2018"]


def prediction_path(site: str) -> str:
    return os.path.join(
        OUTDIR,
        f"rawresmlp_{site}_e20_DRIAMS-any_specific_results",
        "test_set_seed0.csv",
    )


def load_site_predictions(site: str, year_map: dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(prediction_path(site))
    return df[df.sample_id.map(year_map) == site].copy()


def main() -> None:
    meta = pd.read_csv(
        os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv"),
        usecols=["sample_id", "dataset_year"],
        low_memory=False,
    )
    year_map = dict(zip(meta.sample_id, meta.dataset_year))
    rows = []
    contrast_rows = []
    core_pairs = set(ALL_TASKS)

    for site in SITES:
        df = load_site_predictions(site, year_map)
        core_mask = [(sp, drug) in core_pairs for sp, drug in zip(df.species, df.drug)]
        core = df[core_mask]
        per_auroc, per_auprc, per_prev = [], [], []

        for species, drug in ALL_TASKS:
            g = df[(df.species == species) & (df.drug == drug)]
            if len(g) < 20 or g.response.nunique() < 2:
                continue
            m = compute_metrics(g.response.values, g.Predictions.values)
            per_auroc.append(m["auroc"])
            per_auprc.append(m["auprc"])
            per_prev.append(float(g.response.mean()))
            rows.append({
                "model": "ResMLP-official-raw-sensitivity",
                "task": SHORT[(species, drug)],
                "species": species,
                "drug": drug,
                "protocol": "in_domain" if site == "A2017" else ("temporal" if site == "A2018" else "cross_site"),
                "test_site": site,
                "n": len(g),
                "n_pos": int(g.response.sum()),
                **m,
            })

        contrast_rows.append({
            "site": site,
            "pooled_full_auroc": roc_auc_score(df.response, df.Predictions),
            "pooled_core_auroc": roc_auc_score(core.response, core.Predictions),
            "per_task_auroc": sum(per_auroc) / len(per_auroc),
            "pooled_full_auprc": average_precision_score(df.response, df.Predictions),
            "pooled_core_auprc": average_precision_score(core.response, core.Predictions),
            "per_task_auprc": sum(per_auprc) / len(per_auprc),
            "full_prevalence": float(df.response.mean()),
            "core_pooled_prevalence": float(core.response.mean()),
            "per_task_prevalence": sum(per_prev) / len(per_prev),
            "n_tasks": len(per_auroc),
            "n_full_rows": len(df),
            "n_core_rows": len(core),
        })

    out = pd.DataFrame(rows)
    cols = ["model", "task", "species", "drug", "protocol", "test_site", "n", "n_pos",
            "auroc", "auprc", "bacc", "mcc", "brier", "ece"]
    out = out[cols]
    out.to_csv(os.path.join(BASE, "raw_e20_per_task_metrics.csv"), index=False)

    contrast = pd.DataFrame(contrast_rows)
    contrast.to_csv(os.path.join(BASE, "raw_e20_metric_contrast.csv"), index=False)

    p = out.pivot_table(index="task", columns="test_site", values="auroc", aggfunc="first")
    print(p.round(3).to_string(), flush=True)
    print("site macro:", p.mean().round(4).to_dict(), flush=True)
    print("strict BCD macro:", round(p[["B2018", "C2018", "D2018"]].mean().mean(), 4), flush=True)
    print(contrast.round(4).to_string(index=False), flush=True)
    print("wrote raw_e20_per_task_metrics.csv and raw_e20_metric_contrast.csv", flush=True)


if __name__ == "__main__":
    main()
