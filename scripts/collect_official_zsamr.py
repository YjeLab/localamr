"""Collect official ZeroShotAMR per-task metrics into one table."""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "official_zsamr")
SITES = {"temporal": "A2018", "cross_site": None}


def main() -> None:
    rows = []
    in_path = os.path.join(BASE, "resmlp_A2017_e20_metrics.csv")
    if os.path.exists(in_path):
        d = pd.read_csv(in_path)
        d["protocol"] = "in_domain"
        d["test_site"] = "A2017"
        rows.append(d)
    for site in ["A2018", "B2018", "C2018", "D2018"]:
        p = os.path.join(BASE, f"resmlp_to_{site}_metrics.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        d["protocol"] = "temporal" if site == "A2018" else "cross_site"
        d["test_site"] = site
        rows.append(d)
    if not rows:
        raise SystemExit("no official metrics found")
    out = pd.concat(rows, ignore_index=True)
    out["model"] = "ResMLP-official"
    out = out[["model", "task", "species", "drug", "protocol", "test_site", "n", "n_pos",
               "auroc", "auprc", "bacc", "mcc", "brier", "ece"]]
    out.to_csv(os.path.join(BASE, "official_resmlp_results.csv"), index=False)
    p = out.pivot_table(index="task", columns="test_site", values="auroc", aggfunc="first")
    print(p.round(3).to_string())
    print("macro:", {c: round(p[c].mean(), 3) for c in p.columns})
    print("wrote official_resmlp_results.csv")


if __name__ == "__main__":
    main()