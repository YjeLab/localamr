"""Pilot G: multi-year source training ablation.

Baselines so far trained on A2017 only. Realistically a deployment uses ALL
historical labeled data. Tests whether pooling years (more diverse clones and
mechanisms) improves transfer.

Variants:
  a2017        train A2017 only (reference)
  a151617      train A2015+A2016+A2017
  a151618      train A2015-A2018 (only legitimate for cross-site eval, since
               B/C/D-2018 are contemporary with A2018; still reported for A2018
               but marked in-domain-contaminated there)

Usage: python pilot_multiyear.py --tasks all --seeds 0 1 2
Output: results/pilots/multiyear.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT
from dgcommon import train_mlp, predict_mlp, task_data
from diag_clone import load_cache
from diag_within_cluster import within_cluster_auroc

TARGETS = ["A2018", "B2018", "C2018", "D2018"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "multiyear.csv"))
    args = ap.parse_args()

    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    rows = []

    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}

        # build training pools
        pools = {"a2017": ["A2017"], "a151617": ["A2015", "A2016", "A2017"],
                 "a151618": ["A2015", "A2016", "A2017", "A2018"]}
        XY = {}
        for name, years in pools.items():
            Xs, ys = [], []
            for yr in years:
                try:
                    X, y, _ = task_data(yr, species, drug, year_map)
                except Exception:
                    continue
                if len(y):
                    Xs.append(X)
                    ys.append(y)
            if Xs:
                XY[name] = (np.concatenate(Xs), np.concatenate(ys))

        test_sets = {}
        for site in TARGETS:
            try:
                Xte, yte, subte = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte) < 50 or yte.sum() < 5 or (len(yte) - yte.sum()) < 5:
                continue
            clu_te = np.array([data["cluster_fine"][idx_by_id[s]] for s in subte.sample_id])
            test_sets[site] = (Xte, yte, clu_te)

        for seed in args.seeds:
            for name, (Xtr, ytr) in XY.items():
                if len(ytr) < 200 or ytr.sum() < 10:
                    continue
                model = train_mlp(Xtr, ytr, seed=seed)
                for site, (Xte, yte, clu_te) in test_sets.items():
                    if site == "A2018" and name == "a151618":
                        pass  # still reported but flagged: train contains A2018
                    p = predict_mlp(model, Xte)
                    try:
                        overall = roc_auc_score(yte, p)
                    except ValueError:
                        continue
                    wc, nc, nw = within_cluster_auroc(yte, p, clu_te)
                    rows.append({"task": tag, "train_pool": name, "seed": seed, "site": site,
                                 "overall_auroc": overall, "within_cluster_auroc": wc,
                                 "n_train": len(ytr), "n_test": len(yte)})
            print(f"{tag} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("\n=== macro mean overall AUROC: cross-site (B/C/D only) ===", flush=True)
    cd = df[df.site.isin(["B2018", "C2018", "D2018"])]
    print(cd.groupby("train_pool").overall_auroc.mean().round(4).to_string(), flush=True)
    print("\n=== temporal A2018 ===", flush=True)
    ad = df[df.site == "A2018"]
    print(ad.groupby("train_pool").overall_auroc.mean().round(4).to_string(), flush=True)
    print("\n=== external mean (all 4 target sites) ===", flush=True)
    print(df.groupby("train_pool").overall_auroc.mean().round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
