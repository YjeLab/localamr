"""Diagnostic 7: target-site oracle with CLONE-GROUPED CV.

The random-split oracle (diag_oracle) is inflated by within-site lineage
leakage. This variant uses GroupKFold with fine clusters, giving the honest
ceiling for adaptation methods that must generalize to unseen clones of the
target hospital.

Output: results/diag/oracle_cg.csv
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import train_mlp, predict_mlp, task_data
from diag_clone import load_cache

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
OUT = os.path.join(ROOT, "results", "diag")


def main():
    year_map = official_year_map()
    rows = []
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        for site in TARGETS:
            t0 = time.time()
            try:
                X, y, sub = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(y) < 150 or y.sum() < 15 or (len(y) - y.sum()) < 15:
                continue
            clu = np.array([data["cluster_fine"][idx_by_id[s]] for s in sub.sample_id])
            gkf = GroupKFold(5)
            aucs = []
            for i, (tr, te) in enumerate(gkf.split(X, y, clu)):
                if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
                    continue
                model = train_mlp(X[tr], y[tr], seed=i)
                p = predict_mlp(model, X[te])
                try:
                    aucs.append(roc_auc_score(y[te], p))
                except ValueError:
                    pass
            if not aucs:
                continue
            rows.append({"task": tag, "site": site, "n": len(y),
                         "oracle_cg_auroc": float(np.mean(aucs)), "std": float(np.std(aucs))})
            print(f"{tag} {site}: oracle-cg {np.mean(aucs):.3f} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "oracle_cg.csv"), index=False)

    df = pd.DataFrame(rows)
    print("\n=== clone-grouped oracle (honest within-site ceiling) ===", flush=True)
    print(df.pivot_table(index="task", columns="site", values="oracle_cg_auroc").round(3).to_markdown(), flush=True)
    print(f"\nmacro mean: {df.oracle_cg_auroc.mean():.3f}", flush=True)
    print("oracle-cg diagnostic done", flush=True)


if __name__ == "__main__":
    main()
