"""Diagnostic 4: target-site oracle ceiling.

Within-site 5-fold CV on A2018/B2018/C2018/D2018 per task: the achievable
AUROC if we could train on the target site's own labeled data. This bounds
what any adaptation method can recover, and distinguishes "information
ceiling" from "transfer failure".

Output: results/diag/oracle.csv + oracle_report.md
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from utils.data import official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import DIAG_DIR, train_mlp, predict_mlp, task_data

TARGETS = ["A2018", "B2018", "C2018", "D2018"]


def main():
    year_map = official_year_map()
    rows = []
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        for site in TARGETS:
            t0 = time.time()
            try:
                X, y, _ = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(y) < 150 or y.sum() < 15 or (len(y) - y.sum()) < 15:
                print(f"{tag} {site}: n={len(y)} too small, skipping", flush=True)
                continue
            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            aucs = []
            for i, (tr, te) in enumerate(skf.split(X, y)):
                model = train_mlp(X[tr], y[tr], seed=i)
                p = predict_mlp(model, X[te])
                try:
                    aucs.append(compute_metrics(y[te], p)["auroc"])
                except ValueError:
                    pass
            rows.append({"task": tag, "site": site, "n": len(y), "prior": float(y.mean()),
                         "oracle_auroc": float(np.mean(aucs)), "oracle_std": float(np.std(aucs))})
            print(f"{tag} {site}: oracle {np.mean(aucs):.3f} (n={len(y)}, {time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(DIAG_DIR, "oracle.csv"), index=False)

    df = pd.DataFrame(rows)
    lines = ["# Oracle: within-target-site 5-fold CV AUROC (random splits, MLP)\n"]
    piv = df.pivot_table(index="task", columns="site", values="oracle_auroc")
    lines.append(piv.round(3).to_markdown())
    lines.append(f"\n\nMacro mean over tasks x sites: {df.oracle_auroc.mean():.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(DIAG_DIR, "oracle_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("oracle diagnostic done", flush=True)


if __name__ == "__main__":
    main()
