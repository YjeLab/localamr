"""Diagnostic 2: in-domain leakage test on A2017.

Compares MLP AUROC under three CV schemes per task:
  - random StratifiedKFold (the current, possibly inflated, in-domain number)
  - GroupKFold with fine clone clusters as groups (same-clone never in both)
  - GroupKFold with size-matched random groups (control for grouping effects)

If random >> clone-grouped >> random-group-control, the in-domain number is
inflated by lineage leakage and cross-site drop is largely lineage composition.

Output: results/diag/leakage.csv + leakage_report.md
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GroupKFold

from utils.data import official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import DIAG_DIR, train_mlp, predict_mlp, task_data
from diag_clone import load_cache


def cv_auroc(X, y, splits, seed_offset=0):
    aucs = []
    for i, (tr, te) in enumerate(splits):
        model = train_mlp(X[tr], y[tr], seed=i + seed_offset)
        p = predict_mlp(model, X[te])
        try:
            aucs.append(compute_metrics(y[te], p)["auroc"])
        except ValueError:
            pass
    del_splits = None
    return float(np.mean(aucs)), float(np.std(aucs)), len(aucs)


def main():
    year_map = official_year_map()
    rows = []
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        X, y, sub = task_data("A2017", species, drug, year_map)
        if len(y) < 200:
            print(f"{tag}: only {len(y)} samples, skipping", flush=True)
            continue
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        clu = np.array([data["cluster_fine"][idx_by_id[s]] for s in sub.sample_id])

        rng = np.random.RandomState(0)
        clu_shuffled = rng.permutation(clu)

        res = {"task": tag, "n": len(y), "prior": float(y.mean())}

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        m, s, k = cv_auroc(X, y, list(skf.split(X, y)))
        res.update(random_mean=m, random_std=s)

        gkf = GroupKFold(5)
        m, s, k = cv_auroc(X, y, list(gkf.split(X, y, clu)), seed_offset=100)
        res.update(clonegroup_mean=m, clonegroup_std=s)

        gkf2 = GroupKFold(5)
        m, s, k = cv_auroc(X, y, list(gkf2.split(X, y, clu_shuffled)), seed_offset=200)
        res.update(shuffledgroup_mean=m, shuffledgroup_std=s)

        rows.append(res)
        print(f"{tag}: random {res['random_mean']:.3f} | clone-grouped {res['clonegroup_mean']:.3f} "
              f"| shuffled-control {res['shuffledgroup_mean']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(DIAG_DIR, "leakage.csv"), index=False)

    df = pd.DataFrame(rows)
    lines = ["# Leakage diagnostic: random vs clone-grouped CV on A2017\n"]
    lines.append(df[["task", "n", "random_mean", "clonegroup_mean", "shuffledgroup_mean"]].round(3).to_markdown(index=False))
    lines.append(f"\n\nMacro means: random {df.random_mean.mean():.3f}, "
                 f"clone-grouped {df.clonegroup_mean.mean():.3f}, "
                 f"shuffled-control {df.shuffledgroup_mean.mean():.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(DIAG_DIR, "leakage_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("leakage diagnostic done", flush=True)


if __name__ == "__main__":
    main()
