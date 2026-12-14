"""Repeated paired site-contamination control.

For each task and target site, repeat the 80/20 target split across several
split seeds. In every repeat, the proper A2017-only model and the contaminated
A2017+target model are evaluated on exactly the same held-out target isolates.
This removes the test-composition mismatch of the original diagnostic while
averaging over small-test-split noise.

Outputs:
  results/diag/contamination_repeated.csv  (one row per split repeat)
  results/diag/contamination.csv           (task/site means across repeats)
  results/diag/contamination_report.md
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import train_mlp, predict_mlp, task_data

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
SPLIT_SEEDS = [0, 1, 2, 3, 4]
OUT = os.path.join(ROOT, "results", "diag")


def main():
    year_map = official_year_map()
    rows = []
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        Xtr, ytr, _ = task_data("A2017", species, drug, year_map)
        if len(ytr) < 200:
            continue
        proper_model = train_mlp(Xtr, ytr, seed=0)
        for site in TARGETS:
            try:
                Xte, yte, _ = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte) < 150 or yte.sum() < 15 or (len(yte) - yte.sum()) < 15:
                continue
            for split_seed in SPLIT_SEEDS:
                Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
                    Xte, yte, test_size=0.2, stratify=yte, random_state=split_seed)
                proper = roc_auc_score(yc_te, predict_mlp(proper_model, Xc_te))
                Xmix = np.concatenate([Xtr, Xc_tr], axis=0)
                ymix = np.concatenate([ytr, yc_tr], axis=0)
                mc = train_mlp(Xmix, ymix, seed=0)
                contaminated = roc_auc_score(yc_te, predict_mlp(mc, Xc_te))
                rows.append({"task": tag, "site": site, "split_seed": split_seed,
                             "proper": proper, "contaminated": contaminated,
                             "n_target_test": len(yc_te)})
                print(f"{tag} {site} split{split_seed}: proper {proper:.3f} contaminated {contaminated:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "contamination_repeated.csv"), index=False)
        print(f"{tag} done ({time.time()-t0:.0f}s)", flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(OUT, "contamination_repeated.csv"), index=False)
    agg = raw.groupby(["task", "site"], as_index=False).agg(
        proper=("proper", "mean"), contaminated=("contaminated", "mean"),
        n_target=("n_target_test", "mean"), n_splits=("split_seed", "count"))
    agg["inflation"] = agg.contaminated - agg.proper
    agg.to_csv(os.path.join(OUT, "contamination.csv"), index=False)

    lines = ["# Repeated paired site-contamination control",
             "proper = train A2017 only; contaminated = train A2017 + 80% of target site.",
             "Within each repeat both models are scored on the same held-out 20%; rows are means across split seeds 0-4.\n"]
    for col, title in [("proper", "Proper transfer AUROC"), ("contaminated", "Contaminated AUROC"), ("inflation", "Inflation")]:
        piv = agg.pivot_table(index="task", columns="site", values=col)
        lines.append(f"\n## {title}\n")
        lines.append(piv.round(3).to_markdown())
    lines.append(f"\n\nMacro means: proper {agg.proper.mean():.3f}, contaminated {agg.contaminated.mean():.3f}, inflation +{agg.inflation.mean():.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "contamination_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("repeated contamination diagnostic done", flush=True)


if __name__ == "__main__":
    main()
