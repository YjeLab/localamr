"""Diagnostic 6: site-contamination control experiment.

Recent DRIAMS-based papers train on the official pooled folds, in which every
fold contains all four hospitals, then report 'transfer' to DRIAMS-B/C/D.
That protocol leaks target-site (and same-clone) data into training.

This experiment quantifies the inflation per task x target site:
  proper        train A2017-only -> same held-out 20% of T      (true transfer)
  contaminated  train A2017 + 80% of target -> same 20% of T     (literature-style)
  oracle_cv     within-target 5-fold CV                         (ceiling, has own leakage)

Output: results/diag/contamination.csv + contamination_report.md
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
from sklearn.model_selection import StratifiedKFold, train_test_split

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import train_mlp, predict_mlp, task_data

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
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
        model = train_mlp(Xtr, ytr, seed=0)  # proper model, trained once
        for site in TARGETS:
            try:
                Xte, yte, _ = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte) < 150 or yte.sum() < 15 or (len(yte) - yte.sum()) < 15:
                continue
            # contaminated: add 80% of target to training, test on 20%.
            # Score the proper model on the same held-out 20%, not the full target cohort,
            # so that the comparison isolates training contamination rather than test composition.
            Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
                Xte, yte, test_size=0.2, stratify=yte, random_state=0)
            p_proper = predict_mlp(model, Xc_te)
            proper = roc_auc_score(yc_te, p_proper)
            Xmix = np.concatenate([Xtr, Xc_tr], axis=0)
            ymix = np.concatenate([ytr, yc_tr], axis=0)
            mc = train_mlp(Xmix, ymix, seed=0)
            p_cont = predict_mlp(mc, Xc_te)
            contaminated = roc_auc_score(yc_te, p_cont)

            rows.append({"task": tag, "site": site, "proper": proper,
                         "contaminated": contaminated, "n_target": len(yte)})
            print(f"{tag} {site}: proper {proper:.3f} contaminated {contaminated:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "contamination.csv"), index=False)
        print(f"{tag} done ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df["inflation"] = df.contaminated - df.proper
    lines = ["# Site-contamination control\n",
             "proper = train A2017 only; contaminated = train A2017 + 80% of target site.\n"]
    piv = df.pivot_table(index="task", columns="site", values="proper")
    lines.append("\n## Proper transfer AUROC\n")
    lines.append(piv.round(3).to_markdown())
    piv = df.pivot_table(index="task", columns="site", values="contaminated")
    lines.append("\n## Contaminated AUROC (literature-style)\n")
    lines.append(piv.round(3).to_markdown())
    piv = df.pivot_table(index="task", columns="site", values="inflation")
    lines.append("\n## Inflation (contaminated - proper)\n")
    lines.append(piv.round(3).to_markdown())
    lines.append(f"\n\nMacro means: proper {df.proper.mean():.3f}, contaminated {df.contaminated.mean():.3f}, "
                 f"inflation +{df.inflation.mean():.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(OUT, "contamination_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("contamination diagnostic done", flush=True)


if __name__ == "__main__":
    main()
