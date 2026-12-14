"""Diagnostic 3: the decisive confounding test.

Per task:
  - train MLP on full A2017, evaluate on A2018/B2018/C2018/D2018:
      * overall AUROC (matches the external numbers)
      * within-cluster AUROC (weighted mean over clusters with both classes,
        >=15 samples): how well the model discriminates resistance *within a
        lineage* — i.e. the mechanism-level signal
      * cluster-only predictor AUROC: score = A2017 cluster mean resistance
        rate — how much pure lineage-composition transfer explains
  - in-domain reference: 5-fold CV predictions on A2017, same within-cluster
    decomposition (overall vs within-cluster)

Interpretation:
  external_overall - external_within = contribution of lineage composition
  if within ~ 0.5-0.55 while overall ~ 0.63, the transferable signal is mostly
  lineage composition, not mechanism -> clone-aware method is the fix.

Output: results/diag/within_cluster.csv + within_cluster_report.md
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
from sklearn.metrics import roc_auc_score

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import DIAG_DIR, train_mlp, predict_mlp, task_data
from diag_clone import load_cache

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
MIN_CLU = 15


def within_cluster_auroc(y, p, clu, min_n=MIN_CLU):
    """Weighted mean AUROC within clusters having both classes and >= min_n."""
    total_w, acc, n_used = 0.0, 0.0, 0
    for c in np.unique(clu):
        m = clu == c
        if m.sum() < min_n:
            continue
        yy, pp = y[m], p[m]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        try:
            a = roc_auc_score(yy, pp)
        except ValueError:
            continue
        acc += a * m.sum()
        total_w += m.sum()
        n_used += 1
    if total_w == 0:
        return np.nan, 0, 0
    return acc / total_w, n_used, int(total_w)


def cluster_only_scores(train_clu, train_y, test_clu, global_rate):
    """Score each test sample by its cluster's mean resistance rate in train."""
    sums = pd.Series(train_y).groupby(train_clu).sum()
    cnts = pd.Series(train_y).groupby(train_clu).count()
    means = (sums / cnts).to_dict()
    return np.array([means.get(c, global_rate) for c in test_clu], dtype=float)


def main():
    year_map = official_year_map()
    rows = []
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}

        Xtr, ytr, subtr = task_data("A2017", species, drug, year_map)
        if len(ytr) < 200:
            print(f"{tag}: only {len(ytr)} train samples, skipping", flush=True)
            continue
        clu_tr = np.array([data["cluster_fine"][idx_by_id[s]] for s in subtr.sample_id])
        global_rate = float(ytr.mean())

        # train once on all of A2017
        model = train_mlp(Xtr, ytr, seed=0)

        # in-domain reference: 5-fold CV predictions on A2017
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        p_cv = np.zeros_like(ytr, dtype=float)
        for i, (tr, te) in enumerate(skf.split(Xtr, ytr)):
            m = train_mlp(Xtr[tr], ytr[tr], seed=i)
            p_cv[te] = predict_mlp(m, Xtr[te])
        for split_name, yy, pp, cc in (("A2017cv", ytr, p_cv, clu_tr),):
            try:
                overall = roc_auc_score(yy, pp)
            except ValueError:
                continue
            wc, nc, nw = within_cluster_auroc(yy, pp, cc)
            rows.append({"task": tag, "eval": split_name, "overall_auroc": overall,
                         "within_cluster_auroc": wc, "n_clusters_used": nc,
                         "n_samples_used": nw, "n_total": len(yy),
                         "cluster_only_auroc": np.nan})

        for site in TARGETS:
            try:
                Xte, yte, subte = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte) < 50 or yte.sum() < 5 or (len(yte) - yte.sum()) < 5:
                continue
            clu_te = np.array([data["cluster_fine"][idx_by_id[s]] for s in subte.sample_id])
            p = predict_mlp(model, Xte)
            try:
                overall = roc_auc_score(yte, p)
            except ValueError:
                continue
            wc, nc, nw = within_cluster_auroc(yte, p, clu_te)
            cp = cluster_only_scores(clu_tr, ytr, clu_te, global_rate)
            try:
                c_auc = roc_auc_score(yte, cp)
            except ValueError:
                c_auc = np.nan
            rows.append({"task": tag, "eval": site, "overall_auroc": overall,
                         "within_cluster_auroc": wc, "n_clusters_used": nc,
                         "n_samples_used": nw, "n_total": len(yte),
                         "cluster_only_auroc": c_auc})
        pd.DataFrame(rows).to_csv(os.path.join(DIAG_DIR, "within_cluster.csv"), index=False)
        print(f"{tag} done ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    lines = ["# Within-cluster decomposition\n",
             "overall = model AUROC on all samples; within = weighted mean AUROC inside fine clusters;",
             "cluster_only = prediction using only A2017 cluster mean resistance rates.\n"]
    piv = df.pivot_table(index="task", columns="eval", values="overall_auroc")
    lines.append("\n## Overall AUROC\n")
    lines.append(piv.round(3).to_markdown())
    piv = df.pivot_table(index="task", columns="eval", values="within_cluster_auroc")
    lines.append("\n## Within-cluster AUROC\n")
    lines.append(piv.round(3).to_markdown())
    piv = df.pivot_table(index="task", columns="eval", values="cluster_only_auroc")
    lines.append("\n## Cluster-only predictor AUROC (lineage composition alone)\n")
    lines.append(piv.round(3).to_markdown())
    ext = df[df["eval"].isin(TARGETS)]
    lines.append(f"\n\nMacro external means: overall {ext.overall_auroc.mean():.3f}, "
                 f"within-cluster {ext.within_cluster_auroc.mean():.3f}, "
                 f"cluster-only {ext.cluster_only_auroc.mean():.3f}")
    txt = "\n".join(lines)
    with open(os.path.join(DIAG_DIR, "within_cluster_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("within-cluster diagnostic done", flush=True)


if __name__ == "__main__":
    main()
