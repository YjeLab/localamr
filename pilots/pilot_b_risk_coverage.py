"""Pilot B: risk-coverage / selective prediction on external sites.

Trains a source-only MLP on A2017 and asks: if we reject the least-confident
15-20% of target samples, does AUROC on the accepted subset approach the
in-domain level? Also reports a random-rejection baseline.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from types import SimpleNamespace

from baselines.fewshot_finetune import train_source, predict
from utils.data import get_year, official_year_map
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

SITES = ["A2018", "B2018", "C2018", "D2018"]


def selective(y, p, coverage, n_random=50, seed=0):
    conf = np.maximum(p, 1 - p)
    k = max(int(round(coverage * len(y))), 2)
    order = np.argsort(-conf)
    sel = order[:k]
    if len(np.unique(y[sel])) < 2:
        auroc = float("nan")
    else:
        auroc = roc_auc_score(y[sel], p[sel])
    err = float(np.mean((p[sel] >= 0.5).astype(int) != y[sel]))
    rng = np.random.default_rng(seed)
    ra, re = [], []
    for _ in range(n_random):
        ridx = rng.choice(len(y), size=k, replace=False)
        if len(np.unique(y[ridx])) == 2:
            ra.append(roc_auc_score(y[ridx], p[ridx]))
        re.append(float(np.mean((p[ridx] >= 0.5).astype(int) != y[ridx])))
    return auroc, err, float(np.mean(ra)) if ra else float("nan"), float(np.mean(re))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--coverages", nargs="+", type=float, default=[1.0, 0.9, 0.85, 0.8])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "risk_coverage_mlp.csv"))
    args = ap.parse_args()

    args.lr = 1e-3
    args.val_size = 0.15
    year_map = official_year_map()
    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    rows = []
    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        Xs, ys, _ = get_year("A2017").task_arrays(species, drug, year_map)
        model = train_source(Xs, ys, SimpleNamespace(hidden=args.hidden, dropout=args.dropout,
                                                     lr=args.lr, epochs=args.epochs, patience=args.patience,
                                                     batch_size=args.batch_size), 0)
        for site in args.sites:
            Xt, yt, _ = get_year(site).task_arrays(species, drug, year_map)
            if len(yt) < 50 or yt.sum() == 0:
                continue
            p = predict(model, Xt)
            full_auc = roc_auc_score(yt, p)
            for cov in args.coverages:
                a, e, ra, re = selective(yt, p, cov)
                rows.append({"task": tag, "species": species, "drug": drug, "test_site": site,
                             "coverage": cov, "n": len(yt), "auroc_full": full_auc,
                             "auroc_accepted": a, "auroc_random": ra,
                             "error_accepted": e, "error_random": re})
            print(f"{tag} {site} full {full_auc:.3f} | 80% {rows[-2]['auroc_accepted']:.3f}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()