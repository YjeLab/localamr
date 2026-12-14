"""Pilot D: domain-stable / predictive bin selection.

Use unlabeled A2016 and A2017 spectra to estimate per-bin year shift, then keep
bins that are stable and/or predictive. Train the same MLP on selected bins.
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from pilots.pilot_a_peak_order import predict
from pilots.pilot_c_augmentation import train
from utils.data import get_year, official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

SITES = ["A2018", "B2018", "C2018", "D2018"]


def select_bins(X16, X17, y17, mode, k):
    m16, s16 = X16.mean(0), X16.std(0)
    m17, s17 = X17.mean(0), X17.std(0)
    shift = np.abs(m16 - m17) / (s16 + s17 + 1e-6)
    if mode == "var":
        score = s17
    elif mode == "stable":
        score = s17 / (shift + 1e-3)
    elif mode == "corr":
        score = np.abs(np.array([np.corrcoef(X17[:, j], y17)[0, 1] if s17[j] > 1e-9 else 0
                                 for j in range(X17.shape[1])]))
    else:
        corr = np.abs(np.array([np.corrcoef(X17[:, j], y17)[0, 1] if s17[j] > 1e-9 else 0
                                for j in range(X17.shape[1])]))
        score = corr / (shift + 1e-3)
    return np.argsort(-score)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--mode", choices=["var", "stable", "corr", "corr_stable"], default="corr_stable")
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "feature_selection.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    rows = []
    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        X17, y17, _ = get_year("A2017").task_arrays(species, drug, year_map)
        X16, y16, _ = get_year("A2016").task_arrays(species, drug, year_map)
        bins = select_bins(X16, X17, y17, args.mode, args.k)
        Xs = X17[:, bins]
        model = train(Xs, y17, SimpleNamespace(aug="none", hidden=args.hidden, dropout=args.dropout,
                                               lr=1e-3, epochs=args.epochs, patience=args.patience,
                                               batch_size=args.batch_size, seed=args.seed))
        for site in args.sites:
            Xt, yt, _ = get_year(site).task_arrays(species, drug, year_map)
            if len(yt) < 50 or yt.sum() == 0:
                continue
            p = predict(model, np.log1p(Xt[:, bins]).astype(np.float32))
            m = compute_metrics(yt, p)
            rows.append({"task": tag, "test_site": site, "mode": args.mode, "k": args.k,
                         "seed": args.seed, "n": len(yt), "n_pos": int(yt.sum()), **m})
            print(f"{tag} {site} {args.mode} k={args.k} AUROC {m['auroc']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()