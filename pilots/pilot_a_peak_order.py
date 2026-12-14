"""Pilot A: multi-scale local relative features (peak-order surrogate).

For each bin we compute, at window sizes 15/60/150 Da (5/20/50 bins):
  - local energy share: x_i / sum(window)
  - relative-to-local-max: x_i / max(window)
These are invariant to global intensity scaling and baseline offset.
Then train a small MLP per task and compare external AUROC with raw/log MLP.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
from scipy.ndimage import convolve1d, maximum_filter1d
from sklearn.model_selection import train_test_split
from torch import nn

from utils.data import get_year, official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

SITES = ["A2018", "B2018", "C2018", "D2018"]


def local_features(X: np.ndarray, scales=(5, 20, 50), mode="local") -> np.ndarray:
    shares, rels = [], []
    for w in scales:
        s = convolve1d(X, np.ones(w, dtype=np.float32), axis=1, mode="constant")
        shares.append(X / (s + 1e-6))
        mx = maximum_filter1d(X, size=w, axis=1)
        rels.append(X / (mx + 1e-6))
    if mode == "share":
        out = shares
    elif mode == "rel":
        out = rels
    elif mode == "both":
        out = [np.log1p(X)] + shares + rels
    else:
        out = shares + rels
    return np.concatenate(out, axis=1).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train(X, y, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=0.15, stratify=y, random_state=0)
    Xt = torch.from_numpy(X[tr]).to(device)
    yt = torch.from_numpy(y[tr].astype(np.float32)).to(device)
    Xv = torch.from_numpy(X[va]).to(device)
    yv = y[va]
    pos = max(int(y[tr].sum()), 1)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(tr) - pos) / pos, device=device))
    model = MLP(X.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, stale = -1.0, None, 0
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=device)
        for s in range(0, len(tr), args.batch_size):
            b = perm[s:s + args.batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            crit(model(Xt[b]), yt[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xv)).cpu().numpy()
        auc = compute_metrics(yv, pv)["auroc"]
        if auc > best + 1e-4:
            best, best_state, stale = auc, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def predict(model, X):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X).to(device))).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--mode", choices=["local","share","rel","both"], default="local")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "peak_order_mlp.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    rows = []
    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        Xs, ys, _ = get_year("A2017").task_arrays(species, drug, year_map)
        Fs = local_features(Xs, mode=args.mode)
        model = train(Fs, ys, args)
        for site in args.sites:
            Xt, yt, _ = get_year(site).task_arrays(species, drug, year_map)
            if len(yt) < 50 or yt.sum() == 0:
                continue
            Ft = local_features(Xt, mode=args.mode)
            p = predict(model, Ft)
            m = compute_metrics(yt, p)
            rows.append({"task": tag, "species": species, "drug": drug, "test_site": site,
                         "n": len(yt), "n_pos": int(yt.sum()), **m})
            print(f"{tag} {site} AUROC {m['auroc']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()