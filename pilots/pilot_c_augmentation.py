"""Pilot C: physics-inspired augmentation (domain randomization).

Train the same MLP on A2017 but randomly perturb spectra during training:
global intensity scaling, baseline offset, m/z shift, and noise.
Evaluate whether external AUROC improves over the raw/log MLP baseline.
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
from sklearn.model_selection import train_test_split
from torch import nn

from pilots.pilot_a_peak_order import MLP, predict
from utils.data import get_year, official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

SITES = ["A2018", "B2018", "C2018", "D2018"]


def augment(xb: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in ("scale", "all"):
        xb = xb * torch.empty(len(xb), 1, device=xb.device).uniform_(0.8, 1.2)
    mx = xb.max(dim=1, keepdim=True).values + 1e-6
    if mode in ("offset", "all"):
        xb = xb + torch.empty(len(xb), 1, device=xb.device).uniform_(-0.05, 0.05) * mx
    if mode in ("noise", "all"):
        xb = xb + torch.randn_like(xb) * 0.01 * mx
    if mode in ("roll", "all"):
        shift = int(torch.randint(-2, 3, (1,), device=xb.device))
        xb = torch.roll(xb, shifts=shift, dims=1)
    return xb


def train(X, y, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=0.15, stratify=y, random_state=args.seed)
    Xt = torch.from_numpy(X[tr].astype(np.float32)).to(device)
    yt = torch.from_numpy(y[tr].astype(np.float32)).to(device)
    Xv = torch.from_numpy(np.log1p(X[va]).astype(np.float32)).to(device)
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
            xb = augment(Xt[b], args.aug) if args.aug != "none" else Xt[b]
            crit(model(torch.log1p(xb)), yt[b]).backward()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--sites", nargs="+", default=SITES)
    ap.add_argument("--aug", choices=["none", "scale", "offset", "noise", "roll", "all"], default="all")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "augmentation_mlp.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    rows = []
    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        Xs, ys, _ = get_year("A2017").task_arrays(species, drug, year_map)
        model = train(Xs, ys, args)
        for site in args.sites:
            Xt, yt, _ = get_year(site).task_arrays(species, drug, year_map)
            if len(yt) < 50 or yt.sum() == 0:
                continue
            p = predict(model, np.log1p(Xt).astype(np.float32))
            m = compute_metrics(yt, p)
            rows.append({"task": tag, "species": species, "drug": drug, "test_site": site,
                         "n": len(yt), "n_pos": int(yt.sum()), "aug": args.aug, **m})
            print(f"{tag} {site} AUROC {m['auroc']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()