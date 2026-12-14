"""Pilot J: strongest label-efficient adaptation methods head-to-head.

After the failures of naive FT, LP, clonal mixed-effects, this pilot tests the
methods that actually work in CS semi-supervised domain adaptation:

  zero         source-only reference
  ft_tuned     full FT with small lr + few epochs + cosine (properly tuned)
  joint        retrain from scratch on source + target labels, target upweighted
  pseudolab    self-training: source model + confident pseudo-labels on target
               unlabeled data (no true labels at all) -- zero-shot control
  joint_pl     joint training on target labels + pseudo-labeled target unlabeled
  multi_joint  as joint, but all drugs of the species share one multi-task model
               (implemented as per-task models trained on the union of panel
               isolates for their own labels -- tests label-volume effect only)

Run per task on representative cells; multiple seeds; k in realistic budgets.

Usage: python pilot_adapt2.py --tasks core --ks 50 100 200 --seeds 0 1 2
Output: results/pilots/adapt2.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT
from dgcommon import train_mlp, predict_mlp, task_data, MLP
from diag_clone import load_cache

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_scale(X):
    return np.log1p(X).astype(np.float32)


def logits_of(model, X):
    Xl = log_scale(X)
    with torch.no_grad():
        return model(torch.from_numpy(Xl).to(DEVICE)).cpu().numpy()


def train_weighted(Xtr, ytr, wtr, hidden=128, lr=1e-3, epochs=80, patience=12,
                   seed=0, batch_size=128):
    """MLP with per-sample weights, internal validation split for early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xl = log_scale(Xtr)
    idx = np.arange(len(ytr))
    tr_idx, va_idx = train_test_split(idx, test_size=0.15, stratify=(ytr > 0.5).astype(int), random_state=seed)
    Xtr_t = torch.from_numpy(Xl[tr_idx]).to(DEVICE)
    ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(DEVICE)
    wtr_t = torch.from_numpy(wtr[tr_idx].astype(np.float32)).to(DEVICE)
    Xva_t = torch.from_numpy(Xl[va_idx]).to(DEVICE)
    va_y = ytr[va_idx]
    ntr = len(ytr_t)
    pos = max(int((ytr_t > 0.5).sum().item()), 1)
    neg = ntr - pos
    pos_weight = torch.tensor(neg / pos, device=DEVICE)
    model = MLP(Xl.shape[1], hidden, 0.2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_auc, best_state, stale = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(ntr, device=DEVICE)
        for start in range(0, ntr, batch_size):
            batch = perm[start:start + batch_size]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            lv = nn.functional.binary_cross_entropy_with_logits(
                model(Xtr_t[batch]), ytr_t[batch], pos_weight=pos_weight, reduction="none")
            loss = (lv * wtr_t[batch]).sum() / wtr_t[batch].sum()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xva_t)).cpu().numpy()
        try:
            auc = roc_auc_score(va_y, pva)
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-4:
            best_auc, best_state, stale = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def finetune_tuned(model, Xl, yl, epochs, lr, seed=0, batch_size=32):
    import copy
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_t = torch.from_numpy(log_scale(Xl)).to(DEVICE)
    y_t = torch.from_numpy(yl.astype(np.float32)).to(DEVICE)
    pos = max(int(yl.sum()), 1)
    pos_weight = torch.tensor((len(yl) - pos) / pos, device=DEVICE)
    m.train()
    for ep in range(epochs):
        perm = torch.randperm(len(y_t), device=DEVICE)
        for start in range(0, len(y_t), batch_size):
            batch = perm[start:start + batch_size]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(m(X_t[batch]), y_t[batch], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        sched.step()
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--target-weight", type=float, default=10.0)
    ap.add_argument("--methods", nargs="+", default=["zero", "ft_tuned", "joint", "pseudolab", "joint_pl"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "adapt2.csv"))
    args = ap.parse_args()

    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    rows = []

    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        Xtr, ytr, _ = task_data("A2017", species, drug, year_map)
        if len(ytr) < 200:
            continue
        for site in TARGETS:
            try:
                Xte_all, yte_all, _ = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte_all) < 150 or yte_all.sum() < 10 or (len(yte_all) - yte_all.sum()) < 10:
                continue
            for seed in args.seeds:
                src = train_mlp(Xtr, ytr, seed=seed)
                for k in args.ks:
                    k_eff = min(k, int(len(yte_all) * 0.3))
                    if k_eff < 15:
                        continue
                    rs = np.random.RandomState(1000 + seed)
                    lab_idx, test_idx = train_test_split(
                        np.arange(len(yte_all)), train_size=k_eff, stratify=yte_all, random_state=rs)
                    Xl, yl = Xte_all[lab_idx], yte_all[lab_idx]
                    Xt, yt = Xte_all[test_idx], yte_all[test_idx]
                    if yt.sum() < 5 or (len(yt) - yt.sum()) < 5:
                        continue
                    preds = {}
                    if "zero" in args.methods:
                        preds["zero"] = logits_of(src, Xt)
                    if len(np.unique(yl)) == 2:
                        if "ft_tuned" in args.methods:
                            preds["ft_tuned"] = logits_of(finetune_tuned(src, Xl, yl, epochs=5, lr=1e-4, seed=seed), Xt)
                        if "joint" in args.methods:
                            Xj = np.concatenate([Xtr, Xl])
                            yj = np.concatenate([ytr, yl.astype(np.float32)])
                            wj = np.concatenate([np.ones(len(ytr), dtype=np.float32),
                                                 np.full(len(yl), args.target_weight, dtype=np.float32)])
                            mj = train_weighted(Xj, yj, wj, seed=seed)
                            preds["joint"] = logits_of(mj, Xt)
                    # pseudo-label self-training (no true target labels)
                    if "pseudolab" in args.methods or "joint_pl" in args.methods:
                        lg = logits_of(src, Xte_all[test_idx])  # unlabeled pool = test isolates
                        p = 1 / (1 + np.exp(-lg))
                        conf = np.abs(p - 0.5)
                        thr = np.quantile(conf, 0.7)  # top-30% confidence
                        sel = conf >= thr
                        Xpl = Xt[sel]
                        ypl = (p[sel] > 0.5).astype(np.float32)
                        if "pseudolab" in args.methods and len(np.unique(ypl)) == 2:
                            Xs = np.concatenate([Xtr, Xpl])
                            ys = np.concatenate([ytr, ypl])
                            ws = np.concatenate([np.ones(len(ytr), dtype=np.float32),
                                                 np.full(len(ypl), 2.0, dtype=np.float32)])
                            mp = train_weighted(Xs, ys, ws, seed=seed)
                            preds["pseudolab"] = logits_of(mp, Xt)
                        if "joint_pl" in args.methods and len(np.unique(yl)) == 2 and len(np.unique(ypl)) == 2:
                            Xs = np.concatenate([Xtr, Xl, Xpl])
                            ys = np.concatenate([ytr, yl.astype(np.float32), ypl])
                            ws = np.concatenate([np.ones(len(ytr), dtype=np.float32),
                                                 np.full(len(yl), args.target_weight, dtype=np.float32),
                                                 np.full(len(ypl), 2.0, dtype=np.float32)])
                            mp2 = train_weighted(Xs, ys, ws, seed=seed)
                            preds["joint_pl"] = logits_of(mp2, Xt)

                    for method, lg in preds.items():
                        pp = 1 / (1 + np.exp(-lg))
                        try:
                            auc = roc_auc_score(yt, pp)
                        except ValueError:
                            continue
                        rows.append({"task": tag, "site": site, "k": k_eff, "seed": seed,
                                     "method": method, "auroc": auc, "n_test": len(yt)})
                print(f"{tag} {site} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    if len(df):
        print("\n=== macro mean AUROC by method x k ===", flush=True)
        print(df.pivot_table(index="method", columns="k", values="auroc", aggfunc="mean").round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
