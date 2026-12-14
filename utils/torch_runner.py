"""Shared PyTorch training loop for the deep baselines."""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

from utils.data import get_year, official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

SITES = ["B2018", "C2018", "D2018"]


def prepare(Xtr: np.ndarray, Xte: np.ndarray, scaler: str) -> tuple[np.ndarray, np.ndarray]:
    if scaler == "standard":
        sc = StandardScaler().fit(Xtr)
        return sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    if scaler == "log":
        return np.log1p(Xtr).astype(np.float32), np.log1p(Xte).astype(np.float32)
    return Xtr.astype(np.float32), Xte.astype(np.float32)


def train_predict(build_model, Xtr, ytr, Xte, args, seed: int = 0) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xtr, Xte = prepare(Xtr, Xte, args.scaler)

    idx = np.arange(len(ytr))
    tr_idx, va_idx = train_test_split(idx, test_size=args.val_size, stratify=ytr, random_state=seed)
    Xtr_t = torch.from_numpy(Xtr[tr_idx]).to(device)
    ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(device)
    Xva_t = torch.from_numpy(Xtr[va_idx]).to(device)
    yva = ytr[va_idx]

    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    model = build_model(Xtr.shape[1], args).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_auc, best_state, stale = -1.0, None, 0
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        for start in range(0, len(tr_idx), args.batch_size):
            batch = perm[start:start + args.batch_size]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = criterion(model(Xtr_t[batch]), ytr_t[batch])
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xva_t)).cpu().numpy()
        auc = compute_metrics(yva, pva)["auroc"]
        if auc > best_auc + 1e-4:
            best_auc, best_state, stale = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xte).to(device))).cpu().numpy()


def task_arrays(year, species, drug, year_map):
    return get_year(year).task_arrays(species, drug, year_map, restrict_to_year=True)


def in_domain(species, drug, year_map, args, build_model):
    X, y, _ = task_arrays("A2017", species, drug, year_map)
    skf = StratifiedKFold(args.folds, shuffle=True, random_state=0)
    metrics = []
    for tr, te in skf.split(X, y):
        p = train_predict(build_model, X[tr], y[tr], X[te], args)
        metrics.append(compute_metrics(y[te], p))
    out = {k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    out["auroc_std"] = float(np.std([m["auroc"] for m in metrics]))
    out["auprc_std"] = float(np.std([m["auprc"] for m in metrics]))
    out.update(n_train=len(y), n_train_pos=int(y.sum()), n_test=len(y), n_test_pos=int(y.sum()), folds=args.folds)
    return out


def temporal(species, drug, year_map, args, build_model):
    Xtr, ytr, _ = task_arrays("A2017", species, drug, year_map)
    Xte, yte, _ = task_arrays("A2018", species, drug, year_map)
    if len(ytr) < 50 or len(yte) < 50 or ytr.sum() == 0 or yte.sum() == 0:
        return None
    p = train_predict(build_model, Xtr, ytr, Xte, args)
    out = compute_metrics(yte, p)
    out.update(n_train=len(ytr), n_train_pos=int(ytr.sum()), n_test=len(yte), n_test_pos=int(yte.sum()))
    return out


def cross_site(species, drug, year_map, args, build_model):
    Xtr, ytr, _ = task_arrays("A2017", species, drug, year_map)
    if len(ytr) < 50 or ytr.sum() == 0:
        return []
    rows = []
    for site in SITES:
        Xte, yte, _ = task_arrays(site, species, drug, year_map)
        if len(yte) < 50 or yte.sum() == 0:
            continue
        p = train_predict(build_model, Xtr, ytr, Xte, args)
        out = compute_metrics(yte, p)
        out.update(n_train=len(ytr), n_train_pos=int(ytr.sum()), n_test=len(yte), n_test_pos=int(yte.sum()))
        out["test_site"] = site
        rows.append(out)
    return rows


def base_parser(model_name: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--protocol", choices=["in_domain", "temporal", "cross_site", "all"], default="all")
    ap.add_argument("--scaler", choices=["standard", "log", "none"], default="log")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--val-size", type=float, default=0.15)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baselines", f"{model_name}_results.csv"))
    return ap


def run(model_name: str, build_model, args) -> None:
    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        base = {"task": tag, "species": species, "drug": drug, "scaler": args.scaler}
        t0 = time.time()
        if args.protocol in ("in_domain", "all"):
            out = in_domain(species, drug, year_map, args, build_model)
            rows.append({**base, "protocol": "in_domain", "test_site": "A2017", **out})
            print(f"{tag} in_domain AUROC {out['auroc']:.3f}", flush=True)
        if args.protocol in ("temporal", "all"):
            out = temporal(species, drug, year_map, args, build_model)
            if out:
                rows.append({**base, "protocol": "temporal", "test_site": "A2018", **out})
                print(f"{tag} temporal  AUROC {out['auroc']:.3f}", flush=True)
        if args.protocol in ("cross_site", "all"):
            for out in cross_site(species, drug, year_map, args, build_model):
                rows.append({**base, "protocol": "cross_site", **out})
                print(f"{tag} {out['test_site']} AUROC {out['auroc']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"  {tag} done in {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")