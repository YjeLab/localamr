"""Shared utilities for diagnostic experiments.

Everything here is CPU/GPU-light and reuses the locked task definitions.
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split

from utils.data import get_year, official_year_map, YEARS
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

DIAG_DIR = os.path.join(ROOT, "results", "diag")
os.makedirs(DIAG_DIR, exist_ok=True)

TARGET_SITES = ["A2018", "B2018", "C2018", "D2018"]
SPECIES_LIST = sorted({s for s, _ in ALL_TASKS})


class MLP(nn.Module):
    def __init__(self, in_dim: int = 6000, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(Xtr, ytr, hidden=128, dropout=0.2, lr=1e-3, weight_decay=1e-4,
              epochs=80, patience=12, batch_size=128, val_size=0.15, seed=0,
              scaler="log", return_model=False):
    """Train the baseline MLP; returns test-time callable model or nothing.

    Mirrors baselines/mlp_baseline.py exactly. Returns (model, scaler_fn).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    if scaler == "log":
        Xtr = np.log1p(Xtr).astype(np.float32)
    else:
        Xtr = Xtr.astype(np.float32)

    idx = np.arange(len(ytr))
    tr_idx, va_idx = train_test_split(idx, test_size=val_size, stratify=ytr, random_state=seed)
    Xtr_t = torch.from_numpy(Xtr[tr_idx]).to(device)
    ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(device)
    Xva_t = torch.from_numpy(Xtr[va_idx]).to(device)
    yva = ytr[va_idx]

    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    model = MLP(Xtr.shape[1], hidden, dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_auc, best_state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_idx), device=device)
        for start in range(0, len(tr_idx), batch_size):
            batch = perm[start:start + batch_size]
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
        try:
            auc = compute_metrics(yva, pva)["auroc"]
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


def predict_mlp(model, Xte, scaler="log") -> np.ndarray:
    device = next(model.parameters()).device
    if scaler == "log":
        Xte = np.log1p(Xte).astype(np.float32)
    else:
        Xte = Xte.astype(np.float32)
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xte).to(device))).cpu().numpy()


def species_samples(species: str) -> pd.DataFrame:
    """All (sample_id, site_year) pairs for a species, restricted to true year.

    Uses the combined long tables of every year archive; filters each sample to
    its official dataset_year so the shared global test set is not duplicated.
    """
    year_map = official_year_map()
    rows = []
    for year in YEARS:
        yd = get_year(year)
        sub = yd.table[yd.table.species == species][["sample_id"]].drop_duplicates()
        sub["site"] = year
        rows.append(sub)
    df = pd.concat(rows, ignore_index=True)
    df["true_year"] = df.sample_id.map(year_map)
    df = df[df.true_year == df.site].drop(columns=["true_year"]).reset_index(drop=True)
    return df


def load_spectra_for(year: str, sample_ids: list[str]) -> np.ndarray:
    yd = get_year(year)
    rows = np.fromiter((yd.index[s] for s in sample_ids), dtype=np.int64, count=len(sample_ids))
    return np.asarray(yd.raw[rows], dtype=np.float32)


def normalize_spectra(X: np.ndarray) -> np.ndarray:
    X = np.log1p(X.astype(np.float32))
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


def task_data(year: str, species: str, drug: str, year_map):
    return get_year(year).task_arrays(species, drug, year_map, restrict_to_year=True)
