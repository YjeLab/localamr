"""Pilot E: clone-aware robust learning for cross-site/cross-year AMR transfer.

Motivated by diagnostics (results/diag/within_cluster.csv):
  - cluster-only prediction is random externally (0.503): lineage composition
    does not transfer
  - within-cluster AUROC degrades in-domain 0.718 -> external 0.619: the
    mechanism-level signal learned by ERM is partly clone-specific and does
    not generalize across clones/sites

Hypothesis: objectives that force consistency of the resistance signal ACROSS
clones learn mechanism-universal features that transfer better.

Variants (all use the same MLP architecture, <1M params, log-scaled spectra):
  erm        baseline MLP
  reweight   inverse-frequency weighting of (cluster x label) cells
  groupdro   worst-group DRO over fine clusters
  scl        supervised-contrastive encoder (positives = same label, different
             cluster) + linear probe
  erm_align  erm + target-site integer m/z shift correction (unlabeled)

Usage: python pilot_clone_robust.py --tasks core --seeds 0 1 2 --variants erm reweight ...
Output: results/pilots/clone_robust.csv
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
from diag_within_cluster import within_cluster_auroc

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_scale(X):
    return np.log1p(X).astype(np.float32)


class Trainer:
    """Flexible MLP trainer supporting sample weights, group DRO, two-stage."""

    def __init__(self, in_dim=6000, hidden=128, dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 epochs=80, patience=12, batch_size=128, val_size=0.15, seed=0):
        self.args = dict(hidden=hidden, dropout=dropout, lr=lr, weight_decay=weight_decay,
                         epochs=epochs, patience=patience, batch_size=batch_size)
        self.in_dim = in_dim
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.batch_size = batch_size
        self.val_size = val_size
        self.seed = seed

    def fit(self, Xtr, ytr, sample_weight=None, groups=None, mode="erm"):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xtr = log_scale(Xtr)
        idx = np.arange(len(ytr))
        tr_idx, va_idx = train_test_split(idx, test_size=self.val_size, stratify=ytr, random_state=self.seed)
        Xtr_t = torch.from_numpy(Xtr[tr_idx]).to(DEVICE)
        ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(DEVICE)
        Xva_t = torch.from_numpy(Xtr[va_idx]).to(DEVICE)
        yva = ytr[va_idx]
        sw = None
        if sample_weight is not None:
            sw = torch.from_numpy(sample_weight[tr_idx].astype(np.float32)).to(DEVICE)
        gr = None
        if groups is not None:
            gr = torch.from_numpy(groups[tr_idx]).to(DEVICE)

        pos = max(int(ytr.sum()), 1)
        neg = len(ytr) - pos
        pos_weight = torch.tensor(neg / pos, device=DEVICE)
        model = MLP(Xtr.shape[1], self.hidden, self.dropout).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        # DRO state
        if mode == "groupdro" and gr is not None:
            uniq = torch.unique(gr)
            group_w = torch.ones(len(uniq), device=DEVICE) / len(uniq)
            gid = torch.searchsorted(uniq, gr)
            dro_eta = 0.01
        else:
            group_w, gid = None, None

        best_auc, best_state, stale = -1.0, None, 0
        for ep in range(self.epochs):
            model.train()
            perm = torch.randperm(len(tr_idx), device=DEVICE)
            for start in range(0, len(tr_idx), self.batch_size):
                batch = perm[start:start + self.batch_size]
                if len(batch) < 2:
                    continue
                opt.zero_grad()
                logits = model(Xtr_t[batch])
                loss_vec = nn.functional.binary_cross_entropy_with_logits(
                    logits, ytr_t[batch], pos_weight=pos_weight, reduction="none")
                if mode == "reweight" and sw is not None:
                    loss = (loss_vec * sw[batch]).sum() / sw[batch].sum()
                elif mode == "groupdro" and group_w is not None:
                    gb = gid[batch]
                    losses = torch.zeros_like(group_w)
                    counts = torch.zeros_like(group_w)
                    losses.scatter_add_(0, gb, loss_vec)
                    counts.scatter_add_(0, gb, torch.ones_like(loss_vec))
                    mask = counts > 0
                    mean_losses = torch.where(mask, losses / torch.clamp(counts, min=1), torch.zeros_like(losses))
                    loss = (group_w * mean_losses)[mask].sum()
                else:
                    loss = loss_vec.mean()
                loss.backward()
                opt.step()
            if mode == "groupdro" and group_w is not None:
                with torch.no_grad():
                    # exponentiated gradient ascent on group weights using full-train losses
                    logits_all = model(Xtr_t)
                    lv = nn.functional.binary_cross_entropy_with_logits(
                        logits_all, ytr_t, pos_weight=pos_weight, reduction="none")
                    losses = torch.zeros_like(group_w)
                    counts = torch.zeros_like(group_w)
                    losses.scatter_add_(0, gid, lv)
                    counts.scatter_add_(0, gid, torch.ones_like(lv))
                    mask = counts > 0
                    mean_losses = torch.where(mask, losses / torch.clamp(counts, min=1), torch.zeros_like(losses))
                    group_w = group_w * torch.exp(dro_eta * mean_losses)
                    group_w = group_w / group_w.sum()
            scheduler.step()
            model.eval()
            with torch.no_grad():
                pva = torch.sigmoid(model(Xva_t)).cpu().numpy()
            try:
                auc = roc_auc_score(yva, pva)
            except ValueError:
                auc = 0.5
            if auc > best_auc + 1e-4:
                best_auc, best_state, stale = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return model

    def fit_scl(self, Xtr, ytr, groups, scl_epochs=60, probe_epochs=60):
        """Supervised contrastive encoder: positives share label but NOT cluster.

        Then train the full MLP head (or linear probe) on frozen encoder.
        Encoder = first block of the MLP (linear-bn-gelu x2); we build a small
        encoder + projection head, then a linear classifier on top.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        Xl = log_scale(Xtr)
        idx = np.arange(len(ytr))
        tr_idx, va_idx = train_test_split(idx, test_size=self.val_size, stratify=ytr, random_state=self.seed)
        Xtr_t = torch.from_numpy(Xl[tr_idx]).to(DEVICE)
        ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(DEVICE)
        gr_t = torch.from_numpy(groups[tr_idx]).to(DEVICE)
        Xva_t = torch.from_numpy(Xl[va_idx]).to(DEVICE)
        yva = ytr[va_idx]

        hidden = self.hidden
        encoder = nn.Sequential(
            nn.Linear(Xl.shape[1], hidden), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
        ).to(DEVICE)
        proj = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 64)).to(DEVICE)
        params = list(encoder.parameters()) + list(proj.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=scl_epochs)
        temp = 0.2

        for ep in range(scl_epochs):
            encoder.train(); proj.train()
            perm = torch.randperm(len(tr_idx), device=DEVICE)
            for start in range(0, len(tr_idx), self.batch_size):
                batch = perm[start:start + self.batch_size]
                if len(batch) < 8:
                    continue
                opt.zero_grad()
                z = proj(encoder(Xtr_t[batch]))
                z = nn.functional.normalize(z, dim=1)
                yb = ytr_t[batch]
                gb = gr_t[batch]
                sim = z @ z.t() / temp
                same_label = (yb.unsqueeze(0) == yb.unsqueeze(1))
                diff_cluster = (gb.unsqueeze(0) != gb.unsqueeze(1))
                pos_mask = (same_label & diff_cluster).float()
                pos_mask.fill_diagonal_(0)
                # supervised contrastive (Khosla): only count anchors with >=1 positive
                logits_mask = 1.0 - torch.eye(len(batch), device=DEVICE)
                exp_sim = torch.exp(sim) * logits_mask
                log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-9)
                pos_count = pos_mask.sum(1)
                mean_log_prob = (pos_mask * log_prob).sum(1) / torch.clamp(pos_count, min=1)
                valid = pos_count > 0
                if valid.sum() < 2:
                    continue
                loss = -mean_log_prob[valid].mean()
                loss.backward()
                opt.step()
            sched.step()

        # linear probe on frozen encoder with early stopping on val AUROC
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()
        clf = nn.Linear(hidden, 1).to(DEVICE)
        pos = max(int(ytr.sum()), 1)
        neg = len(ytr) - pos
        pos_weight = torch.tensor(neg / pos, device=DEVICE)
        opt2 = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=probe_epochs)
        best_auc, best_state, stale = -1.0, None, 0
        with torch.no_grad():
            Htr = encoder(Xtr_t)
            Hva = encoder(Xva_t)
        for ep in range(probe_epochs):
            clf.train()
            perm = torch.randperm(len(tr_idx), device=DEVICE)
            for start in range(0, len(tr_idx), self.batch_size):
                batch = perm[start:start + self.batch_size]
                if len(batch) < 2:
                    continue
                opt2.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    clf(Htr[batch]).squeeze(-1), ytr_t[batch], pos_weight=pos_weight)
                loss.backward()
                opt2.step()
            sched2.step()
            clf.eval()
            with torch.no_grad():
                pva = torch.sigmoid(clf(Hva).squeeze(-1)).cpu().numpy()
            try:
                auc = roc_auc_score(yva, pva)
            except ValueError:
                auc = 0.5
            if auc > best_auc + 1e-4:
                best_auc, best_state, stale = auc, {k: v.detach().clone() for k, v in clf.state_dict().items()}, 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            clf.load_state_dict(best_state)
        clf.eval()

        class SCLModel(nn.Module):
            def __init__(self, enc, c):
                super().__init__()
                self.enc, self.c = enc, c
            def forward(self, x):
                return self.c(self.enc(x)).squeeze(-1)
        return SCLModel(encoder, clf).to(DEVICE)


def predict_torch(model, Xte):
    Xl = log_scale(Xte)
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(Xl).to(DEVICE))).cpu().numpy()


def align_shift(Xte, shift):
    if shift == 0:
        return Xte
    out = np.roll(Xte, shift, axis=1)
    if shift > 0:
        out[:, :shift] = 0
    else:
        out[:, shift:] = 0
    return out


def estimate_shift(Xref_mean, Xtgt_mean, max_lag=3):
    """Integer lag maximizing Pearson corr between reference and target mean spectra."""
    best_lag, best_c = 0, -2
    a = Xref_mean - Xref_mean.mean()
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            as_, bs = a[lag:], Xtgt_mean[:-lag] - Xtgt_mean[:-lag].mean()
        elif lag < 0:
            as_, bs = a[:lag], Xtgt_mean[-lag:] - Xtgt_mean[-lag:].mean()
        else:
            as_, bs = a, Xtgt_mean - Xtgt_mean.mean()
        d = np.linalg.norm(as_) * np.linalg.norm(bs)
        c = float(as_ @ bs / d) if d > 0 else 0.0
        if c > best_c:
            best_c, best_lag = c, lag
    # note: positive lag means target is shifted up; to correct we roll target by -lag
    return best_lag, best_c


def inverse_cell_weights(y, clu):
    df = pd.DataFrame({"y": y, "c": clu})
    cnt = df.groupby(["c", "y"]).transform("count") if False else None
    # count per (cluster,label) cell
    cells = df.groupby(["c", "y"]).size().rename("n").reset_index()
    key = pd.Series(list(zip(df.c, df.y)))
    lookup = dict(zip(zip(cells.c, cells.y), cells.n))
    w = np.array([1.0 / lookup[(c, yy)] for c, yy in zip(df.c, df.y)], dtype=np.float32)
    return w / w.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--variants", nargs="+",
                    default=["erm", "reweight", "groupdro", "scl", "erm_align"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "clone_robust.csv"))
    args = ap.parse_args()

    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    rows = []

    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        Xtr, ytr, subtr = task_data("A2017", species, drug, year_map)
        if len(ytr) < 200:
            print(f"{tag}: skipping, n={len(ytr)}", flush=True)
            continue
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        clu_tr = np.array([data["cluster_fine"][idx_by_id[s]] for s in subtr.sample_id])

        # spectra per target site (loaded once)
        test_sets = {}
        for site in TARGETS:
            try:
                Xte, yte, subte = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte) < 50 or yte.sum() < 5 or (len(yte) - yte.sum()) < 5:
                continue
            clu_te = np.array([data["cluster_fine"][idx_by_id[s]] for s in subte.sample_id])
            test_sets[site] = (Xte, yte, clu_te)

        for seed in args.seeds:
            trainer = Trainer(seed=seed)
            models = {}
            for variant in args.variants:
                base = variant.replace("_align", "")
                if base == "erm":
                    models[variant] = trainer.fit(Xtr, ytr, mode="erm")
                elif base == "reweight":
                    w = inverse_cell_weights(ytr, clu_tr)
                    models[variant] = trainer.fit(Xtr, ytr, sample_weight=w, mode="reweight")
                elif base == "groupdro":
                    models[variant] = trainer.fit(Xtr, ytr, groups=clu_tr, mode="groupdro")
                elif base == "scl":
                    models[variant] = trainer.fit_scl(Xtr, ytr, clu_tr)
            for site, (Xte, yte, clu_te) in test_sets.items():
                # estimate target shift once per site using training/reference means
                for variant, model in models.items():
                    Xev = Xte
                    if variant.endswith("_align"):
                        ref_mean = log_scale(Xtr).mean(axis=0)
                        tgt_mean = log_scale(Xte).mean(axis=0)
                        lag, _ = estimate_shift(ref_mean, tgt_mean)
                        # positive lag = target shifted up; correct by rolling target down
                        Xev = align_shift(Xte, -lag) if lag != 0 else Xte
                    p = predict_torch(model, Xev)
                    try:
                        overall = roc_auc_score(yte, p)
                    except ValueError:
                        continue
                    wc, nc, nw = within_cluster_auroc(yte, p, clu_te)
                    rows.append({"task": tag, "variant": variant, "seed": seed, "site": site,
                                 "overall_auroc": overall, "within_cluster_auroc": wc,
                                 "n_test": len(yte)})
            done = ", ".join(f"{v}" for v in args.variants)
            print(f"{tag} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    ext = df.copy()
    print("\n=== macro external mean overall AUROC per variant ===", flush=True)
    print(ext.groupby("variant").overall_auroc.mean().round(4).sort_values(ascending=False).to_string(), flush=True)
    print("\n=== macro external mean within-cluster AUROC per variant ===", flush=True)
    print(ext.groupby("variant").within_cluster_auroc.mean().round(4).sort_values(ascending=False).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
