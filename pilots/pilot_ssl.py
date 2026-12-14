"""Pilot F: self-supervised contrastive pretraining on unlabeled multi-site spectra.

The only untested major route. Idea: SimCLR-style pretraining on ALL unlabeled
spectra of a species (all 7 site-years) with physically-motivated augmentations
(m/z shift, intensity scaling, noise, baseline offset) learns representations
invariant to technical drift while preserving biological content. A lightweight
head trained on A2017 labels should then extract mechanism-level signal that
transfers better than end-to-end ERM.

Variants per task:
  erm            end-to-end MLP baseline (reference)
  ssl_linear     frozen SSL encoder + logistic regression head
  ssl_mlp        frozen SSL encoder + small MLP head
  ssl_finetune   encoder + head fine-tuned end-to-end with lower lr

Usage: python pilot_ssl.py --tasks all --seeds 0 1 2
Output: results/pilots/ssl.csv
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

from utils.data import official_year_map, YEARS
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT
from dgcommon import task_data, species_samples, load_spectra_for, MLP
from diag_clone import load_cache
from diag_within_cluster import within_cluster_auroc

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENCODER_CACHE = os.path.join(ROOT, "results", "diag", "ssl_encoders")
os.makedirs(ENCODER_CACHE, exist_ok=True)


def log_scale(X):
    return np.log1p(X).astype(np.float32)


def augment(x, shift_max=1):
    """x: tensor [B, D] log-scaled. Physically motivated random augmentation."""
    B, D = x.shape
    out = x.clone()
    # random integer m/z shift in [-shift_max, shift_max]
    shifts = torch.randint(-shift_max, shift_max + 1, (B,), device=x.device)
    for s in shifts.unique():
        if s == 0:
            continue
        m = shifts == s
        out[m] = torch.roll(out[m], shifts=int(s), dims=1)
    # intensity scaling 0.8-1.2 (multiplicative in linear space = additive log)
    scale = torch.empty(B, 1, device=x.device).uniform_(0.8, 1.2)
    out = out * scale
    # additive gaussian noise ~1.5% of per-sample max
    noise = torch.randn_like(out) * (out.amax(dim=1, keepdim=True) * 0.015 + 1e-6)
    out = out + noise
    # random baseline offset (additive constant, small)
    offset = torch.empty(B, 1, device=x.device).uniform_(-0.02, 0.02)
    out = out + offset
    # random bin dropout 2%
    drop = torch.rand_like(out) < 0.02
    out = out.masked_fill(drop, 0.0)
    return out


class Encoder(nn.Module):
    def __init__(self, in_dim=6000, hidden=384, out_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim), nn.BatchNorm1d(out_dim), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


def ssl_pretrain(species, epochs=40, batch_size=256, lr=3e-3, hidden=384, out_dim=192,
                 proj_dim=64, temp=0.1, seed=0, max_per_site=4000):
    """SimCLR pretraining on all unlabeled spectra of a species. Cached to disk."""
    ckpt = os.path.join(ENCODER_CACHE, f"enc_{species.replace(' ', '_')}_h{hidden}_e{epochs}.pt")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if os.path.exists(ckpt):
        enc = Encoder(hidden=hidden, out_dim=out_dim).to(DEVICE)
        enc.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        enc.eval()
        return enc

    t0 = time.time()
    df = species_samples(species)
    blocks = []
    for site in YEARS:
        ids = df[df.site == site].sample_id.tolist()
        if not ids:
            continue
        if len(ids) > max_per_site:
            ids = list(np.random.RandomState(0).choice(ids, max_per_site, replace=False))
        X = load_spectra_for(site, ids)
        blocks.append(log_scale(X))
        del X
    Xall = np.concatenate(blocks, axis=0)
    print(f"  ssl pretrain {species}: {len(Xall)} spectra", flush=True)
    Xt = torch.from_numpy(Xall).to(DEVICE)

    enc = Encoder(hidden=hidden, out_dim=out_dim).to(DEVICE)
    proj = nn.Sequential(nn.Linear(out_dim, proj_dim), nn.GELU(), nn.Linear(proj_dim, proj_dim)).to(DEVICE)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xt)
    for ep in range(epochs):
        enc.train(); proj.train()
        perm = torch.randperm(n, device=DEVICE)
        ep_loss, nb = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            if len(idx) < 16:
                continue
            xb = Xt[idx]
            x1, x2 = augment(xb), augment(xb)
            opt.zero_grad()
            z1 = nn.functional.normalize(proj(enc(x1)), dim=1)
            z2 = nn.functional.normalize(proj(enc(x2)), dim=1)
            z = torch.cat([z1, z2], dim=0)
            sim = z @ z.t() / temp
            sim.fill_diagonal_(-9e15)
            b = len(z1)
            targets = torch.cat([torch.arange(b, 2 * b), torch.arange(0, b)]).to(DEVICE)
            loss = nn.functional.cross_entropy(sim, targets)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            nb += 1
        sched.step()
        if (ep + 1) % 10 == 0:
            print(f"  ssl {species} ep{ep+1} loss {ep_loss/max(nb,1):.3f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(enc.state_dict(), ckpt)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc


def encode_in_batches(enc, X, bs=2048):
    Xl = log_scale(X) if X.max() > 100 else X  # raw input expected
    out = []
    with torch.no_grad():
        for i in range(0, len(Xl), bs):
            out.append(enc(torch.from_numpy(Xl[i:i + bs]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_head(Htr, ytr, hidden=0, epochs=100, patience=15, seed=0, lr=3e-3, val_size=0.15):
    """Train logistic regression (hidden=0) or 1-layer MLP head on embeddings."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx = np.arange(len(ytr))
    tr_idx, va_idx = train_test_split(idx, test_size=val_size, stratify=ytr, random_state=seed)
    Htr_t = torch.from_numpy(Htr[tr_idx]).to(DEVICE)
    ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(DEVICE)
    Hva_t = torch.from_numpy(Htr[va_idx]).to(DEVICE)
    yva = ytr[va_idx]
    d = Htr.shape[1]
    if hidden > 0:
        head = nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU(),
                             nn.Dropout(0.2), nn.Linear(hidden, 1)).to(DEVICE)
    else:
        head = nn.Linear(d, 1).to(DEVICE)
    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    pos_weight = torch.tensor(neg / pos, device=DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_auc, best_state, stale = -1.0, None, 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(len(tr_idx), device=DEVICE)
        for start in range(0, len(tr_idx), 128):
            batch = perm[start:start + 128]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(Htr_t[batch]).squeeze(-1), ytr_t[batch], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            pva = torch.sigmoid(head(Hva_t).squeeze(-1)).cpu().numpy()
        try:
            auc = roc_auc_score(yva, pva)
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-4:
            best_auc, best_state, stale = auc, {k: v.detach().clone() for k, v in head.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head


def train_finetune(enc, Xtr, ytr, head_hidden=0, epochs=60, patience=12, seed=0,
                   lr=3e-4, head_lr=2e-3, val_size=0.15):
    """Fine-tune encoder (unfrozen) + head end-to-end."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    for p in enc.parameters():
        p.requires_grad = True
    Xl = log_scale(Xtr)
    idx = np.arange(len(ytr))
    tr_idx, va_idx = train_test_split(idx, test_size=val_size, stratify=ytr, random_state=seed)
    Xtr_t = torch.from_numpy(Xl[tr_idx]).to(DEVICE)
    ytr_t = torch.from_numpy(ytr[tr_idx].astype(np.float32)).to(DEVICE)
    Xva_t = torch.from_numpy(Xl[va_idx]).to(DEVICE)
    yva = ytr[va_idx]
    d = enc.net[-2].out_features if hasattr(enc.net[-2], "out_features") else 192
    d = 192
    head = nn.Linear(d, 1).to(DEVICE)
    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    pos_weight = torch.tensor(neg / pos, device=DEVICE)
    opt = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": lr},
        {"params": head.parameters(), "lr": head_lr},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_auc, best_state, stale = -1.0, None, 0
    for ep in range(epochs):
        enc.train(); head.train()
        perm = torch.randperm(len(tr_idx), device=DEVICE)
        for start in range(0, len(tr_idx), 128):
            batch = perm[start:start + 128]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(enc(Xtr_t[batch])).squeeze(-1), ytr_t[batch], pos_weight=pos_weight)
            loss.backward()
            opt.step()
        sched.step()
        enc.eval(); head.eval()
        with torch.no_grad():
            pva = torch.sigmoid(head(enc(Xva_t)).squeeze(-1)).cpu().numpy()
        try:
            auc = roc_auc_score(yva, pva)
        except ValueError:
            auc = 0.5
        if auc > best_auc + 1e-4:
            best_auc, best_state, stale = auc, {"enc": {k: v.detach().clone() for k, v in enc.state_dict().items()},
                                                "head": {k: v.detach().clone() for k, v in head.state_dict().items()}}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        enc.load_state_dict(best_state["enc"])
        head.load_state_dict(best_state["head"])
    enc.eval(); head.eval()
    return enc, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--ssl-epochs", type=int, default=40)
    ap.add_argument("--variants", nargs="+", default=["erm", "ssl_linear", "ssl_mlp", "ssl_finetune"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "ssl.csv"))
    args = ap.parse_args()

    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    rows = []
    encoders = {}

    species_set = sorted({s for s, _ in tasks})
    for sp in species_set:
        print(f"pretraining encoder for {sp}", flush=True)
        encoders[sp] = ssl_pretrain(sp, epochs=args.ssl_epochs, seed=0)

    for species, drug in tasks:
        tag = SHORT[(species, drug)]
        t0 = time.time()
        Xtr, ytr, subtr = task_data("A2017", species, drug, year_map)
        if len(ytr) < 200:
            continue
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        enc = encoders[species]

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
            models = {}
            if "erm" in args.variants:
                from dgcommon import train_mlp
                models["erm"] = ("torch", train_mlp(Xtr, ytr, seed=seed))
            Htr = encode_in_batches(enc, Xtr)
            if "ssl_linear" in args.variants:
                models["ssl_linear"] = ("head", train_head(Htr, ytr, hidden=0, seed=seed))
            if "ssl_mlp" in args.variants:
                models["ssl_mlp"] = ("head", train_head(Htr, ytr, hidden=96, seed=seed))
            if "ssl_finetune" in args.variants:
                import copy
                enc_copy = copy.deepcopy(enc)
                e2, h2 = train_finetune(enc_copy, Xtr, ytr, seed=seed)
                models["ssl_finetune"] = ("finetune", (e2, h2))

            for site, (Xte, yte, clu_te) in test_sets.items():
                Hte = encode_in_batches(enc, Xte)
                for variant, (kind, model) in models.items():
                    if kind == "torch":
                        from dgcommon import predict_mlp
                        p = predict_mlp(model, Xte)
                    elif kind == "head":
                        with torch.no_grad():
                            p = torch.sigmoid(model(torch.from_numpy(Hte).to(DEVICE)).squeeze(-1)).cpu().numpy()
                    else:
                        e2, h2 = model
                        with torch.no_grad():
                            Xl = torch.from_numpy(log_scale(Xte)).to(DEVICE)
                            p = torch.sigmoid(h2(e2(Xl)).squeeze(-1)).cpu().numpy()
                    try:
                        overall = roc_auc_score(yte, p)
                    except ValueError:
                        continue
                    wc, nc, nw = within_cluster_auroc(yte, p, clu_te)
                    rows.append({"task": tag, "variant": variant, "seed": seed, "site": site,
                                 "overall_auroc": overall, "within_cluster_auroc": wc, "n_test": len(yte)})
            print(f"{tag} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("\n=== macro external mean overall AUROC per variant ===", flush=True)
    print(df.groupby("variant").overall_auroc.mean().round(4).sort_values(ascending=False).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
