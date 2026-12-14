"""Pilot H: label-efficient target-site adaptation.

Evidence motivating this pilot:
  - clone-grouped within-site oracle is much higher than zero-shot transfer
    for most task x site cells -> local labels carry large information
  - within-site, resistance is moderately clone-associated (in-site LOO
    cluster-only AUROC 0.55-0.65), but the clone-resistance map does NOT
    transfer across sites -> clonal ecology is local: propagate labels within
    target-site clones instead of importing source clone knowledge
  - naive full fine-tuning was flat in earlier smoke tests -> need strongly
    regularized / partial adaptation (LP, LP-FT) and transductive fusion

Methods per (task, site, k, seed):
  zero          source model as-is
  ft            naive full fine-tune on k labels (fixed epochs, low lr)
  lp            linear probe: retrain only the last linear layer on k labels
  lpft          lp then light end-to-end fine-tune
  prop          transductive fusion: source score + shrunk target-clone mean
  lp_prop       lp-adapted score + shrunk target-clone mean fusion

Usage: python pilot_adaptation.py --tasks all --ks 20 50 100 --seeds 0 1 2
Output: results/pilots/adaptation.csv
"""
from __future__ import annotations

import argparse
import copy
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
from dgcommon import train_mlp, predict_mlp, task_data
from diag_clone import load_cache

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log_scale(X):
    return np.log1p(X).astype(np.float32)


def logits_of(model, X):
    Xl = log_scale(X)
    with torch.no_grad():
        return model(torch.from_numpy(Xl).to(DEVICE)).cpu().numpy()


def finetune(model, Xl, yl, epochs, lr, freeze_features=False, seed=0, batch_size=32):
    """Fine-tune on tiny labeled set with fixed epochs (no val -- too small)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = copy.deepcopy(model)
    if freeze_features:
        for name, p in m.named_parameters():
            if not name.startswith("net.8"):  # last Linear in the MLP architecture
                p.requires_grad = False
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    X_t = torch.from_numpy(log_scale(Xl)).to(DEVICE)
    y_t = torch.from_numpy(yl.astype(np.float32)).to(DEVICE)
    pos = max(int(yl.sum()), 1)
    neg = len(yl) - pos
    pos_weight = torch.tensor(neg / max(pos, 1), device=DEVICE)
    n = len(y_t)
    m.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for start in range(0, n, batch_size):
            batch = perm[start:start + batch_size]
            if len(batch) < 2:
                continue
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                m(X_t[batch]), y_t[batch], pos_weight=pos_weight)
            loss.backward()
            opt.step()
    m.eval()
    return m


def shrunk_clone_means(y_lab, clu_lab, alpha=10.0):
    """Per-cluster shrunk resistant-mean and counts from the labeled target set."""
    pi = float(y_lab.mean()) if len(y_lab) else 0.5
    pi = min(max(pi, 1e-3), 1 - 1e-3)
    df = pd.DataFrame({"c": clu_lab, "y": y_lab})
    g = df.groupby("c").y.agg(["sum", "count"])
    stats = {}
    for c, row in g.iterrows():
        n_c, s_c = int(row["count"]), float(row["sum"])
        m_c = (s_c + alpha * pi) / (n_c + alpha)
        stats[c] = (m_c, n_c)
    return stats, pi


def fit_mixed_effects(base_logits_lab, y_lab, clu_lab, scale_free=True, sigma2=1.0,
                      epochs=400, lr=0.05):
    """MAP fit of mixed-effects logistic regression on the base model logits.

    y ~ Bernoulli(sigmoid(a*z + b + u_c)), with u_c ~ N(0, sigma2) penalty.
    Only 2 global params + one shrunk effect per labeled clone: robust at tiny k.
    """
    z = torch.tensor(base_logits_lab, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y_lab.astype(np.float32), device=DEVICE)
    clusters = sorted(set(int(c) for c in clu_lab))
    cidx = {c: i for i, c in enumerate(clusters)}
    ci = torch.tensor([cidx[int(c)] for c in clu_lab], device=DEVICE)
    a = torch.tensor([1.0], device=DEVICE, requires_grad=scale_free)
    b = torch.zeros(1, device=DEVICE, requires_grad=True)
    u = torch.zeros(len(clusters), device=DEVICE, requires_grad=True)
    params = [b, u] + ([a] if scale_free else [])
    opt = torch.optim.Adam(params, lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        eta = a * z + b + u[ci]
        nll = nn.functional.binary_cross_entropy_with_logits(eta, y)
        pen = (u ** 2).sum() / (2 * sigma2) / len(y)  # scaled per-sample
        loss = nll + pen
        loss.backward()
        opt.step()
    return {"a": float(a.detach().cpu()), "b": float(b.detach().cpu()),
            "u": {c: float(u[cidx[c]].detach().cpu()) for c in clusters}, "sigma2": sigma2}


def predict_mixed(fit, base_logits, clu_te):
    out = np.array(fit["a"] * base_logits + fit["b"], dtype=np.float64)
    u = fit["u"]
    for i, c in enumerate(clu_te):
        if c in u:
            out[i] += u[c]
    return out


def fit_sklearn_lp(model, Xl, yl):
    """Logistic regression on penultimate features with strong L2 (proper small-sample)."""
    from sklearn.linear_model import LogisticRegression
    Xz = log_scale(Xl)
    with torch.no_grad():
        H = model.net[:-1](torch.from_numpy(Xz).to(DEVICE)).cpu().numpy()
    clf = LogisticRegression(C=0.5, max_iter=2000)
    if len(np.unique(yl)) < 2:
        return None
    clf.fit(H, yl)
    return clf


def predict_sklearn_lp(model, clf, Xt):
    Xz = log_scale(Xt)
    with torch.no_grad():
        H = model.net[:-1](torch.from_numpy(Xz).to(DEVICE)).cpu().numpy()
    return clf.predict_proba(H)[:, 1]


def fuse_logits(base_logits, clu_te, stats, pi, beta=1.0, alpha=10.0):
    """logit-space fusion of model score with shrunk clone mean deviation."""
    out = base_logits.copy()
    pi_logit = np.log(pi / (1 - pi))
    for i, c in enumerate(clu_te):
        if c in stats:
            m_c, n_c = stats[c]
            m_c = min(max(m_c, 1e-3), 1 - 1e-3)
            dev = np.log(m_c / (1 - m_c)) - pi_logit
            w = min(n_c / alpha, 1.0)
            out[i] = base_logits[i] + beta * w * dev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "adaptation.csv"))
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
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}

        for site in TARGETS:
            try:
                Xte_all, yte_all, subte = task_data(site, species, drug, year_map)
            except Exception:
                continue
            if len(yte_all) < 120 or yte_all.sum() < 10 or (len(yte_all) - yte_all.sum()) < 10:
                continue
            clu_all = np.array([data["cluster_fine"][idx_by_id[s]] for s in subte.sample_id])

            for seed in args.seeds:
                src = train_mlp(Xtr, ytr, seed=seed)
                # label budget capped at 30% of target samples to keep a test set
                for k in args.ks:
                    k_eff = min(k, int(len(yte_all) * 0.3))
                    if k_eff < 10:
                        continue
                    rs = np.random.RandomState(1000 + seed)
                    lab_idx, test_idx = train_test_split(
                        np.arange(len(yte_all)), train_size=k_eff, stratify=yte_all, random_state=rs)
                    Xl, yl = Xte_all[lab_idx], yte_all[lab_idx]
                    clu_l = clu_all[lab_idx]
                    Xt, yt = Xte_all[test_idx], yte_all[test_idx]
                    clu_t = clu_all[test_idx]
                    if yt.sum() < 5 or (len(yt) - yt.sum()) < 5:
                        continue

                    preds = {}
                    zero_lab = logits_of(src, Xl)
                    preds["zero"] = logits_of(src, Xt)
                    if len(np.unique(yl)) == 2:
                        preds["ft"] = logits_of(finetune(src, Xl, yl, epochs=10, lr=1e-4, seed=seed), Xt)
                        lp_model = fit_sklearn_lp(src, Xl, yl)
                        if lp_model is not None:
                            preds["lp"] = -np.log(1 / np.clip(predict_sklearn_lp(src, lp_model, Xt), 1e-7, 1 - 1e-7) - 1)
                        lpft = copy.deepcopy(src)
                        preds["lpft"] = logits_of(finetune(lpft, Xl, yl, epochs=5, lr=1e-4, seed=seed), Xt)
                        stats, pi = shrunk_clone_means(yl, clu_l)
                        preds["prop"] = fuse_logits(preds["zero"], clu_t, stats, pi)
                        # mixed-effects: calibration-only and full clone-effect versions
                        fit_cal = fit_mixed_effects(zero_lab, yl, clu_l * 0, scale_free=True)
                        preds["me_cal"] = predict_mixed(fit_cal, preds["zero"], clu_t)
                        fit_me = fit_mixed_effects(zero_lab, yl, clu_l, scale_free=True)
                        preds["me_clone"] = predict_mixed(fit_me, preds["zero"], clu_t)
                    else:
                        stats, pi = shrunk_clone_means(yl, clu_l)
                        preds["prop"] = fuse_logits(preds["zero"], clu_t, stats, pi)

                    for method, lg in preds.items():
                        p = 1 / (1 + np.exp(-lg))
                        try:
                            auc = roc_auc_score(yt, p)
                        except ValueError:
                            continue
                        rows.append({"task": tag, "site": site, "k": k_eff, "seed": seed,
                                     "method": method, "auroc": auc,
                                     "n_test": len(yt), "n_lab": len(yl)})
                print(f"{tag} {site} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("\n=== macro mean AUROC by method x k ===", flush=True)
    print(df.pivot_table(index="method", columns="k", values="auroc", aggfunc="mean").round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
