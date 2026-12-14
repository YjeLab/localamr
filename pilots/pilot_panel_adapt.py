"""Pilot I: panel-based multi-drug adaptation with shared clonal effects.

Key structural facts exploited (nobody in this literature uses them):
  1. Clinical labs test full AST panels: k adapted isolates give labels for
     MANY drugs at once, not just one task.
  2. Multidrug resistance means a clone's resistance propensity is shared
     across drugs: the clone random effect is a cross-drug latent factor.

Method (per species):
  - base: per-task source MLPs trained on A2017 -> base logits z_{i,d}
  - adapt: y_{i,d} ~ sigmoid(a_d*z_{i,d} + b_d + lam_d*u_{c(i)})
    with u_c ~ N(0, sigma2) SHARED across the species' drugs
    fitted by MAP on the labeled isolates' full panel (missing labels masked)
  - ablations:
      zero        no adaptation
      me_single   mixed-effects per task independently (single-task adaptation)
      me_panel    shared clone effect across drugs (full panel)
      me_panel_nz as me_panel but clone effect only (a,b fixed) -- isolate contributions
      cal_only    per-task calibration intercepts only (no clone effects)

Usage: python pilot_panel_adapt.py --species 'Escherichia coli' --ks 25 50 100 --seeds 0 1 2
Output: results/pilots/panel_adapt.csv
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


def sample_panel(year, species, drugs, year_map):
    """Return per-isolate multi-drug label matrix for a site-year.

    Returns dict: sample_ids (intersection order), X spectra, Y [n, n_drugs]
    with NaN for missing labels, clu cluster ids.
    """
    per_drug = {}
    for drug in drugs:
        try:
            X, y, sub = task_data(year, species, drug, year_map)
        except Exception:
            continue
        per_drug[drug] = (X, y, sub)
    if not per_drug:
        return None
    # union of sample ids preserving spectra from any drug table (same spectra)
    all_ids = sorted(set().union(*[set(v[2].sample_id) for v in per_drug.values()]))
    # spectra lookup: use the first drug that has the sample
    first = {}
    for drug, (X, y, sub) in per_drug.items():
        for i, sid in enumerate(sub.sample_id):
            if sid not in first:
                first[sid] = (drug, i)
    drug0 = list(per_drug)[0]
    X0, _, sub0 = per_drug[drug0]
    # build a global row index per sample id within each drug table
    Xout = np.zeros((len(all_ids), X0.shape[1]), dtype=np.float32)
    Y = np.full((len(all_ids), len(drugs)), np.nan, dtype=np.float32)
    for j, sid in enumerate(all_ids):
        d0, i0 = first[sid]
        Xout[j] = per_drug[d0][0][i0]
    for dcol, drug in enumerate(drugs):
        if drug not in per_drug:
            continue
        Xd, yd, subd = per_drug[drug]
        pos = {sid: i for i, sid in enumerate(subd.sample_id)}
        for j, sid in enumerate(all_ids):
            if sid in pos:
                Y[j, dcol] = yd[pos[sid]]
    return {"ids": all_ids, "X": Xout, "Y": Y, "drugs": drugs}


def fit_shared_clone_panel(Z_lab, Y_lab, clu_lab, sigma2=1.0, epochs=500, lr=0.05,
                           fit_scale=True):
    """MAP fit of shared-clone-effect panel model.

    Z_lab: [n, d] base logits; Y_lab: [n, d] with NaN missing; clu_lab: [n]
    eta_{i,d} = a_d*z + b_d + lam_d * u_c ; lam normalized with lam_0=1 fixed scale
    """
    n, d = Z_lab.shape
    z = torch.tensor(Z_lab, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(np.nan_to_num(Y_lab, nan=0.0), dtype=torch.float32, device=DEVICE)
    mask = torch.tensor(~np.isnan(Y_lab), dtype=torch.bool, device=DEVICE)
    clusters = sorted(set(int(c) for c in clu_lab))
    cidx = {c: i for i, c in enumerate(clusters)}
    ci = torch.tensor([cidx[int(c)] for c in clu_lab], device=DEVICE)
    a = torch.ones(d, device=DEVICE, requires_grad=fit_scale)
    b = torch.zeros(d, device=DEVICE, requires_grad=True)
    lam = torch.ones(d, device=DEVICE, requires_grad=True)
    u = torch.zeros(len(clusters), device=DEVICE, requires_grad=True)
    params = [b, lam, u] + ([a] if fit_scale else [])
    opt = torch.optim.Adam(params, lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        eta = a.unsqueeze(0) * z + b.unsqueeze(0) + (lam.unsqueeze(0) * u[ci].unsqueeze(1))
        nll = nn.functional.binary_cross_entropy_with_logits(eta[mask], y[mask])
        pen = (u ** 2).sum() / (2 * sigma2) / max(int(mask.sum().item()), 1)
        loss = nll + pen
        loss.backward()
        opt.step()
    return {"a": a.detach().cpu().numpy(), "b": b.detach().cpu().numpy(),
            "lam": lam.detach().cpu().numpy(),
            "u": {c: float(u[cidx[c]].detach().cpu()) for c in clusters}}


def predict_panel(fit, Z_te, clu_te):
    n, d = Z_te.shape
    out = Z_te * fit["a"][None, :] + fit["b"][None, :]
    uu = np.array([fit["u"].get(int(c), 0.0) for c in clu_te])
    out = out + fit["lam"][None, :] * uu[:, None]
    return out


def fit_cal_only(Z_lab, Y_lab, epochs=500, lr=0.05):
    """Per-drug scale+intercept calibration, no clone effects."""
    n, d = Z_lab.shape
    z = torch.tensor(Z_lab, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(np.nan_to_num(Y_lab, nan=0.0), dtype=torch.float32, device=DEVICE)
    mask = torch.tensor(~np.isnan(Y_lab), dtype=torch.bool, device=DEVICE)
    a = torch.ones(d, device=DEVICE, requires_grad=True)
    b = torch.zeros(d, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([a, b], lr=lr)
    for ep in range(epochs):
        opt.zero_grad()
        eta = a.unsqueeze(0) * z + b.unsqueeze(0)
        loss = nn.functional.binary_cross_entropy_with_logits(eta[mask], y[mask])
        loss.backward()
        opt.step()
    return {"a": a.detach().cpu().numpy(), "b": b.detach().cpu().numpy(),
            "lam": np.zeros(d), "u": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="+", default=[25, 50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "panel_adapt.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    species_tasks = {}
    for species, drug in ALL_TASKS:
        species_tasks.setdefault(species, []).append(drug)

    rows = []
    for species, drugs in species_tasks.items():
        t0 = time.time()
        data = load_cache(species)
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        # train per-task source models once per seed inside loop
        src_panels = {}
        tr_panel = sample_panel("A2017", species, drugs, year_map)
        if tr_panel is None:
            continue
        model_cache = {}
        for site in TARGETS:
            te_panel = sample_panel(site, species, drugs, year_map)
            if te_panel is None or len(te_panel["ids"]) < 120:
                continue
            Xte_all = te_panel["X"]
            Yte = te_panel["Y"]
            ids_te = te_panel["ids"]
            clu_te_all = np.array([data["cluster_fine"][idx_by_id[s]] for s in ids_te])

            # require at least some labels per drug
            valid_drugs = [j for j in range(len(drugs))
                           if np.sum(~np.isnan(Yte[:, j])) >= 120]
            if not valid_drugs:
                continue

            for seed in args.seeds:
                # train per-task source models (cached across sites)
                key = seed
                if key not in model_cache:
                    models = {}
                    for j, drug in enumerate(drugs):
                        Xtr, ytr, _ = task_data("A2017", species, drug, year_map)
                        if len(ytr) >= 200:
                            models[drug] = train_mlp(Xtr, ytr, seed=seed)
                    model_cache[key] = models
                models = model_cache[key]
                if len(models) != len(drugs):
                    continue
                for k in args.ks:
                    k_eff = min(k, int(len(ids_te) * 0.3))
                    if k_eff < 10:
                        continue
                    rs = np.random.RandomState(1000 + seed)
                    # sample isolates stratified by the first valid drug's label
                    y0 = np.nan_to_num(Yte[:, valid_drugs[0]], nan=-1)
                    strat_ok = (y0 >= 0).all() and len(np.unique(y0)) == 2
                    lab_idx, test_idx = train_test_split(
                        np.arange(len(ids_te)), train_size=k_eff,
                        stratify=y0 if strat_ok else None, random_state=rs)
                    clu_l = clu_te_all[lab_idx]
                    clu_t = clu_te_all[test_idx]

                    # base logits matrices for labeled and test isolates
                    Zl = np.zeros((len(lab_idx), len(drugs)), dtype=np.float32)
                    Zt = np.zeros((len(test_idx), len(drugs)), dtype=np.float32)
                    for j, drug in enumerate(drugs):
                        Zl[:, j] = logits_of(models[drug], Xte_all[lab_idx])
                        Zt[:, j] = logits_of(models[drug], Xte_all[test_idx])
                    Yl = Yte[lab_idx]
                    Yt = Yte[test_idx]

                    fits = {
                        "zero": {"a": np.ones(len(drugs)), "b": np.zeros(len(drugs)),
                                 "lam": np.zeros(len(drugs)), "u": {}},
                        "cal_only": fit_cal_only(Zl, Yl),
                        "me_panel": fit_shared_clone_panel(Zl, Yl, clu_l, fit_scale=True),
                        "me_panel_nz": fit_shared_clone_panel(Zl, Yl, clu_l, fit_scale=False),
                    }
                    for method, fit in fits.items():
                        eta = predict_panel(fit, Zt, clu_t)
                        for j, drug in enumerate(drugs):
                            if j not in valid_drugs:
                                continue
                            m = ~np.isnan(Yt[:, j])
                            yy = Yt[m, j]
                            if m.sum() < 40 or len(np.unique(yy)) < 2:
                                continue
                            tag = SHORT.get((species, drug), f"{species}-{drug}")
                            if method == "zero":
                                pass
                            pp = 1 / (1 + np.exp(-eta[m, j]))
                            try:
                                auc = roc_auc_score(yy, pp)
                            except ValueError:
                                continue
                            rows.append({"species": species, "task": tag, "drug": drug,
                                         "site": site, "k": k_eff, "seed": seed,
                                         "method": method, "auroc": auc, "n_test": int(m.sum())})
                print(f"{species} {site} seed{seed} done ({time.time()-t0:.0f}s)", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    if len(df):
        print("\n=== macro mean AUROC by method x k ===", flush=True)
        print(df.pivot_table(index="method", columns="k", values="auroc", aggfunc="mean").round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
