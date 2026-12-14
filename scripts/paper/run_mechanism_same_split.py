"""Mechanism controls rerun on the EXACT main-adaptation split.

Reviewer request: the mechanism decomposition (frozen-feature hybrid, input
gate) must be paired with the main adaptation grid, i.e. identical 40/60
split, identical k labelled isolates, identical fixed test set.

Methods produced per (species, site, seed, k, task):
  zero        unadapted base model on the fixed test set
  frozen_xgb  XGBoost on frozen backbone features (m.spec), trained on the
              same k labelled isolates plus A2017 replay rows with the same
              0.7/0.3 loss weighting as the main recipe
  gate        multiplicative 200-control-point input gate, same rows/weights
  gate_head   gate + output head, same rows/weights

Usage:
  python scripts/paper/run_mechanism_same_split.py --ckpt results/pilots/hours_base_mt_bn_raw.pt \
      --ks 50 200 --seeds 0 1 2 --out results/pilots/mechanism_same_split.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pilots"))

import pilot_hours_adapt as pa
from pilot_hours_base import Model, load_fingerprints
from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT

DEVICE = pa.DEVICE
TARGETS = ["A2018", "B2018", "C2018", "D2018"]


def interp_matrix(n_bins=6000, n_ctrl=200):
    t_b = torch.linspace(0, 1, n_bins)
    t_c = torch.linspace(0, 1, n_ctrl)
    W = torch.zeros(n_bins, n_ctrl)
    for i in range(n_ctrl - 1):
        lo, hi = t_c[i], t_c[i + 1]
        m = (t_b >= lo) & (t_b <= hi)
        frac = (t_b[m] - lo) / (hi - lo)
        W[m, i] = 1 - frac
        W[m, i + 1] = frac
    W[0, 0] = 1.0
    W[-1, -1] = 1.0
    return W


class GatedModel(nn.Module):
    def __init__(self, base, n_bins=6000, n_ctrl=200):
        super().__init__()
        self.base = base
        self.gate_ctrl = nn.Parameter(torch.zeros(n_ctrl))
        self.register_buffer("W", interp_matrix(n_bins, n_ctrl))

    def forward(self, x, d, s):
        return self.base(x * torch.exp(self.W @ self.gate_ctrl), d, s)


def adapt_gate(base, data, fp, drug_idx, sp_i, lab_idx, epochs, lr, gate_head, seed):
    torch.manual_seed(seed)
    m = GatedModel(base).to(DEVICE)
    for p in m.parameters():
        p.requires_grad = False
    m.gate_ctrl.requires_grad = True
    if gate_head:
        for p in m.base.head.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    Y = data["Y"]
    X = pa.logt(data["X"]).to(DEVICE)
    # target rows
    ti, tj, ty = [], [], []
    for j, drug in enumerate(data["drugs"]):
        yv = Y[lab_idx, j]
        ok = ~np.isnan(yv)
        ti += list(lab_idx[ok]); tj += [j] * int(ok.sum()); ty += list(yv[ok])
    ti = torch.tensor(ti, dtype=torch.long, device=DEVICE)
    tj = torch.tensor(tj, dtype=torch.long, device=DEVICE)
    ty = torch.tensor(ty, dtype=torch.float32, device=DEVICE)
    off = data.get("src_offset")
    sY = data.get("src_Y")
    if off is not None and sY is not None:
        si, sj, sy = [], [], []
        for i in range(sY.shape[0]):
            for j in range(sY.shape[1]):
                if not np.isnan(sY[i, j]):
                    si.append(off + i); sj.append(j); sy.append(sY[i, j])
        si = torch.tensor(si, dtype=torch.long, device=DEVICE)
        sj = torch.tensor(sj, dtype=torch.long, device=DEVICE)
        sy = torch.tensor(sy, dtype=torch.float32, device=DEVICE)
    else:
        si = torch.empty(0, dtype=torch.long, device=DEVICE)
        sj = torch.empty(0, dtype=torch.long, device=DEVICE)
        sy = torch.empty(0, dtype=torch.float32, device=DEVICE)
    w_t = 0.7 / max(len(ty), 1)
    w_s = 0.3 / max(len(sy), 1)
    fp32 = fp.to(DEVICE)
    sp_t = torch.full((len(ty),), sp_i, dtype=torch.long, device=DEVICE)
    sp_s = torch.full((len(sy),), sp_i, dtype=torch.long, device=DEVICE)
    for _ in range(epochs):
        opt.zero_grad()
        out_t = m(X[ti], fp32[tj], sp_t)
        loss = (nn.functional.binary_cross_entropy_with_logits(out_t, ty, reduction="none") * w_t).sum()
        if len(sy):
            out_s = m(X[si], fp32[sj], sp_s)
            loss = loss + (nn.functional.binary_cross_entropy_with_logits(out_s, sy, reduction="none") * w_s).sum()
        loss.backward()
        opt.step()
    return m


def eval_model(model, data, fp, drug_idx, sp_i, test_idx, species, task_drugs):
    X = pa.logt(data["X"]).to(DEVICE)
    out = {}
    with torch.no_grad():
        for drug in task_drugs:
            if drug not in data["drugs"] or drug not in drug_idx:
                continue
            j = data["drugs"].index(drug)
            y = data["Y"][test_idx, j]
            keep = ~np.isnan(y)
            if keep.sum() < 20 or len(np.unique(y[keep])) < 2:
                continue
            idx = torch.tensor(test_idx[keep], dtype=torch.long, device=DEVICE)
            lg = pa.mt_forward(model, X, fp, drug_idx, sp_i, idx, drug).cpu().numpy()
            p = 1 / (1 + np.exp(-lg))
            out[drug] = {"auroc": roc_auc_score(y[keep], p),
                         "auprc": average_precision_score(y[keep], p)}
    return out


def frozen_xgb(base, data, lab_idx, test_idx, task_drugs, seed):
    X = pa.logt(data["X"]).to(DEVICE)
    with torch.no_grad():
        F = base.spec(X).cpu().numpy()
    Y = data["Y"]
    off = data.get("src_offset")
    sY = data.get("src_Y")
    out = {}
    for drug in task_drugs:
        if drug not in data["drugs"]:
            continue
        j = data["drugs"].index(drug)
        yt = Y[test_idx, j]
        keep = ~np.isnan(yt)
        if keep.sum() < 20 or len(np.unique(yt[keep])) < 2:
            continue
        yl = Y[lab_idx, j]
        ok = ~np.isnan(yl)
        if ok.sum() < 5 or len(np.unique(yl[ok])) < 2:
            continue
        Xtr = [F[lab_idx[ok]]]
        n_t = int(ok.sum())
        wtr = [np.full(n_t, 0.7 / n_t)]
        n_s = 0
        if off is not None and sY is not None:
            ys = sY[:, j]
            oks = ~np.isnan(ys)
            n_s = int(oks.sum())
            if n_s:
                Xtr.append(F[off:off + sY.shape[0]][oks])
                wtr.append(np.full(n_s, 0.3 / n_s))
        Xtr = np.vstack(Xtr)
        wtr = np.concatenate(wtr)
        # preserve the 0.7/0.3 ratio but rescale to unit mean so tree
        # regularisation (min_child_weight) operates on a normal scale
        wtr *= (n_t + n_s)
        ytr = np.concatenate([yl[ok]] + ([sY[:, j][~np.isnan(sY[:, j])]] if n_s else []))
        clf = xgb.XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
            n_jobs=4, random_state=seed, eval_metric="logloss",
        )
        clf.fit(Xtr, ytr, sample_weight=wtr)
        p = clf.predict_proba(F[test_idx[keep]])[:, 1]
        out[drug] = {"auroc": roc_auc_score(yt[keep], p),
                     "auprc": average_precision_score(yt[keep], p)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--species", nargs="+", default=None)
    ap.add_argument("--sites", nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--gate-lr", type=float, default=3e-3)
    args = ap.parse_args()

    year_map = official_year_map()
    ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=False)
    pa.PREPROC = ckpt.get("preproc", "raw")
    drug_idx, sp_idx = ckpt["dr_idx"], ckpt["sp_idx"]
    fp = torch.from_numpy(load_fingerprints(ckpt["drugs"])).to(DEVICE)

    def fresh():
        m = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"],
                  ckpt["dropout"], ckpt.get("norm", "bn")).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m

    rows = []
    species_iter = args.species or sorted({sp for sp, _ in ALL_TASKS})
    site_iter = args.sites or TARGETS
    for species in species_iter:
        if species not in sp_idx:
            continue
        sp_i = sp_idx[species]
        task_drugs = [d for sp, d in ALL_TASKS if sp == species]
        for site in site_iter:
            if site not in TARGETS:
                continue
            data = pa.build_species_site(species, site, year_map)
            if data is None or len(data["samples"]) < 200:
                continue
            src = pa.build_source_species(species, year_map)
            n = len(data["samples"])
            if src is not None:
                data["X"] = torch.cat([data["X"], src["X"]], 0)
                data["src_offset"] = n
                data["src_Y"] = src["Y"]
                data["src_n"] = len(src["samples"])
            else:
                data["src_offset"] = None
            Y = data["Y"]
            strat = np.full(n, -1.0)
            for j in range(Y.shape[1]):
                miss = strat == -1.0
                strat[miss] = np.where(np.isnan(Y[miss, j]), -1.0, Y[miss, j])
            valid_idx = np.where(strat >= 0)[0]
            if len(valid_idx) < 150:
                continue
            for seed in args.seeds:
                rs = np.random.RandomState(1000 + seed)
                adapt_pool, test_idx = train_test_split(
                    valid_idx, test_size=0.6, stratify=strat[valid_idx].astype(int), random_state=rs)
                base = fresh()
                zs = eval_model(base, data, fp, drug_idx, sp_i, test_idx, species, task_drugs)
                for k in args.ks:
                    if k >= len(adapt_pool):
                        continue
                    rsk = np.random.RandomState(2000 + seed * 100 + k)
                    lab_idx = adapt_pool[rsk.choice(len(adapt_pool), size=k, replace=False)]
                    t0 = time.time()
                    fx = frozen_xgb(base, data, lab_idx, test_idx, task_drugs, seed)
                    gate = adapt_gate(base, data, fp, drug_idx, sp_i, lab_idx,
                                      args.epochs, args.gate_lr, False, seed)
                    gh = adapt_gate(base, data, fp, drug_idx, sp_i, lab_idx,
                                    args.epochs, args.gate_lr, True, seed)
                    ge = eval_model(gate, data, fp, drug_idx, sp_i, test_idx, species, task_drugs)
                    ghe = eval_model(gh, data, fp, drug_idx, sp_i, test_idx, species, task_drugs)
                    for drug in task_drugs:
                        if drug not in zs:
                            continue
                        for method, res in [("zero", zs), ("frozen_xgb", fx),
                                            ("gate", ge), ("gate_head", ghe)]:
                            if drug in res:
                                rows.append({"species": species, "site": site, "seed": seed,
                                             "k": k, "task": SHORT[(species, drug)], "drug": drug,
                                             "method": method, **res[drug]})
                    print(f"{species} {site} seed{seed} k{k} {time.time()-t0:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()