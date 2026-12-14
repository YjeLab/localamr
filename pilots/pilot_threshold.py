"""Pilot N: deployment-realistic threshold analysis.

Zero-shot transfer under prior shift: predicted probabilities are miscalibrated
to the target site's prevalence, so a fixed 0.5 threshold is arbitrary. Hours
adaptation calibrates to the local prior. But fair clinical comparison needs a
deployment-realistic thresholding rule: pick the threshold on the k validation
isolates (Youden index), then apply to future test isolates.

Evaluates per cell: BAcc/sensitivity/specificity/PV at
  (a) fixed 0.5 threshold
  (b) validation-Youden threshold
for zero vs ft_panel_pl at k in {50, 200}, plus the reference metrics.

Output: results/pilots/threshold_analysis.csv
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
import pilot_hours_adapt as pa
from pilot_hours_base import Model, load_fingerprints

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = pa.DEVICE


def probs_of(model, data, fp, drug_idx, sp_i, idx_np, drug):
    Xg = pa.logt(data["X"]).to(DEVICE)
    tidx = torch.as_tensor(idx_np, device=DEVICE)
    with torch.no_grad():
        lg = pa.mt_forward(model, Xg, fp, drug_idx, sp_i, tidx, drug).cpu().numpy()
    return 1 / (1 + np.exp(-lg))


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp_ = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp_, 1)
    return {"bacc": 0.5 * (sens + spec), "sens": sens, "spec": spec,
            "ppv": tp / max(tp + fp_, 1), "npv": tn / max(tn + fn, 1), "thr": thr}


def youden_thr(y, p):
    best, bt = -1, 0.5
    for t in np.quantile(p, np.linspace(0.02, 0.98, 97)):
        m = metrics_at(y, p, t)
        if m["bacc"] > best:
            best, bt = m["bacc"], float(t)
    return bt


def fixed_sens_thr(y, p, target=0.90):
    """Threshold chosen on validation isolates to reach the target sensitivity.

    Rule-out deployment fixes sensitivity (e.g. 90%) to bound very-major error,
    then reads off specificity/NPV on the held-out isolates. The threshold is the
    (1 - target) quantile of validation positive scores, i.e. the lowest score
    still flagged in the top `target` fraction of resistant validation isolates.
    """
    pos = p[y == 1]
    if len(pos) == 0:
        return 0.5
    return float(np.quantile(pos, max(0.0, min(1.0, 1.0 - target))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--pseudo-labels", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "threshold_analysis.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=False)
    pa.PREPROC = ckpt.get("preproc", "raw")
    drug_idx = ckpt["dr_idx"]
    sp_idx = ckpt["sp_idx"]
    fp = torch.from_numpy(load_fingerprints(ckpt["drugs"])).to(DEVICE)

    def fresh():
        m = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"], ckpt["dropout"], ckpt.get("norm", "bn")).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m

    rows_out = []
    preds_out = []
    preds_out_path = os.path.splitext(args.out)[0] + "_preds.csv"
    species_list = sorted({sp for sp, _ in ALL_TASKS})
    for species in species_list:
        if species not in sp_idx:
            continue
        sp_i = sp_idx[species]
        task_drugs = [d for sp, d in ALL_TASKS if sp == species]
        for site in TARGETS:
            data = pa.build_species_site(species, site, year_map)
            if data is None or len(data["samples"]) < 200:
                continue
            srcd = pa.build_source_species(species, year_map)
            nt = len(data["samples"])
            data["X"] = torch.cat([data["X"], srcd["X"]], 0)
            data["src_offset"] = nt
            data["src_Y"] = srcd["Y"]
            data["src_n"] = len(srcd["samples"])
            Y = data["Y"]
            n = nt
            strat = np.full(n, -1.0)
            for j in range(Y.shape[1]):
                miss = strat == -1.0
                strat[miss] = np.where(np.isnan(Y[miss, j]), -1.0, Y[miss, j])
            valid_idx = np.where(strat >= 0)[0]
            if len(valid_idx) < 150:
                continue
            for seed in args.seeds:
                rs = np.random.RandomState(1000 + seed)
                adapt_pool, test_idx = train_test_split(valid_idx, test_size=0.6, stratify=strat[valid_idx].astype(int), random_state=rs)
                base = fresh()
                for k in args.ks:
                    if k >= len(adapt_pool):
                        continue
                    rsk = np.random.RandomState(2000 + seed * 100 + k)
                    lab_idx = adapt_pool[rsk.choice(len(adapt_pool), size=k, replace=False)]
                    lab_set = set(lab_idx.tolist())
                    unlab_idx = np.array([i for i in adapt_pool if i not in lab_set])
                    # build Hours rows (panel + pl + replay), same recipe as final grid
                    rows = []
                    for j, drug in enumerate(data["drugs"]):
                        if drug not in drug_idx:
                            continue
                        yv = Y[lab_idx, j]
                        ok = ~np.isnan(yv)
                        rows += [(int(lab_idx[i]), drug, float(yv[i]), 5.0) for i in np.where(ok)[0]]
                    if args.pseudo_labels and len(unlab_idx) >= 50:
                        Xg = pa.logt(data["X"]).to(DEVICE)
                        uidx = torch.as_tensor(unlab_idx, device=DEVICE)
                        with torch.no_grad():
                            for j, drug in enumerate(data["drugs"]):
                                if drug not in drug_idx:
                                    continue
                                lg = pa.mt_forward(base, Xg, fp, drug_idx, sp_i, uidx, drug).cpu().numpy()
                                p = 1 / (1 + np.exp(-lg))
                                conf = np.abs(p - 0.5)
                                thr = np.quantile(conf, 0.7)
                                for i in np.where(conf >= thr)[0]:
                                    rows.append((int(unlab_idx[i]), drug, float(p[i] > 0.5), 0.5))
                    off = data["src_offset"]
                    sY = data["src_Y"]
                    for i in range(data["src_n"]):
                        for j in range(sY.shape[1]):
                            if not np.isnan(sY[i, j]):
                                rows.append((off + i, data["drugs"][j], float(sY[i, j]), 1.0))
                    wsum_t = sum(d for a, b, c, d in rows if a < off)
                    wsum_r = sum(d for a, b, c, d in rows if a >= off)
                    scale = (0.7 / 0.3) * (wsum_r / max(wsum_t, 1e-9))
                    rows = [(a, b, c, d * scale if a < off else d) for a, b, c, d in rows]
                    ftm = pa.finetune_mt(base, data, fp, drug_idx, sp_i, rows, epochs=12, lr=3e-4, seed=seed, batch_size=256)

                    for drug in task_drugs:
                        if drug not in data["drugs"] or drug not in drug_idx:
                            continue
                        j = data["drugs"].index(drug)
                        yt = Y[test_idx, j]
                        mt_ = ~np.isnan(yt)
                        if mt_.sum() < 30 or len(np.unique(yt[mt_])) < 2:
                            continue
                        te_idx = test_idx[mt_]
                        y_true = yt[mt_].astype(int)
                        # validation labels for threshold selection
                        yl = Y[lab_idx, j]
                        ml_ = ~np.isnan(yl)
                        for method, model in [("zero", base), ("ft_panel" if not args.pseudo_labels else "ft_panel_pl", ftm)]:
                            p_te = probs_of(model, data, fp, drug_idx, sp_i, te_idx, drug)
                            rec = {"species": species, "drug": drug, "task": SHORT[(species, drug)],
                                   "site": site, "seed": seed, "k": k, "method": method,
                                   "auroc": roc_auc_score(y_true, p_te)}
                            p_va = None
                            if ml_.sum() >= 10 and len(np.unique(yl[ml_])) >= 2:
                                p_va = probs_of(model, data, fp, drug_idx, sp_i, lab_idx[ml_], drug)
                            for rule in ["fixed05", "youden", "sens90"]:
                                if rule == "fixed05":
                                    thr = 0.5
                                elif rule == "youden":
                                    if p_va is None:
                                        continue
                                    thr = youden_thr(yl[ml_].astype(int), p_va)
                                else:  # sens90: rule-out at fixed 90% validation sensitivity
                                    if p_va is None:
                                        continue
                                    thr = fixed_sens_thr(yl[ml_].astype(int), p_va, target=0.90)
                                rec.update({f"{rule}_{k2}": v for k2, v in metrics_at(y_true, p_te, thr).items()})
                            rows_out.append(rec)
                            for yi, pi, ii in zip(y_true, p_te, te_idx):
                                preds_out.append({"task": SHORT[(species, drug)], "site": site,
                                                  "seed": seed, "k": k, "method": method,
                                                  "test_idx": int(ii), "y_true": int(yi),
                                                  "p": float(pi)})
                print(f"{species} {site} seed{seed} done", flush=True)
                pd.DataFrame(rows_out).to_csv(args.out, index=False)
                pd.DataFrame(preds_out).to_csv(preds_out_path, index=False)

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out, index=False)
    pd.DataFrame(preds_out).to_csv(preds_out_path, index=False)
    if len(df):
        print("\n=== BAcc by method x threshold rule ===", flush=True)
        print(df.pivot_table(index="method", values=["fixed05_bacc", "youden_bacc", "sens90_bacc"], aggfunc="mean").round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows_out)} rows) and {preds_out_path} ({len(preds_out)} preds)", flush=True)


if __name__ == "__main__":
    main()
