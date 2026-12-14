"""Representative adaptation runs for paper exhibits.

Re-runs three representative species/site/task adaptations with the final Hours
recipe and stores per-isolate predictions plus input-gradient saliency.  The
main grid intentionally stored only metrics; these small targeted runs make
reliability curves and saliency panels reproducible without repeating the full
experiment matrix.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pilots"))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from utils.data import official_year_map
from utils.metrics import compute_metrics
from utils.tasks import SHORT
import pilot_hours_adapt as pa
from pilot_hours_base import Model, load_fingerprints


CONFIGS = [
    # Clinically relevant k=50 examples spanning the three species and showing strong transfer gains.
    ("Escherichia coli", "B2018", "Ciprofloxacin", 50, 0),
    ("Klebsiella pneumoniae", "C2018", "Ceftriaxone", 50, 0),
    ("Staphylococcus aureus", "B2018", "Oxacillin", 50, 0),
    # Larger test cohorts used for stable calibration curves; AUROC gains are smaller but prevalence noise is lower.
    ("Escherichia coli", "D2018", "Ceftriaxone", 50, 0),
    ("Klebsiella pneumoniae", "D2018", "Ceftriaxone", 50, 0),
    ("Staphylococcus aureus", "C2018", "Oxacillin", 50, 0),
]


def binary_input_saliency(model, data, fp, drug_idx, sp_i, eval_idx, drug, device):
    """Mean absolute input gradient for one drug over evaluation isolates."""
    Xg = pa.logt(data["X"]).to(device)
    idx = torch.as_tensor(eval_idx, dtype=torch.long, device=device)
    di = torch.full((len(idx),), drug_idx[drug], dtype=torch.long, device=device)
    si = torch.full((len(idx),), sp_i, dtype=torch.long, device=device)
    model.eval()
    grads = []
    # Small batches keep the 6000-dimensional Jacobian memory bounded.
    for start in range(0, len(idx), 128):
        b = idx[start:start + 128]
        xb = Xg[b].detach().clone().requires_grad_(True)
        db = di[start:start + 128]
        sb = si[start:start + 128]
        out = model(xb, fp[db], sb)
        out.sum().backward()
        grads.append(xb.grad.detach().abs().mean(dim=0).cpu().numpy())
    return np.mean(np.vstack(grads), axis=0)


def run_one(species, site, drug, k, seed, ckpt, fp, drug_idx, sp_idx, device, outdir):
    year_map = official_year_map()
    sp_i = sp_idx[species]
    data = pa.build_species_site(species, site, year_map)
    if data is None:
        raise ValueError(f"no target data for {species} {site}")
    src_data = pa.build_source_species(species, year_map)
    n_target = len(data["samples"])
    data["X"] = torch.cat([data["X"], src_data["X"]], dim=0)
    data["src_offset"] = n_target
    data["src_Y"] = src_data["Y"]
    data["src_n"] = len(src_data["samples"])
    n = n_target
    Y = data["Y"]

    def fresh_model():
        m = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"], ckpt["dropout"], ckpt.get("norm", "bn")).to(device)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m

    base = fresh_model()

    # Exactly reproduce the partitioning logic of pilot_hours_adapt.py.
    strat = np.full(n, -1.0)
    for j in range(Y.shape[1]):
        miss = strat == -1.0
        strat[miss] = np.where(np.isnan(Y[miss, j]), -1.0, Y[miss, j])
    valid = strat >= 0
    valid_idx = np.where(valid)[0]
    rs = np.random.RandomState(1000 + seed)
    adapt_pool, test_idx = train_test_split(
        valid_idx, test_size=0.6, stratify=strat[valid_idx].astype(int), random_state=rs
    )
    lab_pool = adapt_pool
    rsk = np.random.RandomState(2000 + seed * 100 + k)
    lab_idx = lab_pool[rsk.choice(len(lab_pool), size=k, replace=False)]
    lab_set = set(lab_idx.tolist())
    unlab_idx = np.array([i for i in adapt_pool if i not in lab_set])

    target_weight = 5.0
    target_frac = 0.7
    pl_weight = 0.5

    def target_rows(drug_list, weight):
        rr = []
        for d in drug_list:
            if d not in data["drugs"] or d not in drug_idx:
                continue
            j = data["drugs"].index(d)
            yv = Y[lab_idx, j]
            ok = ~np.isnan(yv)
            rr += [(int(lab_idx[i]), d, float(yv[i]), weight) for i in np.where(ok)[0]]
        return rr

    def add_replay(rows):
        n_t = len(rows)
        if n_t == 0:
            return rows
        off = data["src_offset"]
        sY = data["src_Y"]
        rows = list(rows)
        for i in range(data["src_n"]):
            for j in range(sY.shape[1]):
                if not np.isnan(sY[i, j]):
                    rows.append((off + i, data["drugs"][j], float(sY[i, j]), 1.0))
        wsum_t = sum(w for a, b, c, w in rows if a < off)
        wsum_r = sum(w for a, b, c, w in rows if a >= off)
        if wsum_t > 0 and wsum_r > 0:
            scale = (target_frac / (1 - target_frac)) * (wsum_r / wsum_t)
            rows = [(a, b, c, w * scale if a < off else w) for a, b, c, w in rows]
        return rows

    def pl_rows():
        if len(unlab_idx) < 50:
            return []
        Xg = pa.logt(data["X"]).to(device)
        uidx = torch.as_tensor(unlab_idx, device=device)
        out = []
        with torch.no_grad():
            for j, d in enumerate(data["drugs"]):
                if d not in drug_idx:
                    continue
                lg = pa.mt_forward(base, Xg, fp, drug_idx, sp_i, uidx, d).cpu().numpy()
                p = 1 / (1 + np.exp(-lg))
                conf = np.abs(p - 0.5)
                thr = np.quantile(conf, 0.7)
                sel = conf >= thr
                for i in np.where(sel)[0]:
                    out.append((int(unlab_idx[i]), d, float(p[i] > 0.5), pl_weight))
        return out

    rows = target_rows(data["drugs"], target_weight)
    rows += pl_rows()
    rows = add_replay(rows)
    adapted = pa.finetune_mt(
        base, data, fp, drug_idx, sp_i, rows,
        epochs=12, lr=3e-4, seed=seed, batch_size=256,
    )

    # Per-isolate predictions for the focal drug.
    j = data["drugs"].index(drug)
    y_all = data["Y"][test_idx, j]
    keep = ~np.isnan(y_all)
    eval_idx = np.asarray(test_idx)[keep]
    y = y_all[keep].astype(int)
    Xg = pa.logt(data["X"]).to(device)
    tidx = torch.as_tensor(eval_idx, dtype=torch.long, device=device)

    pred_rows = []
    sal = {}
    for method, model in [("zero", base), ("adapted", adapted)]:
        model.eval()
        with torch.no_grad():
            logits = pa.mt_forward(model, Xg, fp, drug_idx, sp_i, tidx, drug).cpu().numpy()
        prob = 1 / (1 + np.exp(-logits))
        met = compute_metrics(y, prob)
        for ii, yy, lg, pp in zip(eval_idx, y, logits, prob):
            pred_rows.append({
                "species": species, "site": site, "drug": drug, "task": SHORT[(species, drug)],
                "k": k, "seed": seed, "method": method, "isolate_index": int(ii),
                "y": int(yy), "logit": float(lg), "prob": float(pp),
                "auroc": met["auroc"], "ece": met["ece"], "brier": met["brier"],
            })
        sal[method] = binary_input_saliency(model, data, fp, drug_idx, sp_i, eval_idx, drug, device)

    zero_s, adapts = sal["zero"], sal["adapted"]
    corr = float(np.corrcoef(zero_s, adapts)[0, 1])
    topn = max(1, int(0.2 * len(zero_s)))
    overlap = len(set(np.argsort(zero_s)[-topn:]) & set(np.argsort(adapts)[-topn:])) / topn
    sal_rows = []
    for b, (z, a) in enumerate(zip(zero_s, adapts)):
        sal_rows.append({
            "species": species, "site": site, "drug": drug, "task": SHORT[(species, drug)],
            "k": k, "seed": seed, "bin": b, "zero_absgrad": float(z), "adapted_absgrad": float(a),
            "pearson_corr": corr, "top20_overlap": overlap,
        })
    summary = {
        "species": species, "site": site, "drug": drug, "task": SHORT[(species, drug)],
        "k": k, "seed": seed, "n_test": int(len(y)), "n_pos": int(y.sum()),
        "zero_auroc": float(roc_auc_score(y, [r["prob"] for r in pred_rows if r["method"] == "zero"])),
        "adapted_auroc": float(roc_auc_score(y, [r["prob"] for r in pred_rows if r["method"] == "adapted"])),
        "saliency_pearson": corr, "saliency_top20_overlap": float(overlap),
    }

    stem = f"{SHORT[(species, drug)]}_{site}_k{k}_s{seed}".replace(" ", "_")
    pd.DataFrame(pred_rows).to_csv(os.path.join(outdir, f"pred_{stem}.csv"), index=False)
    pd.DataFrame(sal_rows).to_csv(os.path.join(outdir, f"saliency_{stem}.csv"), index=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "results", "pilots", "hours_base_mt_bn_raw.pt"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "paper_exhibits", "representative_adaptation"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    pa.PREPROC = ckpt.get("preproc", "raw")
    fp = torch.from_numpy(load_fingerprints(ckpt["drugs"])).to(device)
    drug_idx = ckpt["dr_idx"]
    sp_idx = ckpt["sp_idx"]

    summaries = []
    t0 = time.time()
    for cfg in CONFIGS:
        print("running", cfg, flush=True)
        summaries.append(run_one(*cfg, ckpt, fp, drug_idx, sp_idx, device, args.outdir))
        print("  done", summaries[-1], f"elapsed={time.time()-t0:.1f}s", flush=True)
    out = pd.DataFrame(summaries)
    out.to_csv(os.path.join(args.outdir, "summary.csv"), index=False)
    print(out.to_string(index=False), flush=True)
    print("wrote", os.path.join(args.outdir, "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
