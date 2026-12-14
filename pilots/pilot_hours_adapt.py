"""Pilot L: Hours adaptation -- panel-aware label-efficient local adaptation
on top of the drug-conditioned multi-task base model.

The definitive adaptation experiment. Per species x site x seed x k:

  zero         MT base model, no adaptation
  ft_sd        fine-tune on the k isolates' labels for the TARGET DRUG ONLY
               (what the few-shot literature does)
  ft_panel     fine-tune on ALL panel drugs' labels of the same k isolates
               (Hours component: panels multiply label efficiency)
  ft_panel_pl  ft_panel + confident pseudo-labels from unlabeled target
               isolates (inductive: pseudo-label pool excludes test split)

Evaluation: per-task AUROC on held-out target isolates (stratified split,
test never overlaps labeled isolates nor pseudo-label pool).

Usage:
  python pilot_hours_adapt.py --ckpt results/pilots/hours_base_mt_my.pt \
      --tasks core --ks 50 100 200 --seeds 0 1 2 \
      --out results/pilots/hours_adapt.csv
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from utils.data import get_year, official_year_map
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT
from pilot_hours_base import Model, load_fingerprints

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args_full_metrics = False

# panel drugs per species (the task-set drugs measured per isolate)
PANEL = {
    "Escherichia coli": ["Ciprofloxacin", "Ceftriaxone", "Cefepime", "Ceftazidime"],
    "Klebsiella pneumoniae": ["Ciprofloxacin", "Ceftriaxone", "Ceftazidime"],
    "Staphylococcus aureus": ["Oxacillin", "Clindamycin"],
}


PREPROC = "log1p"


def logt(X):
    X = torch.as_tensor(X, dtype=torch.float32)
    if PREPROC == "log1p":
        return torch.log1p(X)
    if PREPROC == "sqrt":
        return torch.sqrt(X)
    if PREPROC == "tic":
        s = X.sum(1, keepdim=True) + 1e-8
        return torch.log1p(X / s * 1000.0)
    return X


def build_species_site(species, site, year_map):
    """All rows for species at site: spectra tensor, panel label matrix keyed by
    sample_id, drug/species indices."""
    yd = get_year(site)
    t = yd.table
    t = t[(t.species == species) & (t.sample_id.map(year_map) == site)]
    if len(t) == 0:
        return None
    samples = sorted(t.sample_id.unique())
    sidx = {s: i for i, s in enumerate(samples)}
    X = torch.from_numpy(np.asarray(yd.raw[[yd.index[s] for s in samples]], dtype=np.float32))
    drugs = PANEL[species]
    Y = np.full((len(samples), len(drugs)), np.nan, dtype=np.float32)
    for _, r in t.iterrows():
        if r.drug in drugs:
            Y[sidx[r.sample_id], drugs.index(r.drug)] = float(r.response)
    return {"X": X, "samples": samples, "sidx": sidx, "Y": Y, "drugs": drugs}


def build_source_species(species, year_map, years=("A2017",)):
    """Source training rows for replay: spectra tensor + panel labels."""
    yd = get_year(years[0])
    t = yd.table
    yearset = set(years)
    t = t[(t.species == species) & (t.sample_id.map(year_map).isin(yearset))]
    if len(t) == 0:
        return None
    samples = sorted(t.sample_id.unique())
    sidx = {s: i for i, s in enumerate(samples)}
    X = torch.from_numpy(np.asarray(yd.raw[[yd.index[s] for s in samples]], dtype=np.float32))
    drugs = PANEL[species]
    Y = np.full((len(samples), len(drugs)), np.nan, dtype=np.float32)
    for _, r in t.iterrows():
        if r.drug in drugs:
            Y[sidx[r.sample_id], drugs.index(r.drug)] = float(r.response)
    return {"X": X, "samples": samples, "sidx": sidx, "Y": Y, "drugs": drugs}


def mt_forward(model, Xg, fp, drug_idx, sp_i, sample_idx, drug_j):
    di = torch.full((len(sample_idx),), drug_idx[drug_j], dtype=torch.long, device=DEVICE)
    si = torch.full((len(sample_idx),), sp_i, dtype=torch.long, device=DEVICE)
    return model(Xg[sample_idx], fp[di], si)


def eval_tasks(model, data, fp, drug_idx, sp_i, test_idx, species, drugs_eval):
    """test_idx: numpy array of isolate indices for evaluation."""
    if isinstance(test_idx, torch.Tensor):
        test_idx = test_idx.cpu().numpy()
    Xg = logt(data["X"]).to(DEVICE)
    out = {}
    with torch.no_grad():
        for drug in drugs_eval:
            if drug not in drug_idx:
                continue
            j = data["drugs"].index(drug) if drug in data["drugs"] else None
            if j is None:
                continue
            y = data["Y"][test_idx, j]
            m = ~np.isnan(y)
            if m.sum() < 20 or len(np.unique(y[m])) < 2:
                continue
            tidx = torch.as_tensor(test_idx[m], device=DEVICE)
            lg = mt_forward(model, Xg, fp, drug_idx, sp_i, tidx, drug).cpu().numpy()
            prob = 1 / (1 + np.exp(-lg))
            if args_full_metrics:
                from utils.metrics import compute_metrics
                out[drug] = compute_metrics(y[m].astype(int), prob)
            else:
                out[drug] = {"auroc": roc_auc_score(y[m], prob)}
    return out


def finetune_mt(model, data, fp, drug_idx, sp_i, rows, epochs, lr, batch_size=64, seed=0,
                replay_rows=None):
    """Continue-train MT model on rows = list of (sample_idx, drug, y, weight)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = copy.deepcopy(model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    Xg = logt(data["X"]).to(DEVICE)
    all_rows = list(rows) + list(replay_rows or [])
    if not all_rows:
        return m
    idx_arr = torch.as_tensor([r[0] for r in all_rows], device=DEVICE)
    dr_arr = torch.as_tensor([drug_idx[r[1]] for r in all_rows], device=DEVICE)
    y_arr = torch.as_tensor([r[2] for r in all_rows], dtype=torch.float32, device=DEVICE)
    w_arr = torch.as_tensor([r[3] for r in all_rows], dtype=torch.float32, device=DEVICE)
    si_arr = torch.full((len(all_rows),), sp_i, dtype=torch.long, device=DEVICE)
    m.train()
    for ep in range(epochs):
        perm = torch.randperm(len(all_rows), device=DEVICE)
        for start in range(0, len(all_rows), batch_size):
            b = perm[start:start + batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            lg = m(Xg[idx_arr[b]], fp[dr_arr[b]], si_arr[b])
            lv = nn.functional.binary_cross_entropy_with_logits(lg, y_arr[b], reduction="none")
            loss = (lv * w_arr[b]).sum() / w_arr[b].sum().clamp(min=1e-6)
            loss.backward()
            opt.step()
        sched.step()
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--ks", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", nargs="+", default=["zero", "ft_sd", "ft_panel", "ft_panel_pl"])
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--ft-lr", type=float, default=3e-4)
    ap.add_argument("--pl-weight", type=float, default=0.5)
    ap.add_argument("--replay-weight", type=float, default=1.0)
    ap.add_argument("--target-weight", type=float, default=5.0)
    ap.add_argument("--target-frac", type=float, default=0.7)
    ap.add_argument("--replay-ratio", type=float, default=2.0)
    ap.add_argument("--full-metrics", type=int, default=0)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--source-years", nargs="+", default=["A2017"])
    ap.add_argument("--sample-mode", choices=["uniform", "cluster"], default="uniform")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "hours_adapt.csv"))
    args = ap.parse_args()

    global args_full_metrics
    args_full_metrics = bool(args.full_metrics)

    tasks = CORE_TASKS if args.tasks == "core" else ALL_TASKS
    year_map = official_year_map()
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    global PREPROC
    PREPROC = ckpt.get("preproc", "log1p")
    drug_idx = ckpt["dr_idx"]
    sp_idx = ckpt["sp_idx"]
    fp = torch.from_numpy(load_fingerprints(ckpt["drugs"])).to(DEVICE)

    def fresh_model():
        m = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"], ckpt["dropout"], ckpt.get("norm", "bn")).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m

    species_list = sorted({sp for sp, _ in tasks})
    rows_out = []

    for species in species_list:
        if species not in sp_idx:
            continue
        sp_i = sp_idx[species]
        task_drugs = [d for sp, d in tasks if sp == species]
        cl_map = None
        if args.sample_mode == "cluster":
            zp = os.path.join(ROOT, "results", "diag", f"clusters_{species.replace(' ', '_')}.npz")
            if os.path.exists(zp):
                zz = np.load(zp, allow_pickle=True)
                cl_map = {str(s): int(c) for s, c in zip(zz["sample_id"], zz["cluster_coarse"])}
        for site in args.targets:
            data = build_species_site(species, site, year_map)
            if data is None or len(data["samples"]) < 200:
                continue
            src_data = build_source_species(species, year_map, years=tuple(args.source_years))
            n_target = len(data["samples"])
            if src_data is not None:
                # concatenate source spectra after target rows; replay rows use offset indices
                data["X"] = torch.cat([data["X"], src_data["X"]], dim=0)
                data["src_offset"] = n_target
                data["src_Y"] = src_data["Y"]
                data["src_n"] = len(src_data["samples"])
            else:
                data["src_offset"] = None
            n = n_target
            print(f"{species} {site}: {n} isolates (+{data.get('src_n', 0)} source)", flush=True)
            t0 = time.time()
            for seed in args.seeds:
                base = fresh_model()
                # stratification label: first available panel drug label
                Y = data["Y"]
                strat = np.full(n, -1.0)
                for j in range(Y.shape[1]):
                    miss = strat == -1.0
                    strat[miss] = np.where(np.isnan(Y[miss, j]), -1.0, Y[miss, j])
                valid = strat >= 0
                valid_idx = np.where(valid)[0]
                if len(valid_idx) < 150:
                    continue
                # three-way partition: adaptation pool (labeled + unlabeled) vs test
                rs = np.random.RandomState(1000 + seed)
                adapt_pool, test_idx = train_test_split(
                    valid_idx, test_size=0.6,
                    stratify=strat[valid_idx].astype(int), random_state=rs)
                lab_pool = adapt_pool
                test_idx_t = torch.as_tensor(test_idx, device=DEVICE)
                if args.sample_mode == "cluster" and cl_map is not None:
                    pool_cl = np.array([cl_map.get(str(data["samples"][i]), -1 - i) for i in lab_pool])
                else:
                    pool_cl = None

                zero_auc = eval_tasks(base, data, fp, drug_idx, sp_i, test_idx_t, species, task_drugs)
                for k in args.ks:
                    if k >= len(lab_pool):
                        continue
                    rsk = np.random.RandomState(2000 + seed * 100 + k)
                    if args.sample_mode == "cluster":
                        # outbreak-like sampling: draw whole spectral clusters
                        # (coarse clone proxy) until k isolates are accumulated
                        picked = []
                        order = rsk.permutation(np.unique(pool_cl))
                        for c in order:
                            members = lab_pool[pool_cl == c]
                            members = members[rsk.permutation(len(members))]
                            picked.extend(members[: k - len(picked)].tolist())
                            if len(picked) >= k:
                                break
                        lab_idx = np.array(picked[:k])
                    else:
                        lab_idx = lab_pool[rsk.choice(len(lab_pool), size=k, replace=False)]
                    lab_set = set(lab_idx.tolist())
                    unlab_idx = np.array([i for i in adapt_pool if i not in lab_set])
                    row = {"species": species, "site": site, "seed": seed, "k": k}

                    def target_rows(drug_list, weight):
                        rr = []
                        for drug in drug_list:
                            if drug not in data["drugs"] or drug not in drug_idx:
                                continue
                            j = data["drugs"].index(drug)
                            yv = Y[lab_idx, j]
                            ok = ~np.isnan(yv)
                            rr += [(int(lab_idx[i]), drug, float(yv[i]), weight)
                                   for i in np.where(ok)[0]]
                        return rr

                    def add_replay(rows):
                        n_t = len(rows)
                        if data["src_offset"] is None or args.replay_weight <= 0 or n_t == 0:
                            return rows
                        off = data["src_offset"]
                        sY = data["src_Y"]
                        for i in range(data["src_n"]):
                            for j in range(sY.shape[1]):
                                if not np.isnan(sY[i, j]):
                                    rows.append((off + i, data["drugs"][j], float(sY[i, j]), 1.0))
                        wsum_t = sum(d for a, b, c, d in rows if a < off)
                        wsum_r = sum(d for a, b, c, d in rows if a >= off)
                        if wsum_t > 0 and wsum_r > 0:
                            scale = (args.target_frac / (1 - args.target_frac)) * (wsum_r / wsum_t)
                            rows = [(a, b, c, d * scale if a < off else d) for a, b, c, d in rows]
                        return rows

                    def pl_rows():
                        if len(unlab_idx) < 50:
                            return []
                        Xg = logt(data["X"]).to(DEVICE)
                        uidx = torch.as_tensor(unlab_idx, device=DEVICE)
                        out = []
                        with torch.no_grad():
                            for j, drug in enumerate(data["drugs"]):
                                if drug not in drug_idx:
                                    continue
                                lg = mt_forward(base, Xg, fp, drug_idx, sp_i, uidx, drug).cpu().numpy()
                                p = 1 / (1 + np.exp(-lg))
                                conf = np.abs(p - 0.5)
                                thr = np.quantile(conf, 0.7)
                                sel = conf >= thr
                                for i in np.where(sel)[0]:
                                    out.append((int(unlab_idx[i]), drug, float(p[i] > 0.5), args.pl_weight))
                        return out

                    for method in args.methods:
                        if method == "zero":
                            aucs = dict(zero_auc)
                        elif method == "target_only":
                            aucs = {}
                            rows = target_rows(data["drugs"], 1.0)
                            if len({r[2] for r in rows}) >= 2 and len(rows) >= 10:
                                mrand = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"], ckpt["dropout"], ckpt.get("norm", "bn")).to(DEVICE)
                                ftm = finetune_mt(mrand, data, fp, drug_idx, sp_i, rows,
                                                  epochs=30, lr=1e-3, seed=seed, batch_size=64)
                                aucs = eval_tasks(ftm, data, fp, drug_idx, sp_i, test_idx_t, species, task_drugs)
                        elif method == "ft_sd":
                            aucs = {}
                            for drug in task_drugs:
                                rows = add_replay(target_rows([drug], args.target_weight))
                                if len({r[2] for r in rows}) < 2 or len(rows) < 20:
                                    continue
                                ftm = finetune_mt(base, data, fp, drug_idx, sp_i, rows,
                                                  epochs=args.ft_epochs, lr=args.ft_lr, seed=seed, batch_size=256)
                                r = eval_tasks(ftm, data, fp, drug_idx, sp_i, test_idx_t, species, [drug])
                                aucs.update(r)
                        else:
                            rows = target_rows(data["drugs"], args.target_weight)
                            if method == "ft_panel_pl":
                                rows += pl_rows()
                            rows = add_replay(rows)
                            if len({r[2] for r in rows}) < 2 or len(rows) < 20:
                                continue
                            ftm = finetune_mt(base, data, fp, drug_idx, sp_i, rows,
                                              epochs=args.ft_epochs, lr=args.ft_lr, seed=seed, batch_size=256)
                            aucs = eval_tasks(ftm, data, fp, drug_idx, sp_i, test_idx_t, species, task_drugs)
                        for drug, met in aucs.items():
                            if isinstance(met, dict):
                                rows_out.append({**row, "task": SHORT[(species, drug)], "drug": drug,
                                                 "method": method, **met,
                                                 "n_test": int(len(test_idx))})
                            else:
                                rows_out.append({**row, "task": SHORT[(species, drug)], "drug": drug,
                                                 "method": method, "auroc": met,
                                                 "n_test": int(len(test_idx))})
                    print(f"  seed{seed} k{k} done ({time.time()-t0:.0f}s)", flush=True)
                    pd.DataFrame(rows_out).to_csv(args.out, index=False)

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out, index=False)
    if len(df):
        piv = df.pivot_table(index="method", columns="k", values="auroc", aggfunc="mean").round(4)
        print("\n=== macro mean AUROC by method x k ===", flush=True)
        print(piv.to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows_out)} rows)", flush=True)


if __name__ == "__main__":
    main()
