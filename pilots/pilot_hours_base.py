"""Pilot K: Hours zero-shot base model search.

Tests combinations never jointly evaluated in MALDI-AMR:
  mt_a2017     drug-conditioned multi-task MLP on A2017 (reference)
  mt_my        same, trained on pooled A2015+A2016+A2017
  mt_my_gdro   same + year-as-group GroupDRO
  mt_my_aug    same + within-year intensity/mz augmentation (light)

Original baseline header:
Multi-task, drug-conditioned MLP baseline (ZeroShotAMR-style).

Trains one model on all species x drug rows of DRIAMS-A 2017, conditioning on
a Morgan fingerprint and a species embedding, then evaluates each target task
on the external sites. This is much closer to the published ResMLP baseline
than the per-task models.
"""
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from utils.data import get_year, official_year_map
from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, CORE_TASKS, SHORT

TARGET_SPECIES = ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]
SITES = ["A2018", "B2018", "C2018", "D2018"]


def norm_layer(kind, dim):
    if kind == "bn":
        return nn.BatchNorm1d(dim)
    if kind == "ln":
        return nn.LayerNorm(dim)
    return nn.Identity()


class Model(nn.Module):
    def __init__(self, spec_dim: int, drug_dim: int, n_species: int, hidden: int, dropout: float, norm: str = "bn"):
        super().__init__()
        self.spec = nn.Sequential(
            nn.Linear(6000, hidden),
            norm_layer(norm, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            norm_layer(norm, hidden // 2),
            nn.GELU(),
        )
        self.drug = nn.Sequential(nn.Linear(drug_dim, 128), nn.GELU())
        self.species = nn.Embedding(n_species, 32)
        self.head = nn.Sequential(
            nn.Linear(hidden // 2 + 128 + 32, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, d, s):
        h = self.spec(x)
        return self.head(torch.cat([h, self.drug(d), self.species(s)], dim=1)).squeeze(-1)


def preproc_np(X, kind):
    X = np.asarray(X, dtype=np.float32)
    if kind == "raw":
        return X
    if kind == "log1p":
        return np.log1p(X)
    if kind == "sqrt":
        return np.sqrt(X)
    if kind == "tic":
        s = X.sum(1, keepdims=True) + 1e-8
        return np.log1p(X / s * 1000.0)
    raise ValueError(kind)


def load_fingerprints(drugs: list[str]) -> np.ndarray:
    fp = pd.read_csv(os.path.join(ROOT, "data", "raw_gigadb", "drug_fingerprints_Mol_selfies.csv"))
    fp = fp.drop_duplicates("drug").set_index("drug")
    out = np.zeros((len(drugs), 1024), dtype=np.float32)
    for i, d in enumerate(drugs):
        if d in fp.index:
            out[i] = np.fromiter((c == "1" for c in str(fp.at[d, "morgan_1024_fp"])), dtype=np.float32, count=1024)
    return out


def build_training_table(year_map, years=("A2017",)):
    yd = get_year(years[0])
    table = yd.table
    yearset = set(years)
    mask = table.species.isin(TARGET_SPECIES) & (table.sample_id.map(year_map).isin(yearset))
    sub = table[mask].reset_index(drop=True)
    samples = sorted(sub.sample_id.unique())
    sidx = {s: i for i, s in enumerate(samples)}
    X = np.asarray(yd.raw[[yd.index[s] for s in samples]], dtype=np.float32)
    species = sorted(sub.species.unique())
    sp_idx = {s: i for i, s in enumerate(species)}
    drugs = sorted(sub.drug.unique())
    dr_idx = {d: i for i, d in enumerate(drugs)}
    ylabels = sorted(yearset)
    yl_idx = {y: i for i, y in enumerate(ylabels)}
    row = {
        "sample": np.array([sidx[s] for s in sub.sample_id], dtype=np.int64),
        "species": sub.species.map(sp_idx).to_numpy(dtype=np.int64),
        "drug": sub.drug.map(dr_idx).to_numpy(dtype=np.int64),
        "y": sub.response.to_numpy(dtype=np.float32),
        "year": np.array([yl_idx[year_map[s]] for s in sub.sample_id], dtype=np.int64),
    }
    return X, row, sub, species, sp_idx, drugs, dr_idx


def macro_val_auc(df, probs):
    aucs = []
    for (_, _), g in df.groupby(["species", "drug"]):
        if g.response.nunique() == 2:
            aucs.append(roc_auc_score(g.response.values, probs[g.index.values]))
    return float(np.mean(aucs)) if aucs else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["core", "all"], default="all")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--val-size", type=float, default=0.1)
    ap.add_argument("--years", nargs="+", default=["A2017"])
    ap.add_argument("--groupdro", action="store_true")
    ap.add_argument("--norm", choices=["bn", "ln", "none"], default="bn")
    ap.add_argument("--preproc", choices=["raw", "log1p", "sqrt", "tic"], default="raw")
    ap.add_argument("--tag", default="mt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "hours_base.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    X, row, sub, species, sp_idx, drugs, dr_idx = build_training_table(year_map, tuple(args.years))
    X = preproc_np(X, args.preproc)
    fp = torch.from_numpy(load_fingerprints(drugs))

    # Split by sample so a sample never appears in both train and validation.
    samples = np.arange(len(X))
    tr_s, va_s = train_test_split(samples, test_size=args.val_size, random_state=0)
    tr_mask = np.isin(row["sample"], tr_s)
    va_mask = np.isin(row["sample"], va_s)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = Model(args.hidden, 1024, len(species), args.hidden, args.dropout, args.norm).to(device)
    Xg = torch.from_numpy(X).to(device)
    fpg = fp.to(device)

    tr = {k: torch.from_numpy(v[tr_mask]).to(device) for k, v in row.items()}
    va = {k: torch.from_numpy(v[va_mask]).to(device) for k, v in row.items()}
    ytr = tr["y"]
    pos = max(int(ytr.sum()), 1)
    neg = len(ytr) - pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device), reduction="none")
    n_groups = len(set(args.years))
    group_w = torch.ones(n_groups, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    va_df = sub[va_mask].reset_index(drop=True)
    best_auc, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), device=device)
        total = 0.0
        for start in range(0, len(ytr), args.batch_size):
            b = perm[start:start + args.batch_size]
            if len(b) < 2:
                continue
            opt.zero_grad()
            logit = model(Xg[tr["sample"][b]], fpg[tr["drug"][b]], tr["species"][b])
            lv = criterion(logit, ytr[b])
            if args.groupdro and n_groups > 1:
                g = tr["year"][b]
                loss = (lv * group_w[g]).sum() / group_w[g].sum().clamp(min=1e-6)
                # exponentiated gradient ascent on group weights
                with torch.no_grad():
                    grp_loss = torch.zeros(n_groups, device=device)
                    grp_cnt = torch.zeros(n_groups, device=device)
                    grp_loss.index_add_(0, g, lv.detach())
                    grp_cnt.index_add_(0, g, torch.ones_like(lv))
                    mean_gl = grp_loss / grp_cnt.clamp(min=1)
                    group_w = group_w * torch.exp(0.01 * mean_gl)
                    group_w = group_w / group_w.sum() * n_groups
            else:
                loss = lv.mean()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            pva = torch.sigmoid(model(Xg[va["sample"]], fpg[va["drug"]], va["species"])).cpu().numpy()
        auc = macro_val_auc(va_df, pva)
        print(f"epoch {epoch:2d} loss {total / len(ytr):.4f} val_macro_auc {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc, best_state = auc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    ckpt = {
        "state_dict": model.state_dict(),
        "species": species, "sp_idx": sp_idx, "drugs": drugs, "dr_idx": dr_idx,
        "hidden": args.hidden, "dropout": args.dropout, "years": args.years,
        "norm": args.norm, "preproc": args.preproc,
    }
    torch.save(ckpt, os.path.splitext(args.out)[0] + ".pt")
    print("saved checkpoint", flush=True)

    # In-domain metrics on the held-out validation samples.
    rows = []
    for sp, drug in (CORE_TASKS if args.tasks == "core" else ALL_TASKS):
        tag = SHORT[(sp, drug)]
        g = va_df[(va_df.species == sp) & (va_df.drug == drug)]
        if len(g) < 20 or g.response.nunique() < 2:
            continue
        idx = g.index.values
        with torch.no_grad():
            p = torch.sigmoid(model(Xg[va["sample"][idx]], fpg[va["drug"][idx]], va["species"][idx])).cpu().numpy()
        m = compute_metrics(g.response.values, p)
        rows.append({"variant": args.tag, "task": tag, "species": sp, "drug": drug, "protocol": "in_domain", "test_site": "A2017",
                     "n_train": int(tr_mask.sum()), "n_train_pos": int(ytr.sum()), "n_test": len(g),
                     "n_test_pos": int(g.response.sum()), **m})

    # External sites.
    for site in SITES:
        yd = get_year(site)
        t = yd.table
        t = t[t.sample_id.map(year_map) == site]
        samples = sorted(t.sample_id.unique())
        sidx = {s: i for i, s in enumerate(samples)}
        Xs = torch.from_numpy(preproc_np(np.asarray(yd.raw[[yd.index[s] for s in samples]], dtype=np.float32), args.preproc)).to(device)
        for sp, drug in (CORE_TASKS if args.tasks == "core" else ALL_TASKS):
            g = t[(t.species == sp) & (t.drug == drug)]
            if len(g) < 50 or g.response.nunique() < 2:
                continue
            tag = SHORT[(sp, drug)]
            xi = torch.tensor([sidx[s] for s in g.sample_id], device=device)
            di = torch.tensor([dr_idx[d] for d in g.drug], device=device)
            si = torch.tensor([sp_idx[s] for s in g.species], device=device)
            with torch.no_grad():
                p = torch.sigmoid(model(Xs[xi], fpg[di], si)).cpu().numpy()
            m = compute_metrics(g.response.values, p)
            rows.append({"variant": args.tag, "task": tag, "species": sp, "drug": drug, "protocol": "temporal" if site == "A2018" else "cross_site",
                         "test_site": site, "n_train": int(tr_mask.sum()), "n_train_pos": int(ytr.sum()),
                         "n_test": len(g), "n_test_pos": int(g.response.sum()), **m})
            print(f"{tag} {site} AUROC {m['auroc']:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()