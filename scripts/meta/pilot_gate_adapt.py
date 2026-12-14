"""Mechanism-gated adaptation pilot.

Gate: x' = x * exp(W @ ctrl), W = precomputed linear-interpolation matrix
(6000 bins x K control points). Only the gate (and optionally the head) is
tuned during adaptation, with the same full-replay + adaptive-weighting
protocol as Hours. Compares:
  zero       no adaptation
  gate       tune gate only
  gate_head  tune gate + head
  ft         full fine-tune (reference, Hours recipe)
"""
import argparse, copy, os, sys, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pilots"))

from utils.data import get_year, official_year_map
from pilot_hours_base import Model, load_fingerprints

PANEL = {
    "Escherichia coli": ["Ciprofloxacin", "Ceftriaxone", "Cefepime", "Ceftazidime"],
    "Klebsiella pneumoniae": ["Ciprofloxacin", "Ceftriaxone", "Ceftazidime"],
    "Staphylococcus aureus": ["Oxacillin", "Clindamycin"],
}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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

    def gate(self):
        return torch.exp(self.W @ self.gate_ctrl)

    def forward(self, x, d, s):
        return self.base(x * self.gate(), d, s)


def build_species_site(species, site, year_map):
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
    return {"X": X, "samples": samples, "Y": Y, "drugs": drugs}


def rows_from_isolates(Y, iso_idx):
    """Return arrays (iso, drug, y) of measured entries for given isolates."""
    ii, jj, yy = [], [], []
    for i in iso_idx:
        for j in range(Y.shape[1]):
            if not np.isnan(Y[i, j]):
                ii.append(int(i)); jj.append(int(j)); yy.append(float(Y[i, j]))
    return np.array(ii), np.array(jj), np.array(yy, dtype=np.float32)


def adapt_and_eval(model, gate_only_mode, src, tgt, ctx_iso, test_idx, fp, ck, species,
                   epochs, lr, target_frac, seed):
    """Train with replay-weighted protocol on given trainable params, eval per drug."""
    sp_i = ck["sp_idx"][species]
    drugs = tgt["drugs"]
    torch.manual_seed(seed)
    m = copy.deepcopy(model).to(DEV)
    # freeze everything, then unfreeze per mode
    for p in m.parameters():
        p.requires_grad = False
    if gate_only_mode in ("gate", "gate_head"):
        m.gate_ctrl.requires_grad = True
    if gate_only_mode in ("gate_head",):
        for p in m.base.head.parameters():
            p.requires_grad = True
    if gate_only_mode in ("ft",):
        for p in m.base.parameters():
            p.requires_grad = True
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

    Xs = src["X"].to(DEV); Ys = src["Y"]
    si, sj, sy = rows_from_isolates(Ys, np.arange(len(Ys)))
    ti, tj, ty = rows_from_isolates(tgt["Y"], ctx_iso)
    n_t, n_s = len(ty), len(sy)
    w_t = target_frac / max(n_t, 1)
    w_s = (1 - target_frac) / max(n_s, 1)
    rw = torch.full((len(sy),), w_s, dtype=torch.float32, device=DEV)
    tw = torch.full((len(ty),), w_t, dtype=torch.float32, device=DEV)
    Xt = tgt["X"].to(DEV)
    ti_t = torch.from_numpy(ti).long().to(DEV)
    ty_t = torch.from_numpy(ty).float().to(DEV)
    si_t = torch.from_numpy(si).long().to(DEV)
    sy_t = torch.from_numpy(sy).float().to(DEV)
    drug_idx = ck["dr_idx"]
    sj_global = torch.tensor([drug_idx[drugs[j]] for j in sj], dtype=torch.long, device=DEV)
    tj_global = torch.tensor([drug_idx[drugs[j]] for j in tj], dtype=torch.long, device=DEV)
    fpd = fp.to(DEV)

    for ep in range(epochs):
        perm = torch.randperm(len(sy), device=DEV)
        for b0 in range(0, len(sy), 2048):
            bidx = perm[b0:b0 + 2048]
            xb = Xs[si_t[bidx]]
            di = sj_global[bidx]
            spv = torch.full((len(bidx),), sp_i, dtype=torch.long, device=DEV)
            out = m(xb, fpd[di], spv)
            loss = nn.functional.binary_cross_entropy_with_logits(out, sy_t[bidx], weight=rw[bidx])
            # target rows
            if len(ty) > 1 and ep >= 0:
                xbt = Xt[ti_t]
                dit = tj_global
                spt = torch.full((len(ti_t),), sp_i, dtype=torch.long, device=DEV)
                outt = m(xbt, fpd[dit], spt)
                loss = loss + nn.functional.binary_cross_entropy_with_logits(outt, ty_t, weight=tw)
            opt.zero_grad()
            loss.backward()
            opt.step()
    # eval
    m.eval()
    res = {}
    with torch.no_grad():
        for j, dname in enumerate(drugs):
            tidx = np.array([i for i in test_idx if not np.isnan(tgt["Y"][i, j])])
            if len(tidx) < 30:
                continue
            y = tgt["Y"][tidx, j].astype(int)
            if y.sum() in (0, len(y)):
                continue
            xb = Xt[torch.from_numpy(tidx).long().to(DEV)]
            di = torch.full((len(tidx),), drug_idx[dname], dtype=torch.long, device=DEV)
            spv = torch.full((len(tidx),), sp_i, dtype=torch.long, device=DEV)
            out = m(xb, fpd[di], spv)
            res[dname] = (roc_auc_score(y, out.cpu().numpy()), len(y))
    return res, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species-idx", type=int, default=0)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "results", "pilots", "hours_base_mt_bn_raw.pt"))
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50, 200])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--sites", nargs="+", default=["A2018", "B2018", "C2018", "D2018"])
    ap.add_argument("--methods", nargs="+", default=["zero", "gate", "gate_head", "ft"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--target-frac", type=float, default=0.7)
    ap.add_argument("--n-ctrl", type=int, default=200)
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    species = list(PANEL)[args.species_idx]
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base = Model(6000, 1024, len(ck["species"]), ck["hidden"], ck["dropout"], ck["norm"])
    base.load_state_dict(ck["state_dict"])
    fp = torch.from_numpy(load_fingerprints(ck["drugs"])).float()
    year_map = official_year_map()
    gm = GatedModel(base, 6000, args.n_ctrl)

    print(f"species={species} methods={args.methods} ks={args.ks}", flush=True)
    src = build_species_site(species, "A2017", year_map)
    rows_out = []
    t00 = time.time()
    for site in args.sites:
        tgt = build_species_site(species, site, year_map)
        if tgt is None or len(tgt["samples"]) < 250:
            print(f"{site}: skip (too few)", flush=True)
            continue
        n = len(tgt["samples"])
        for k in args.ks:
            for seed in args.seeds:
                rng = np.random.default_rng(seed * 1000 + k)
                perm = rng.permutation(n)
                ctx_iso = perm[:k]
                test_idx = perm[k:]
                for method in args.methods:
                    if method == "zero":
                        gmz = copy.deepcopy(gm).to(DEV).eval()
                        res = eval_only(gmz, tgt, test_idx, fp, ck, species)
                    else:
                        ep = args.epochs if method != "ft" else args.ft_epochs
                        lr = args.lr if method != "ft" else 3e-4
                        res, _ = adapt_and_eval(gm, method, src, tgt, ctx_iso, test_idx, fp, ck,
                                                species, ep, lr, args.target_frac, seed)
                    for dname, (a, nt) in res.items():
                        rows_out.append(dict(species=species, site=site, k=k, seed=seed,
                                             method=method, drug=dname, auroc=a, n_test=nt))
                print(f"{site} k={k} seed={seed} done ({time.time()-t00:.0f}s)", flush=True)
    df = pd.DataFrame(rows_out)
    out = os.path.join(ROOT, "results", "meta", f"gate_adapt_{species.replace(' ','_')}_{args.tag}.csv")
    df.to_csv(out, index=False)
    piv = df.pivot_table(index=["site", "k"], columns="method", values="auroc", aggfunc="mean")
    print(piv.round(3).to_string(), flush=True)
    print("wrote", out, flush=True)


def eval_only(m, tgt, test_idx, fp, ck, species):
    m.eval()
    sp_i = ck["sp_idx"][species]
    drug_idx = ck["dr_idx"]
    drugs = tgt["drugs"]
    Xt = tgt["X"].to(DEV)
    fpd = fp.to(DEV)
    res = {}
    with torch.no_grad():
        for j, dname in enumerate(drugs):
            tidx = np.array([i for i in test_idx if not np.isnan(tgt["Y"][i, j])])
            if len(tidx) < 30:
                continue
            y = tgt["Y"][tidx, j].astype(int)
            if y.sum() in (0, len(y)):
                continue
            xb = Xt[torch.from_numpy(tidx).long().to(DEV)]
            di = torch.full((len(tidx),), drug_idx[dname], dtype=torch.long, device=DEV)
            spv = torch.full((len(tidx),), sp_i, dtype=torch.long, device=DEV)
            out = m(xb, fpd[di], spv)
            res[dname] = (roc_auc_score(y, out.cpu().numpy()), len(y))
    return res


if __name__ == "__main__":
    main()
