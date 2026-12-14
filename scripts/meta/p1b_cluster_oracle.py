"""P1b: strict cluster-shift oracle with correct offset logic and cross-fitting.

logit = base_logit (fixed, coefficient 1) + shift[cluster]
shifts fit by gradient descent with L2 shrinkage toward 0, within training
folds only; evaluation on held-out fold. This is the honest ceiling of
cluster-level adaptation with effectively unlimited local labels (uses all
target-site data cross-fitted).
"""
import os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_shifts(base, clu, y, ncl, lam=10.0, epochs=300, lr=0.05):
    bt = torch.tensor(base, dtype=torch.float32, device=DEV)
    ct = torch.tensor(clu, dtype=torch.long, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    sh = torch.zeros(ncl, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([sh], lr=lr)
    for _ in range(epochs):
        z = bt + sh[ct]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + lam * (sh ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return sh.detach()


def main():
    rows = []
    for sp in ["Escherichia_coli", "Klebsiella_pneumoniae", "Staphylococcus_aureus"]:
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{sp}.npz"), allow_pickle=True)
        logits, Y, cc, site = z["logits"], z["Y"], z["cc"], z["site"].astype(str)
        drugs = [str(d) for d in z["drugs"]]
        ncl = int(cc.max()) + 1
        for tsite in ["A2018", "B2018", "C2018", "D2018"]:
            m = site == tsite
            if m.sum() < 150:
                continue
            for j, d in enumerate(drugs):
                idx = np.where(m & ~np.isnan(Y[:, j]) & (cc >= 0))[0]
                if len(idx) < 100:
                    continue
                y = Y[idx, j].astype(int)
                if y.sum() in (0, len(y)):
                    continue
                bl = logits[idx, j]
                cl = cc[idx]
                a_zero = roc_auc_score(y, bl)
                skf = StratifiedKFold(5, shuffle=True, random_state=0)
                pred = np.zeros(len(y))
                for tr, te in skf.split(bl.reshape(-1, 1), y):
                    sh = fit_shifts(bl[tr], cl[tr], y[tr], ncl)
                    pred[te] = bl[te] + sh.cpu().numpy()[cl[te]]
                a_clu = roc_auc_score(y, pred)
                rows.append(dict(species=sp, site=tsite, drug=d, zero=a_zero, clu_oracle=a_clu,
                                 delta=a_clu - a_zero, n=len(y)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "meta", "cluster_oracle_strict.csv"), index=False)
    print("strict cluster-shift oracle (cross-fitted, base-offset):")
    piv = df.pivot_table(index=["species", "site"], values=["zero", "clu_oracle", "delta"], aggfunc="mean")
    print(piv.round(3).to_string())
    print()
    cs = df[df.site != "A2018"]
    print(f"cross-site mean: zero {cs.zero.mean():.3f} -> cluster oracle {cs.clu_oracle.mean():.3f} (delta {(cs.delta).mean():+.4f})")
    print(f"compare: Hours ft at k=200 cross-site was +0.056 - i.e. full-label cluster inference explains only a fraction")

if __name__ == "__main__":
    main()
