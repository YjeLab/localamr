"""Anchored hybrid v2: base logit as fixed offset, ML learns ONLY residual corrections.

  anc_lr    torch LR: logit = base_logit(frozen coef 1) + w @ PCA20(h), strong L2
  xgb_margin XGBoost with base_margin=base_logit, features PCA20(h)+drug onehot
  xgb_joint  same + rows weighted mix of SOURCE replay rows (target_frac weighting)
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def anchored_lr(Xtr, base_tr, ytr, Xte, base_te, epochs=300, lr=0.05, wd=1e-2):
    """logit = base + w.x ; only w,b trained."""
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    bt = torch.tensor(base_tr, dtype=torch.float32, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    w = torch.zeros(Xt.shape[1], device=DEV, requires_grad=True)
    b = torch.zeros(1, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(epochs):
        z = bt + Xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + wd * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Xe = torch.tensor(Xte, dtype=torch.float32, device=DEV)
        z = torch.tensor(base_te, dtype=torch.float32, device=DEV) + Xe @ w + b
    return z.cpu().numpy()


def main():
    rows_out = []
    t0 = time.time()
    for sp in ["Escherichia_coli", "Klebsiella_pneumoniae", "Staphylococcus_aureus"]:
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{sp}.npz"), allow_pickle=True)
        H, logits, Y, cc, site = z["H"], z["logits"], z["Y"], z["cc"], z["site"].astype(str)
        drugs = [str(d) for d in z["drugs"]]
        m = Y.shape[1]
        pca = PCA(n_components=20, random_state=0).fit(H[site == "A2017"])
        Hp = pca.transform(H).astype(np.float32)
        src_pool = np.where(site == "A2017")[0]
        for tsite in ["A2018", "B2018", "C2018", "D2018"]:
            idx_all = np.where(site == tsite)[0]
            if len(idx_all) < 250:
                continue
            for k in [10, 25, 50, 200]:
                for seed in [0, 1, 2]:
                    rng = np.random.default_rng(seed * 1000 + k)
                    perm = idx_all[rng.permutation(len(idx_all))]
                    ctx_iso, test_iso = perm[:k], perm[k:]
                    ci, cj, cy = [], [], []
                    for i in ctx_iso:
                        for j in range(m):
                            if not np.isnan(Y[i, j]):
                                ci.append(int(i)); cj.append(int(j)); cy.append(float(Y[i, j]))
                    if len(cy) < 8:
                        continue
                    ci, cj, cy = np.array(ci), np.array(cj), np.array(cy)
                    oh_c = np.eye(m, dtype=np.float32)[cj]
                    Xc = np.hstack([oh_c, Hp[ci]])
                    base_c = logits[ci, cj]
                    # xgb margin model (joint panel)
                    dtrain = xgb.DMatrix(Xc, label=cy, base_margin=base_c)
                    params = dict(max_depth=3, eta=0.1, reg_lambda=2.0, min_child_weight=5,
                                  objective="binary:logistic", verbosity=0)
                    bst = xgb.train(params, dtrain, num_boost_round=150)
                    for j, dname in enumerate(drugs):
                        trows = [int(i) for i in test_iso if not np.isnan(Y[i, j])]
                        if len(trows) < 30:
                            continue
                        y = Y[trows, j].astype(int)
                        if y.sum() in (0, len(y)):
                            continue
                        rec = dict(species=sp, site=tsite, k=k, seed=seed, drug=dname)
                        rec["zero"] = roc_auc_score(y, logits[trows, j])
                        # anchored lr (per drug rows only)
                        sel = cj == j
                        if sel.sum() >= 8 and len(np.unique(cy[sel])) > 1:
                            zte = anchored_lr(Hp[ci[sel]], logits[ci[sel], j], cy[sel],
                                              Hp[trows], logits[trows, j])
                            rec["anc_lr"] = roc_auc_score(y, zte)
                        else:
                            rec["anc_lr"] = np.nan
                        # xgb margin
                        oh_t = np.zeros((len(trows), m), dtype=np.float32); oh_t[:, j] = 1.0
                        Xt = np.hstack([oh_t, Hp[trows]])
                        dte = xgb.DMatrix(Xt, base_margin=logits[trows, j])
                        rec["xgb_margin"] = roc_auc_score(y, bst.predict(dte))
                        rows_out.append(rec)
            print(f"{sp} {tsite} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows_out)
    out = os.path.join(ROOT, "results", "meta", "hybrid_adapt2.csv")
    df.to_csv(out, index=False)
    piv = df.pivot_table(index=["species", "site", "k"], values=["zero", "anc_lr", "xgb_margin"], aggfunc="mean")
    print("\nmacro AUROC:")
    print(piv.groupby("k").mean().round(3).to_string())
    print("\ndelta vs zero per k:")
    for meth in ["anc_lr", "xgb_margin"]:
        print(meth, dict((piv[meth] - piv["zero"]).groupby("k").mean().round(4)))
    # split cross-site vs temporal
    piv2 = piv.reset_index()
    cs = piv2[piv2.site != "A2018"]
    print("\ncross-site only delta:")
    for meth in ["anc_lr", "xgb_margin"]:
        print(meth, dict((cs[meth] - cs["zero"]).groupby(cs.k).mean().round(4)))
    print("wrote", out)


if __name__ == "__main__":
    main()
