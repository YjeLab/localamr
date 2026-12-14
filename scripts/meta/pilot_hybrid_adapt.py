"""Hybrid adaptation: frozen deep embeddings + classical ML local adaptation.

Tests whether gradient boosting / logistic regression on frozen Hours
embeddings + base logits can match or beat gradient fine-tuning, especially
in the low-k regime. All computation CPU, per-cell seconds.

Methods per cell (species x site x k x seed):
  zero        base logit, no adaptation
  lr_emb      logistic regression on [base_logit, PCA20(H)], per drug
  gbm_emb     HistGradientBoosting on [drug-onehot, base_logit, PCA20(H)], panel rows jointly
  gbm_full    same with full 256-d embedding instead of PCA20
  target_gbm_raw  GBM on raw? (skipped: raw not in meta npz)
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    rows_out = []
    t0 = time.time()
    for sp in ["Escherichia_coli", "Klebsiella_pneumoniae", "Staphylococcus_aureus"]:
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{sp}.npz"), allow_pickle=True)
        H, logits, Y, cc, site = z["H"], z["logits"], z["Y"], z["cc"], z["site"].astype(str)
        drugs = [str(d) for d in z["drugs"]]
        m = Y.shape[1]
        # global PCA on source embeddings (fit on A2017 to avoid any target leakage)
        src_mask = site == "A2017"
        pca = PCA(n_components=20, random_state=0).fit(H[src_mask])
        Hp = pca.transform(H).astype(np.float32)
        for tsite in ["A2018", "B2018", "C2018", "D2018"]:
            idx_all = np.where(site == tsite)[0]
            if len(idx_all) < 250:
                continue
            for k in [10, 25, 50, 200]:
                for seed in [0, 1, 2]:
                    rng = np.random.default_rng(seed * 1000 + k)
                    perm = idx_all[rng.permutation(len(idx_all))]
                    ctx_iso, test_iso = perm[:k], perm[k:]
                    # build context panel rows
                    ci, cj, cy = [], [], []
                    for i in ctx_iso:
                        for j in range(m):
                            if not np.isnan(Y[i, j]):
                                ci.append(int(i)); cj.append(int(j)); cy.append(float(Y[i, j]))
                    if len(cy) < 8:
                        continue
                    ci, cj, cy = np.array(ci), np.array(cj), np.array(cy)
                    # feature matrices
                    def feats(iso, j, kind):
                        base = np.column_stack([logits[iso, j], Hp[iso]])
                        if kind == "joint":
                            oh = np.zeros((len(iso), m), dtype=np.float32)
                            oh[np.arange(len(iso)), j] = 1.0
                            return np.hstack([oh, base])
                        return base
                    Xc_joint = np.hstack([np.eye(m, dtype=np.float32)[cj], np.column_stack([logits[ci, cj], Hp[ci]])])
                    # fit joint GBM once per cell
                    gbm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08,
                                                         max_depth=3, l2_regularization=1.0,
                                                         min_samples_leaf=5)
                    gbm.fit(Xc_joint, cy)
                    Hf = H[ci]
                    Xc_full = np.hstack([np.eye(m, dtype=np.float32)[cj], np.column_stack([logits[ci, cj], Hf])])
                    gbmf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                                          max_depth=3, l2_regularization=1.0,
                                                          min_samples_leaf=5)
                    gbmf.fit(Xc_full, cy)
                    for j, dname in enumerate(drugs):
                        trows = [int(i) for i in test_iso if not np.isnan(Y[i, j])]
                        if len(trows) < 30:
                            continue
                        y = Y[trows, j].astype(int)
                        if y.sum() in (0, len(y)):
                            continue
                        rec = dict(species=sp, site=tsite, k=k, seed=seed, drug=dname)
                        rec["zero"] = roc_auc_score(y, logits[trows, j])
                        # lr per drug: rows of this drug only in context
                        sel = cj == j
                        if sel.sum() >= 8 and len(np.unique(cy[sel])) > 1:
                            Xtr = np.column_stack([logits[ci[sel], j], Hp[ci[sel]]])
                            lr = LogisticRegression(C=0.5, max_iter=2000).fit(Xtr, cy[sel])
                            Xte = np.column_stack([logits[trows, j], Hp[trows]])
                            rec["lr_emb"] = roc_auc_score(y, lr.decision_function(Xte))
                        else:
                            rec["lr_emb"] = np.nan
                        # joint gbm
                        oh = np.zeros((len(trows), m), dtype=np.float32)
                        oh[:, j] = 1.0
                        Xte_j = np.hstack([oh, np.column_stack([logits[trows, j], Hp[trows]])])
                        rec["gbm_emb"] = roc_auc_score(y, gbm.predict_proba(Xte_j)[:, 1])
                        Xte_f = np.hstack([oh, np.column_stack([logits[trows, j], H[trows]])])
                        rec["gbm_full"] = roc_auc_score(y, gbmf.predict_proba(Xte_f)[:, 1])
                        rows_out.append(rec)
            print(f"{sp} {tsite} done ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows_out)
    out = os.path.join(ROOT, "results", "meta", "hybrid_adapt.csv")
    df.to_csv(out, index=False)
    print("\nmacro AUROC by method (mean over drugs/seeds):")
    piv = df.pivot_table(index=["species", "site", "k"], values=["zero", "lr_emb", "gbm_emb", "gbm_full"], aggfunc="mean")
    summ = piv.groupby("k").mean().round(3)
    print(summ.to_string())
    print("\ndelta vs zero:")
    for meth in ["lr_emb", "gbm_emb", "gbm_full"]:
        d = (piv[meth] - piv["zero"]).groupby("k").mean().round(4)
        print(meth, dict(d))
    print("wrote", out)


if __name__ == "__main__":
    main()
