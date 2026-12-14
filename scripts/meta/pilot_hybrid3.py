"""Anchored hybrid v3: close the compression loophole.
xgb_raw: XGBoost base_margin=base_logit, features = raw spectra PCA-100 + drug onehot.
If even with raw-spectra access the anchored GBM learns nothing useful,
the 'frozen features' critique is dead: adaptation must reshape representation.
"""
import os, sys, time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from utils.data import get_year, official_year_map

PANEL = {
    "Escherichia_coli": ("Escherichia coli", ["Ciprofloxacin", "Ceftriaxone", "Cefepime", "Ceftazidime"]),
    "Klebsiella_pneumoniae": ("Klebsiella pneumoniae", ["Ciprofloxacin", "Ceftriaxone", "Ceftazidime"]),
    "Staphylococcus_aureus": ("Staphylococcus aureus", ["Oxacillin", "Clindamycin"]),
}

def main():
    year_map = official_year_map()
    rows_out = []
    t0 = time.time()
    for sp, (spname, drugs) in PANEL.items():
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{sp}.npz"), allow_pickle=True)
        logits, Y, site = z["logits"], z["Y"], z["site"].astype(str)
        sids = z["sample_id"].astype(str)
        m = Y.shape[1]
        # load raw spectra aligned to meta rows (per year archive)
        X = np.zeros((len(sids), 6000), dtype=np.float32)
        year_cache = {}
        # group row indices by site to load efficiently
        for st in sorted(set(site)):
            yd = get_year(st)
            rows = np.where(site == st)[0]
            idx = np.array([yd.index[s] for s in sids[rows]])
            X[rows] = np.asarray(yd.raw[idx], dtype=np.float32)
        Xp = PCA(n_components=100, random_state=0).fit_transform(np.log1p(X[site == "A2017"]))
        pca = PCA(n_components=100, random_state=0).fit(np.log1p(X[site == "A2017"]))
        Hp = pca.transform(np.log1p(X)).astype(np.float32)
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
                    Xc = np.hstack([np.eye(m, dtype=np.float32)[cj], Hp[ci]])
                    dtrain = xgb.DMatrix(Xc, label=cy, base_margin=logits[ci, cj])
                    bst = xgb.train(dict(max_depth=3, eta=0.15, reg_lambda=1.0, min_child_weight=3,
                                         objective="binary:logistic", verbosity=0), dtrain, num_boost_round=200)
                    for j, dname in enumerate(drugs):
                        trows = [int(i) for i in test_iso if not np.isnan(Y[i, j])]
                        if len(trows) < 30:
                            continue
                        y = Y[trows, j].astype(int)
                        if y.sum() in (0, len(y)):
                            continue
                        oh_t = np.zeros((len(trows), m), dtype=np.float32); oh_t[:, j] = 1.0
                        Xt = np.hstack([oh_t, Hp[trows]])
                        dte = xgb.DMatrix(Xt, base_margin=logits[trows, j])
                        rows_out.append(dict(species=sp, site=tsite, k=k, seed=seed, drug=dname,
                                             zero=roc_auc_score(y, logits[trows, j]),
                                             xgb_raw=roc_auc_score(y, bst.predict(dte))))
            print(f"{sp} {tsite} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows_out)
    out = os.path.join(ROOT, "results", "meta", "hybrid_adapt3.csv")
    df.to_csv(out, index=False)
    piv = df.pivot_table(index=["species", "site", "k"], values=["zero", "xgb_raw"], aggfunc="mean")
    print("\nmacro AUROC:")
    print(piv.groupby("k").mean().round(3).to_string())
    piv2 = piv.reset_index()
    cs = piv2[piv2.site != "A2018"]
    print("\ncross-site delta xgb_raw - zero:", dict((cs.xgb_raw - cs.zero).groupby(cs.k).mean().round(4)))
    print("wrote", out)

if __name__ == "__main__":
    main()
