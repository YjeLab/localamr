"""P1a: are cluster-conditioned resistance rates stable across sites?

The granularity-robust core of the lineage argument. For clusters with enough
measured isolates in BOTH sites, compare per-cluster resistance rates.
If cross-site correlation is low while within-site (temporal) correlation is
high: resistance is NOT a fixed clone property across hospitals - ecology is
genuinely local. This does not depend on clusters being 'true' clones:
whatever the spectral partition captures, its label associations do not transfer.
"""
import os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def main():
    rows = []
    detail = []
    for sp in ["Escherichia_coli", "Klebsiella_pneumoniae", "Staphylococcus_aureus"]:
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{sp}.npz"), allow_pickle=True)
        Y, site, cc, cf = z["Y"], z["site"].astype(str), z["cc"], z["cf"]
        drugs = [str(d) for d in z["drugs"]]
        for gran, clab in [("coarse", cc), ("fine", cf)]:
            for j, d in enumerate(drugs):
                meas = ~np.isnan(Y[:, j])
                # per-cluster rate per site
                def rates(sel):
                    out = {}
                    for c in np.unique(clab[sel & (clab >= 0)]):
                        m = sel & (clab == c) & meas
                        if m.sum() >= 1:
                            out[c] = (Y[m, j].mean(), m.sum())
                    return out
                rA = rates(site == "A2017")
                for tsite in ["A2018", "B2018", "C2018", "D2018"]:
                    rT = rates(site == tsite)
                    shared = [c for c in rA if c in rT and rA[c][1] >= 15 and rT[c][1] >= 15]
                    if len(shared) < 5:
                        continue
                    xa = np.array([rA[c][0] for c in shared])
                    xt = np.array([rT[c][0] for c in shared])
                    w = np.array([min(rA[c][1], rT[c][1]) for c in shared], dtype=float)
                    # weighted correlation
                    def wcov(x, y, w):
                        mx, my = np.average(x, weights=w), np.average(y, weights=w)
                        return np.average((x-mx)*(y-my), weights=w) / np.sqrt(np.average((x-mx)**2, weights=w) * np.average((y-my)**2, weights=w) + 1e-12)
                    r = wcov(xa, xt, w)
                    mae = np.abs(xa - xt).mean()
                    rows.append(dict(species=sp, gran=gran, drug=d, site=tsite,
                                     n_shared=len(shared), wcorr=r, mae_rate_diff=mae,
                                     mean_A=xa.mean(), mean_T=xt.mean()))
                    for c in shared:
                        detail.append(dict(species=sp, gran=gran, drug=d, site=tsite, cluster=int(c),
                                           rate_A=rA[c][0], rate_T=rT[c][0], nA=rA[c][1], nT=rT[c][1]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "meta", "clone_rate_stability.csv"), index=False)
    pd.DataFrame(detail).to_csv(os.path.join(ROOT, "results", "meta", "clone_rate_detail.csv"), index=False)
    print("weighted correlation of per-cluster resistance rates, A2017 vs target:")
    print()
    for gran in ["coarse", "fine"]:
        print(f"--- {gran} ---")
        piv = df[df.gran == gran].pivot_table(index=["species", "drug"], columns="site", values="wcorr")
        print(piv.round(2).to_string())
        print()
    print("mean |rate difference| across shared clusters (coarse):")
    piv2 = df[df.gran == "coarse"].pivot_table(index=["species"], columns="site", values="mae_rate_diff")
    print(piv2.round(3).to_string())
    print()
    print("summary: median wcorr by site (coarse):")
    print(df[df.gran == "coarse"].groupby("site").wcorr.median().round(3).to_string())

if __name__ == "__main__":
    main()
