"""P0a: does correcting measurable m/z shift improve zero-shot transfer?

If yes: technical drift matters -> paper narrative must soften the 'biological only' claim.
If no:  direct evidence that measurable drift is NOT the transfer bottleneck.
"""
import os, sys
import numpy as np
import pandas as pd
import torch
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


def main():
    ck = torch.load(os.path.join(ROOT, "results", "pilots", "hours_base_mt_bn_raw.pt"),
                    map_location="cpu", weights_only=False)
    model = Model(6000, 1024, len(ck["species"]), ck["hidden"], ck["dropout"], ck["norm"])
    model.load_state_dict(ck["state_dict"])
    model.to(DEV).eval()
    fp = torch.from_numpy(load_fingerprints(ck["drugs"])).float().to(DEV)
    mz = pd.read_csv(os.path.join(ROOT, "results", "diag", "mzshift.csv"))
    rows = []
    for species, drugs in PANEL.items():
        z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{species.replace(' ','_')}.npz"), allow_pickle=True)
        Y, site, sids = z["Y"], z["site"].astype(str), z["sample_id"].astype(str)
        sp_i = ck["sp_idx"][species]
        lagtab = {(r.species, r.site): int(r.best_lag) for r in mz.itertuples()}
        for tsite in ["A2018", "B2018", "C2018", "D2018"]:
            idx = np.where(site == tsite)[0]
            if len(idx) < 150:
                continue
            yd = get_year(tsite)
            rr = np.array([yd.index[s] for s in sids[idx]])
            X = np.asarray(yd.raw[rr], dtype=np.float32)
            lag = lagtab.get((species, tsite), 0)
            variants = {"raw": X, f"shift{lag:+d}": np.roll(X, lag, axis=1) if lag != 0 else X.copy()}
            # zero-edge artifacts from rolling
            if lag > 0:
                variants[f"shift{lag:+d}"][:, :lag] = 0
            elif lag < 0:
                variants[f"shift{lag:+d}"][:, lag:] = 0
            for vname, Xv in variants.items():
                Xt = torch.from_numpy(Xv)
                with torch.no_grad():
                    logits = np.zeros((len(idx), len(drugs)), dtype=np.float32)
                    for i0 in range(0, len(idx), 512):
                        xb = Xt[i0:i0+512].to(DEV)
                        for j, d in enumerate(drugs):
                            di = torch.full((xb.shape[0],), ck["dr_idx"][d], dtype=torch.long, device=DEV)
                            si = torch.full((xb.shape[0],), sp_i, dtype=torch.long, device=DEV)
                            logits[i0:i0+512, j] = model(xb, fp[di], si).cpu().numpy()
                for j, d in enumerate(drugs):
                    ok = ~np.isnan(Y[idx, j])
                    ii = idx[ok]
                    y = Y[ii, j].astype(int)
                    if len(y) < 100 or y.sum() in (0, len(y)):
                        continue
                    rows.append(dict(species=species, site=tsite, drug=d, variant=vname,
                                     lag=lag, auroc=roc_auc_score(y, logits[ok, j])))
            print(f"{species[:2]} {tsite} lag={lag} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "meta", "shift_correct.csv"), index=False)
    piv = df.pivot_table(index=["species", "site", "drug"], columns="variant", values="auroc")
    piv["delta"] = piv.iloc[:, 1] - piv.iloc[:, 0]
    print("\nper-site mean: raw vs shifted (only rows where lag != 0 matter):")
    for (sp, st), g in df.groupby(["species", "site"]):
        wide = g.pivot_table(index="drug", columns="variant", values="auroc")
        cols = list(wide.columns)
        if len(cols) == 2:
            d = (wide[cols[1]] - wide[cols[0]]).mean()
            print(f"{sp[:2]} {st} (lag={g.lag.iloc[0]}): raw {wide[cols[0]].mean():.3f} -> shifted {wide[cols[1]].mean():.3f}  delta {d:+.4f}")


if __name__ == "__main__":
    main()
