"""Reviewer-driven supplementary analyses computed from result files.

Outputs to results/paper_exhibits/revision/:
  ablation_table.csv         -- component ablation (zero / no-replay FT / FT+replay / +PL)
  restricted_k.csv           -- k=25/50/200 restricted to cells evaluable at every k
  adaptation_auprc.csv       -- macro AUPRC for the primary budgets
  clinical_metrics.csv       -- sensitivity/specificity/VME/ME at validation-Youden
  mechanism_same_split.csv   -- paired deltas for frozen-feature and gate controls
  multiyear_macro.csv        -- source-pool ablation (A2017 vs A2015-17 vs A2015-18)
  zsamr_raw_macro.csv        -- ZeroShotAMR raw-spectra sensitivity row for Table 2
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "paper_exhibits", "revision")
HOSP = ["B2018", "C2018", "D2018"]


def hospital_macro(df: pd.DataFrame, value: str) -> float:
    sub = df[df.site.isin(HOSP)]
    per_site = sub.groupby(["site", "task"])[value].mean().groupby("site").mean()
    return float(per_site.mean())


def paired(k: int, df: pd.DataFrame, base: str, other: str,
           value: str = "auroc", n_boot: int = 5000, seed: int = 0,
           sites: list | None = None) -> dict:
    use = HOSP if sites is None else sites
    g = (df[(df.k == k) & df.site.isin(use)]
         .groupby(["task", "site", "method"])[value].mean().unstack())
    g = g.dropna(subset=[base, other])
    d = (g[other] - g[base]).values
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"n": len(d), "delta": float(d.mean()),
            "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5)),
            "positive": int((d > 0).sum()),
            "p_wilcoxon": float(wilcoxon(d).pvalue) if len(d) > 5 else float("nan")}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    main_df = pd.read_csv(os.path.join(ROOT, "results", "pilots", "hours_final_5seed.csv"))
    norep = pd.read_csv(os.path.join(ROOT, "results", "pilots", "hours_noreplay.csv"))

    # ---- 1. component ablation -----------------------------------------
    rows = []
    for k in [25, 50, 200]:
        z = main_df[(main_df.k == k) & (main_df.method == "zero") & main_df.site.isin(HOSP)]
        nr = norep[(norep.k == k) & (norep.method == "ft_panel") & norep.site.isin(HOSP)]
        comb = pd.concat([z, nr], ignore_index=True)
        r = paired(k, comb, "zero", "ft_panel")
        rows.append({"k": k, "component": "Panel FT, no replay",
                     "macro_auroc": hospital_macro(nr, "auroc"), **r})
        for m, name in [("ft_panel", "Panel FT + replay"),
                        ("ft_panel_pl", "Panel FT + replay + PL")]:
            r = paired(k, main_df, "zero", m)
            rows.append({"k": k, "component": name,
                         "macro_auroc": hospital_macro(main_df[(main_df.k == k) & (main_df.method == m)], "auroc"), **r})
        rows.append({"k": k, "component": "Zero-shot",
                     "macro_auroc": hospital_macro(z, "auroc"), "n": 22, "delta": 0.0})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ablation_table.csv"), index=False)

    # ---- 2. restricted label-budget grid -------------------------------
    cross = main_df[main_df.site.isin(HOSP)].copy()
    cells_all = (cross[cross.k == 200].groupby(["task", "site"]).auroc.count()
                 .reset_index()[["task", "site"]])
    restricted = cross.merge(cells_all, on=["task", "site"], how="inner")
    rows = []
    for k in [25, 50, 200]:
        g = restricted[restricted.k == k]
        for m in ["zero", "ft_panel", "ft_panel_pl"]:
            rows.append({"k": k, "method": m, "macro_auroc": hospital_macro(g[g.method == m], "auroc")})
        d = paired(k, restricted, "zero", "ft_panel_pl")
        rows[-1].update({"delta_vs_zero": d["delta"], "n_pairs": d["n"], "positive": d["positive"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "restricted_k.csv"), index=False)

    # ---- 3. AUPRC for the primary budgets ------------------------------
    rows = []
    for k in [25, 50, 200]:
        g = cross[cross.k == k]
        row = {"k": k}
        for m in ["zero", "ft_panel", "ft_panel_pl"]:
            row[m] = hospital_macro(g[g.method == m], "auprc")
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "adaptation_auprc.csv"), index=False)

    # ---- 4. clinical operating characteristics -------------------------
    th = pd.read_csv(os.path.join(ROOT, "results", "pilots", "threshold_analysis_nopl.csv"))
    th = th[th.site.isin(HOSP)].copy()
    th["vme"] = 1.0 - th["youden_sens"]      # resistant called susceptible
    th["me"] = 1.0 - th["youden_spec"]       # susceptible called resistant
    th["vme05"] = 1.0 - th["fixed05_sens"]
    th["me05"] = 1.0 - th["fixed05_spec"]
    per_cell = (th.groupby(["k", "method", "site", "task"], as_index=False)
                .agg(sens=("youden_sens", "mean"), spec=("youden_spec", "mean"),
                     ppv=("youden_ppv", "mean"), vme=("vme", "mean"), me=("me", "mean"),
                     sens05=("fixed05_sens", "mean"), spec05=("fixed05_spec", "mean"),
                     ppv05=("fixed05_ppv", "mean"),
                     vme05=("vme05", "mean"), me05=("me05", "mean")))
    rows = []
    for (k, m), g in per_cell.groupby(["k", "method"]):
        per_site = g.groupby(["site", "task"]).mean(numeric_only=True).groupby("site").mean()
        rows.append({"k": k, "method": m, **per_site.mean().to_dict()})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "clinical_metrics.csv"), index=False)
    per_cell.groupby(["k", "method", "task"]).mean(numeric_only=True).reset_index().to_csv(
        os.path.join(OUT, "clinical_metrics_by_task.csv"), index=False)

    # ---- 4b. descriptive 90%-sensitivity operating point (test cohort) --
    # Thresholds are set on the test isolates purely to report the achievable
    # specificity/NPV at fixed sensitivity (an optimistic, descriptive point).
    # Adaptation-isolate thresholds are not used: those isolates trained the
    # model, so their probabilities are upward-biased and do not transfer.
    pred_path = os.path.join(ROOT, "results", "pilots", "threshold_analysis_nopl_preds.csv")
    if os.path.exists(pred_path):
        pr = pd.read_csv(pred_path)
        pr = pr[pr.site.isin(HOSP)]

        def op_at(y, p, target):
            pos = p[y == 1]
            thr = float(np.quantile(pos, 1 - target)) if len(pos) else 0.5
            pred = (p >= thr).astype(int)
            tp = int(((pred == 1) & (y == 1)).sum())
            fp = int(((pred == 1) & (y == 0)).sum())
            tn = int(((pred == 0) & (y == 0)).sum())
            fn = int(((pred == 0) & (y == 1)).sum())
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
            return {"thr": thr, "sens": sens, "spec": spec, "ppv": tp / max(tp + fp, 1),
                    "npv": tn / max(tn + fn, 1), "vme": 1 - sens, "me": 1 - spec}

        rows = []
        for (t, s, se, k, m), g in pr.groupby(["task", "site", "seed", "k", "method"]):
            y = g.y_true.values
            if len(np.unique(y)) < 2:
                continue
            r = op_at(y, g["p"].values, 0.90)
            r.update(task=t, site=s, seed=se, k=k, method=m)
            rows.append(r)
        op = pd.DataFrame(rows)
        per = op.groupby(["k", "method", "site", "task"], as_index=False).mean(numeric_only=True)
        out_rows = []
        for (k, m), g in per.groupby(["k", "method"]):
            ps = g.groupby(["site", "task"]).mean(numeric_only=True).groupby("site").mean()
            out_rows.append({"k": int(k), "method": m, **ps.mean().to_dict()})
        pd.DataFrame(out_rows).to_csv(os.path.join(OUT, "clinical_sens90.csv"), index=False)

    # ---- 5. same-split mechanism controls ------------------------------
    mech_path = os.path.join(ROOT, "results", "pilots", "mechanism_same_split.csv")
    if os.path.exists(mech_path):
        mech = pd.read_csv(mech_path)
        ft = main_df[(main_df.method == "ft_panel")][["k", "task", "site", "seed", "method", "auroc"]]
        ft2 = main_df[(main_df.method == "ft_panel_pl")][["k", "task", "site", "seed", "method", "auroc"]]
        mech = mech.rename(columns={"auroc": "auroc"})
        comb = pd.concat([mech[["k", "task", "site", "seed", "method", "auroc"]], ft, ft2],
                         ignore_index=True)
        rows = []
        for k in [50, 200]:
            for m in ["frozen_xgb", "gate", "gate_head"]:
                r = paired(k, comb, "zero", m)
                r2 = paired(k, comb, "ft_panel", m)
                rows.append({"k": k, "control": m, "vs_zero": r["delta"],
                             "vs_zero_ci_low": r["ci_low"], "vs_zero_ci_high": r["ci_high"],
                             "vs_zero_positive": r["positive"], "vs_zero_p": r["p_wilcoxon"],
                             "vs_full_ft": r2["delta"], "vs_full_ft_ci_low": r2["ci_low"],
                             "vs_full_ft_ci_high": r2["ci_high"], "n": r["n"]})
            rows.append({"k": k, "control": "full_ft", "vs_zero": paired(k, comb, "zero", "ft_panel")["delta"],
                         "vs_full_ft": 0.0})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "mechanism_same_split.csv"), index=False)

    # ---- 6. reverse-direction transfer (D2018 -> A/B/C) ----------------
    rev_path = os.path.join(ROOT, "results", "pilots", "hours_reverse_d2018.csv")
    if os.path.exists(rev_path):
        rev = pd.read_csv(rev_path)
        rows = []
        for k in [50, 200]:
            r = paired(k, rev, "zero", "ft_panel", sites=["A2018", "B2018", "C2018"])
            for m in ["zero", "ft_panel", "ft_panel_pl"]:
                d = rev[(rev.k == k) & (rev.method == m)]
                row = {"k": k, "method": m,
                       "macro_auroc": float(d.groupby(["site", "task"]).auroc.mean()
                                            .groupby("site").mean().mean())}
                if m == "ft_panel":
                    row.update({"delta_vs_zero": r["delta"], "n_pairs": r["n"],
                                "positive": r["positive"], "p_wilcoxon": r["p_wilcoxon"]})
                rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "reverse_transfer.csv"), index=False)

    # ---- 6b. cluster-sampled validation robustness ---------------------
    cs_path = os.path.join(ROOT, "results", "pilots", "hours_clustersample.csv")
    if os.path.exists(cs_path):
        cs = pd.read_csv(cs_path)
        z = main_df[main_df.method == "zero"][["k", "task", "site", "seed", "method", "auroc"]]
        comb = pd.concat([z, cs[["k", "task", "site", "seed", "method", "auroc"]]], ignore_index=True)
        rows = []
        for k in [50, 200]:
            r = paired(k, comb, "zero", "ft_panel")
            rows.append({"k": k, "delta_vs_zero": r["delta"], "ci_low": r["ci_low"],
                         "ci_high": r["ci_high"], "positive": r["positive"],
                         "n": r["n"], "p_wilcoxon": r["p_wilcoxon"]})
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "clustersample.csv"), index=False)

    # ---- 7. multi-year source pool -------------------------------------
    my = pd.read_csv(os.path.join(ROOT, "results", "pilots", "multiyear.csv"))
    my = my.groupby(["train_pool", "site", "task"], as_index=False).overall_auroc.mean()
    rows = []
    for pool, g in my.groupby("train_pool"):
        rows.append({"train_pool": pool,
                     "external_macro_auroc": hospital_macro(g, "overall_auroc"),
                     "A2018": float(g[g.site == "A2018"].overall_auroc.mean())})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "multiyear_macro.csv"), index=False)

    # ---- 7. ZeroShotAMR raw-spectra macro row --------------------------
    raw = pd.read_csv(os.path.join(ROOT, "results", "official_zsamr", "raw_e20_per_task_metrics.csv"))
    raw = raw.rename(columns={"test_site": "site"})
    rows = []
    for site in ["A2017"] + HOSP:
        g = raw[raw.site == site]
        rows.append({"site": site, "auroc": float(g.auroc.mean()), "auprc": float(g.auprc.mean())})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "zsamr_raw_macro.csv"), index=False)

    print("wrote revision analyses to", OUT)
    for f in ["ablation_table.csv", "restricted_k.csv", "adaptation_auprc.csv",
              "clinical_metrics.csv", "mechanism_same_split.csv", "multiyear_macro.csv",
              "zsamr_raw_macro.csv"]:
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            print("\n==", f)
            print(pd.read_csv(p).round(4).to_string(index=False))


if __name__ == "__main__":
    main()