"""Build the full baseline landscape table (AUROC + AUPRC)."""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "baselines")
EXTERNAL_SITES = ["B2018", "C2018", "D2018"]


def macro_sites(df: pd.DataFrame, value: str = "auroc") -> pd.Series:
    p = df.pivot_table(index="task", columns="test_site", values=value, aggfunc="first")
    return p.mean(axis=0)


def add_row(rows, family, method, df, in_domain=True):
    a = macro_sites(df, "auroc")
    p = macro_sites(df, "auprc")
    ext = [c for c in EXTERNAL_SITES if c in a.index]
    rows.append({"family": family, "method": method,
                 "A2017": a.get("A2017") if in_domain else None,
                 "external": a[ext].mean(), "external_auprc": p[ext].mean()})


def main() -> None:
    rows = []

    classic = pd.read_csv(os.path.join(BASE, "classic_results.csv"))
    for m in ["lr", "xgb", "cat", "rf", "svc", "et", "knn"]:
        add_row(rows, "classic", m.upper(), classic[classic.model == m])

    add_row(rows, "classic", "LGBM", pd.read_csv(os.path.join(BASE, "lgbm_results.csv")))

    for name, f in [("MLP (h=128)", "mlp_results.csv"), ("ResMLP (w=128)", "resmlp_w128_results.csv"),
                    ("MT-MLP (internal)", "mtmlp_results.csv"), ("ZeroShotAMR ResMLP", "official_resmlp_results.csv")]:
        add_row(rows, "deep", name, pd.read_csv(os.path.join(BASE, f)))

    raw = pd.read_csv(os.path.join(ROOT, "results", "official_zsamr", "raw_e20_per_task_metrics.csv"))
    add_row(rows, "deep", "ZeroShotAMR ResMLP (raw spectra)†", raw)

    da = pd.read_csv(os.path.join(BASE, "da_results.csv"))
    for m in ["coral", "dann"]:
        add_row(rows, "domain adaptation", m.upper(), da[da.method == m], in_domain=False)

    dg = pd.read_csv(os.path.join(BASE, "dg_results.csv"))
    for m in ["erm", "groupdro", "irm", "mixstyle", "swad"]:
        add_row(rows, "domain generalization", m.upper(), dg[dg.method == m], in_domain=False)

    tta = pd.read_csv(os.path.join(BASE, "tta_results.csv"))
    for m in ["tent", "t3a"]:
        add_row(rows, "test-time adaptation", m.upper(), tta[tta.method == m], in_domain=False)

    df = pd.DataFrame(rows).sort_values("external", ascending=False)
    lines = ["# Full baseline landscape (hospital-balanced macro over the 9-task panel)", "",
             "| Family | Method | In-domain A2017 AUROC | External AUROC | External AUPRC |",
             "|---|---|---|---|---|"]
    for r in df.itertuples():
        a = f"{r.A2017:.3f}" if pd.notna(r.A2017) else "—"
        lines.append(f"| {r.family} | {r.method} | {a} | {r.external:.3f} | {r.external_auprc:.3f} |")
    lines += ["", "† Raw-binned-spectra sensitivity rerun of the official ZeroShotAMR ResMLP "
              "(≈2.18×10⁸ parameters, not a parameter-matched control)."]
    out = os.path.join(BASE, "landscape.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()