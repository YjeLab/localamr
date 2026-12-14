"""Merge all baseline result files into one comparison table."""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "baselines")
MODELS = [
    ("LightGBM", "lgbm_results.csv"),
    ("MLP (per-task)", "mlp_results.csv"),
    ("ResMLP (per-task, w=128)", "resmlp_w128_results.csv"),
    ("MT-MLP (internal baseline)", "mtmlp_results.csv"),
    ("ZeroShotAMR ResMLP (official)", "official_resmlp_results.csv"),
]
YEARS = {
    "LightGBM": "2017",
    "MLP (per-task)": "-",
    "ResMLP (per-task, w=128)": "2021 (arch)",
    "MT-MLP (internal baseline)": "2026 (internal)",
    "ZeroShotAMR ResMLP (official)": "2026",
}
SITES = ["A2017", "A2018", "B2018", "C2018", "D2018"]


def summarize(path: str) -> pd.Series:
    df = pd.read_csv(path)
    p = df.pivot_table(index="task", columns="test_site", values="auroc", aggfunc="first")
    out = {s: p[s].mean() if s in p else float("nan") for s in SITES}
    out["external_mean"] = pd.Series([out[s] for s in SITES[1:]]).mean()
    return pd.Series(out)


def main() -> None:
    rows = {}
    for name, fname in MODELS:
        path = os.path.join(BASE, fname)
        if os.path.exists(path):
            rows[name] = summarize(path)
    table = pd.DataFrame(rows).T[SITES + ["external_mean"]]

    lines = ["# Baseline comparison (macro AUROC over 9 tasks)", "",
             "One row per distinct method. Width ablations are reported separately in `resmlp_w128_summary.md` / `resmlp_summary.md`.", "",
             "| Method | Year | " + " | ".join(SITES + ["External mean"]) + " |",
             "|---|---|" + "---|" * (len(SITES) + 1)]
    for name, row in table.iterrows():
        cells = [f"{row[s]:.3f}" if pd.notna(row[s]) else "-" for s in SITES + ["external_mean"]]
        lines.append(f"| {name} | {YEARS.get(name, '-')} | " + " | ".join(cells) + " |")

    lines += ["", "*ZeroShotAMR's A2017 column is its official 10% test split (n≈200/task); the other rows use 5-fold CV on A2017. External columns use all target-domain samples.*"]

    da_path = os.path.join(BASE, "da_results.csv")
    if os.path.exists(da_path):
        da = pd.read_csv(da_path)
        lines += ["", "## Domain adaptation", "", "| Method | Year | " + " | ".join(SITES[1:]) + " | Mean |",
                  "|---|---|" + "---|" * (len(SITES[1:]) + 1)]
        for method, g in da.groupby("method"):
            p = g.pivot_table(index="task", columns="test_site", values="auroc", aggfunc="first")
            cells = [f"{p[s].mean():.3f}" if s in p else "-" for s in SITES[1:]]
            means = [p[s].mean() for s in SITES[1:] if s in p]
            lines.append(f"| {method.upper()} | 2016 | " + " | ".join(cells) + f" | {sum(means)/len(means):.3f} |")

    out = os.path.join(BASE, "comparison.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()