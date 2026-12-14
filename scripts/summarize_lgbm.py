"""Summarize LightGBM baseline results into a manuscript-style table."""
from __future__ import annotations

import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "results", "baselines", "lgbm_results.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "baselines", "lgbm_summary.md"))
    ap.add_argument("--title", default="LightGBM baseline (raw 6000-dim binned spectra)")
    ap.add_argument("--note", default="In-domain = 5-fold CV on DRIAMS-A 2017; external columns are zero-shot test sites.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["task"] = df["task"].astype(str)
    pivot = df.pivot_table(index=["task", "species", "drug"], columns="test_site", values="auroc", aggfunc="first")
    order = ["A2017", "A2018", "B2018", "C2018", "D2018"]
    pivot = pivot[[c for c in order if c in pivot.columns]]
    ext = [c for c in ["A2018", "B2018", "C2018", "D2018"] if c in pivot.columns]
    pivot["external_mean"] = pivot[ext].mean(axis=1, skipna=True)
    pivot["delta_vs_A2017"] = pivot["A2017"] - pivot["external_mean"]

    lines = [f"# {args.title}", "", args.note, ""]
    header = "| Task | In-domain (A2017) | " + " | ".join(ext) + " | External mean | Δ |"
    lines += [header, "|---|" + "---|" * (len(ext) + 3)]
    for (task, sp, drug), row in pivot.iterrows():
        cells = [f"{row[c]:.3f}" if pd.notna(row[c]) else "-" for c in ext]
        lines.append(f"| {task} | {row['A2017']:.3f} | " + " | ".join(cells) +
                     f" | {row['external_mean']:.3f} | {row['delta_vs_A2017']:+.3f} |")

    macro = pivot[["A2017"] + ext + ["external_mean"]].mean()
    lines += ["", f"**Macro mean** — in-domain {macro['A2017']:.3f}, " +
              ", ".join(f"{c} {macro[c]:.3f}" for c in ext) +
              f", external mean {macro['external_mean']:.3f}.", ""]

    if "auprc" in df.columns:
        piv2 = df.pivot_table(index="task", columns="test_site", values="auprc", aggfunc="first")
        lines += ["## AUPRC", "", "| Task | " + " | ".join([c for c in order if c in piv2.columns]) + " |",
                  "|---|" + "---|" * len([c for c in order if c in piv2.columns])]
        for task, row in piv2.iterrows():
            cells = [f"{row[c]:.3f}" if pd.notna(row.get(c)) else "-" for c in order if c in piv2.columns]
            lines.append(f"| {task} | " + " | ".join(cells) + " |")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()