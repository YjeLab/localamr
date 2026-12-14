"""Summarize classic, DG and TTA baseline result files."""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "results", "baselines")
SITES = ["A2017", "A2018", "B2018", "C2018", "D2018"]


def summarize(path: str, group: str, out_name: str, title: str) -> None:
    if not os.path.exists(path):
        print(f"skip {path}")
        return
    df = pd.read_csv(path)
    if df["task"].nunique() < 9:
        print(f"skip incomplete {path}: {df['task'].nunique()} tasks")
        return
    p = df.pivot_table(index=[group, "task"], columns="test_site", values="auroc", aggfunc="first")
    macro = p.groupby(level=0).mean()
    cols = [c for c in SITES if c in macro.columns]
    lines = [f"# {title}", "", "| " + group.title() + " | " + " | ".join(cols) + " | External mean |",
             "|---|" + "---|" * (len(cols) + 1)]
    for name, row in macro.iterrows():
        cells = [f"{row[c]:.3f}" if pd.notna(row[c]) else "-" for c in cols]
        vals = [row[c] for c in cols if c != "A2017" and pd.notna(row[c])]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {sum(vals)/len(vals):.3f} |")
    out = os.path.join(BASE, out_name)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    summarize(os.path.join(BASE, "classic_results.csv"), "model", "classic_summary.md",
              "Classic baselines (macro AUROC over 9 tasks)")
    summarize(os.path.join(BASE, "dg_results.csv"), "method", "dg_summary.md",
              "Domain generalization methods (macro AUROC over 9 tasks)")
    summarize(os.path.join(BASE, "tta_results.csv"), "method", "tta_summary.md",
              "Test-time adaptation methods (macro AUROC over 9 tasks)")


if __name__ == "__main__":
    main()