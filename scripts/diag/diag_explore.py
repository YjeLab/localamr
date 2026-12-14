"""Diagnostic 0: per-task per-site sample counts, resistance priors, species sizes.

Cheap pandas-only scan. Output: results/diag/priors.csv + explore_summary.md
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from utils.data import get_year, official_year_map, YEARS
from utils.tasks import ALL_TASKS, SHORT

OUT = os.path.join(ROOT, "results", "diag")
os.makedirs(OUT, exist_ok=True)

SITES = ["A2015", "A2016", "A2017", "A2018", "B2018", "C2018", "D2018"]


def main():
    year_map = official_year_map()
    rows = []
    species_counts = {}
    for species, drug in ALL_TASKS:
        tag = SHORT[(species, drug)]
        for site in SITES:
            try:
                X, y, _ = get_year(site).task_arrays(species, drug, year_map, restrict_to_year=True)
            except Exception as e:
                print(f"{tag} {site}: error {e}", flush=True)
                continue
            if len(y) == 0:
                continue
            rows.append({
                "task": tag, "species": species, "drug": drug, "site": site,
                "n": len(y), "n_pos": int(y.sum()), "prior": float(y.mean()),
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "priors.csv"), index=False)

    # species sizes across all site-years (unlabeled, for clustering sizing)
    sp_rows = []
    species_set = sorted({s for s, _ in ALL_TASKS})
    for species in species_set:
        total = 0
        for year in YEARS:
            yd = get_year(year)
            sub = yd.table[yd.table.species == species][["sample_id"]].drop_duplicates()
            sub = sub[sub.sample_id.map(year_map) == year]
            sp_rows.append({"species": species, "site": year, "n_samples": len(sub)})
            total += len(sub)
        sp_rows.append({"species": species, "site": "TOTAL", "n_samples": total})
    sp = pd.DataFrame(sp_rows)
    sp.to_csv(os.path.join(OUT, "species_sizes.csv"), index=False)

    # pivot prior table for the summary
    lines = ["# Diagnostic 0: priors and counts\n"]
    lines.append("## Resistance prior (fraction resistant) per task x site\n")
    piv = df.pivot_table(index="task", columns="site", values="prior")
    lines.append(piv.round(3).to_markdown())
    lines.append("\n## Sample count per task x site\n")
    piv2 = df.pivot_table(index="task", columns="site", values="n")
    lines.append(piv2.fillna(0).astype(int).to_markdown())
    lines.append("\n## Species sample counts (all spectra, unlabeled)\n")
    lines.append(sp.pivot_table(index="species", columns="site", values="n_samples").fillna(0).astype(int).to_markdown())

    # prior shift magnitude A2017 vs externals
    lines.append("\n## Prior shift: |prior(site) - prior(A2017)|\n")
    p = df.pivot_table(index="task", columns="site", values="prior")
    for site in ["A2018", "B2018", "C2018", "D2018"]:
        if site in p.columns:
            d = (p[site] - p["A2017"]).abs()
            lines.append(f"- mean abs prior shift {site}: {d.mean():.3f} (max {d.max():.3f})")

    txt = "\n".join(lines)
    with open(os.path.join(OUT, "explore_summary.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt[:3000], flush=True)
    print("explore done", flush=True)


if __name__ == "__main__":
    main()
