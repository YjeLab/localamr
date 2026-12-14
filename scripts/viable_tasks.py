"""Rank species x drug tasks by cross-site / cross-year viability.

A task is viable when it has enough unique samples and a non-degenerate
resistance rate at every core site (A2017, A2018, B2018, C2018).
D2018 is reported separately because several drugs are absent or extreme there.
"""
from __future__ import annotations

import collections
import csv

SPLIT_CSV = "data/metadata/DRIAMS_5folds_trainTestVal.csv"
CORE = ["A2017", "A2018", "B2018", "C2018"]
TARGET = ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]
MIN_N = 100
MIN_RATE, MAX_RATE = 0.05, 0.95


def main() -> None:
    cells: dict[tuple[str, str, str], dict] = collections.defaultdict(
        lambda: {"samples": set(), "pos": 0, "neg": 0})
    with open(SPLIT_CSV, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            cell = cells[(row["species"], row["drug"], row["dataset_year"])]
            cell["samples"].add(row["sample_id"])
            if row["response"] == "1":
                cell["pos"] += 1
            elif row["response"] == "0":
                cell["neg"] += 1

    tasks: dict[tuple[str, str], dict] = collections.defaultdict(dict)
    for (sp, drug, site), cell in cells.items():
        n = len(cell["samples"])
        total = cell["pos"] + cell["neg"]
        tasks[(sp, drug)][site] = (n, cell["pos"] / total if total else float("nan"))

    rows = []
    for (sp, drug), per_site in tasks.items():
        core = [per_site.get(s) for s in CORE]
        if not all(core):
            continue
        n_min = min(c[0] for c in core)
        rates = [c[1] for c in core]
        d = per_site.get("D2018")
        # temporal pair must also be healthy
        rows.append({
            "species": sp,
            "drug": drug,
            "n_min_core": n_min,
            "rate_min": min(rates),
            "rate_max": max(rates),
            "rate_spread": max(rates) - min(rates),
            "core_detail": " ".join(f"{s}:{n}/{r:.2f}" for s, (n, r) in zip(CORE, core)),
            "D2018": f"{d[0]}/{d[1]:.2f}" if d else "-",
            "target_species": sp in TARGET,
            "viable": n_min >= MIN_N and min(rates) >= MIN_RATE and max(rates) <= MAX_RATE,
        })

    rows.sort(key=lambda r: (not r["target_species"], not r["viable"], -r["n_min_core"]))
    out = "results/viable_tasks.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {out}  ({len(rows)} tasks with all 4 core sites)\n")
    hdr = f"{'species':24s} {'drug':24s} {'n_min':>5s} {'rate[min,max]':>14s} {'spread':>6s} {'D2018':>12s} viable"
    print(hdr)
    for r in rows:
        if r["target_species"]:
            print(f"{r['species']:24s} {r['drug']:24s} {r['n_min_core']:5d} "
                  f"{r['rate_min']:.2f},{r['rate_max']:.2f}   {r['rate_spread']:6.2f} "
                  f"{r['D2018']:>12s} {r['viable']}")


if __name__ == "__main__":
    main()