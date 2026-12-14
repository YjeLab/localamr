"""Build the species x drug x site/year label-coverage matrix.

Input is the official split table shipped with the GigaDB archive
(FigureReproduction/DRIAMS_5folds_trainTestVal.csv), which carries the
year/site/workstation fields that the combined long table lacks.

Outputs:
  results/label_coverage.csv    long format, one row per task x dataset_year
  results/label_coverage.md     human-readable matrices and flags
"""
from __future__ import annotations

import argparse
import collections
import csv
import os

SITES = ["A2015", "A2016", "A2017", "A2018", "B2018", "C2018", "D2018"]
TARGET_SPECIES = ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]

# Planned tasks from the launch guide. Pip-Tazo is kept to expose that it is absent.
PLANNED_TASKS = [
    ("Escherichia coli", "Ciprofloxacin"),
    ("Escherichia coli", "Ceftriaxone"),
    ("Escherichia coli", "Cefepime"),
    ("Escherichia coli", "Piperacillin-Tazobactam"),
    ("Klebsiella pneumoniae", "Ciprofloxacin"),
    ("Klebsiella pneumoniae", "Ceftriaxone"),
    ("Klebsiella pneumoniae", "Meropenem"),
    ("Staphylococcus aureus", "Oxacillin"),
]

# Fallback candidates if a planned task is too sparse or missing.
CANDIDATE_TASKS = [
    ("Escherichia coli", "Ampicillin"),
    ("Escherichia coli", "Gentamicin"),
    ("Escherichia coli", "Cotrimoxazole"),
    ("Klebsiella pneumoniae", "Imipenem"),
    ("Klebsiella pneumoniae", "Ertapenem"),
    ("Klebsiella pneumoniae", "Gentamicin"),
]

DRUG_ALIASES = {
    "piperacillin-tazobactam": "Piperacillin-Tazobactam",
    "piperacillin/tazobactam": "Piperacillin-Tazobactam",
    "piperacillin tazobactam": "Piperacillin-Tazobactam",
    "cotrimoxazol": "Cotrimoxazole",
}


def canon_drug(name: str) -> str:
    key = " ".join(name.strip().lower().split())
    return DRUG_ALIASES.get(key, name.strip())


def load_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def aggregate(rows: list[dict], tasks: list[tuple[str, str]]) -> dict:
    stats = collections.defaultdict(lambda: {"rows": 0, "samples": set(), "pos": 0, "neg": 0})
    wanted = set(tasks)
    for row in rows:
        key = (row["species"], canon_drug(row["drug"]))
        if key not in wanted:
            continue
        ds_year = row.get("dataset_year") or ""
        cell = stats[(key[0], key[1], ds_year)]
        cell["rows"] += 1
        cell["samples"].add(row["sample_id"])
        if row["response"] == "1":
            cell["pos"] += 1
        elif row["response"] == "0":
            cell["neg"] += 1
    return stats


def cell_text(stats: dict, sp: str, drug: str, site: str) -> str:
    cell = stats.get((sp, drug, site))
    if not cell:
        return "-"
    n = len(cell["samples"])
    total = cell["pos"] + cell["neg"]
    rate = 100.0 * cell["pos"] / total if total else float("nan")
    return f"{n} ({rate:.1f}%)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", default="data/metadata/DRIAMS_5folds_trainTestVal.csv")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    rows = load_rows(args.split_csv)
    all_tasks = PLANNED_TASKS + [t for t in CANDIDATE_TASKS if t not in PLANNED_TASKS]
    stats = aggregate(rows, all_tasks)
    os.makedirs(args.out_dir, exist_ok=True)

    # Long CSV
    long_path = os.path.join(args.out_dir, "label_coverage.csv")
    with open(long_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["species", "drug", "dataset_year", "n_rows", "n_samples", "n_pos", "n_neg", "pos_rate"])
        for (sp, drug, site), cell in sorted(stats.items()):
            total = cell["pos"] + cell["neg"]
            w.writerow([sp, drug, site, cell["rows"], len(cell["samples"]), cell["pos"], cell["neg"],
                        f"{cell['pos'] / total:.4f}" if total else ""])

    # Markdown
    lines = ["# DRIAMS label coverage", "",
             "Cell = unique samples (resistance rate). `-` means the task has no rows for that site/year.", ""]
    for title, tasks in [("Planned 8 tasks", PLANNED_TASKS), ("Candidate replacements", CANDIDATE_TASKS)]:
        lines += [f"## {title}", "", "| Species | Drug | " + " | ".join(SITES) + " |",
                  "|---|---|" + "---|" * len(SITES)]
        for sp, drug in tasks:
            cells = [cell_text(stats, sp, drug, site) for site in SITES]
            lines.append(f"| {sp} | {drug} | " + " | ".join(cells) + " |")
        lines.append("")

    # Four-site core intersection (train A2017; test A2018/B/C/D)
    core = ["A2017", "A2018", "B2018", "C2018", "D2018"]
    lines += ["## Core temporal/site matrix (unique samples)", "",
              "| Species | Drug | " + " | ".join(core) + " | all>=50? |",
              "|---|---|" + "---|" * len(core) + "---|"]
    for sp, drug in PLANNED_TASKS:
        counts = []
        ok = True
        for site in core:
            cell = stats.get((sp, drug, site))
            n = len(cell["samples"]) if cell else 0
            counts.append(str(n) if cell else "-")
            if n < 50:
                ok = False
        lines.append(f"| {sp} | {drug} | " + " | ".join(counts) + f" | {'yes' if ok else 'NO'} |")
    lines.append("")

    # Workstation distribution for A years
    ws = collections.defaultdict(collections.Counter)
    for row in rows:
        if not row["dataset_year"].startswith("A") or not row.get("workstation"):
            continue
        key = (row["species"], canon_drug(row["drug"]))
        if key in set(all_tasks):
            ws[key][row["workstation"]] += 1
    lines += ["## Workstation distribution (DRIAMS-A, all years)", ""]
    for sp, drug in PLANNED_TASKS:
        dist = ws.get((sp, drug))
        if dist:
            top = ", ".join(f"{k}:{v}" for k, v in dist.most_common())
            lines.append(f"- **{sp} / {drug}**: {top}")
        else:
            lines.append(f"- **{sp} / {drug}**: no rows")
    lines.append("")

    md_path = os.path.join(args.out_dir, "label_coverage.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {long_path}\nwrote {md_path}")
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()