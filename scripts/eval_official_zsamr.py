"""Evaluate official ZeroShotAMR test predictions on our nine tasks."""
from __future__ import annotations

import argparse
import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.metrics import compute_metrics
from utils.tasks import ALL_TASKS, SHORT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results", "official_zsamr", "outputs"))
    ap.add_argument("--experiment", required=True, help="experiment name prefix, e.g. resmlp_A2017_e20")
    ap.add_argument("--year", default=None, help="optional dataset_year filter, e.g. A2017")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pattern = os.path.join(args.results_root, "official", f"{args.experiment}_DRIAMS-any_specific_results", "test_set_seed0.csv")
    paths = glob.glob(pattern)
    if not paths:
        raise SystemExit(f"no predictions found: {pattern}")
    df = pd.read_csv(paths[0])
    if args.year:
        off = pd.read_csv(os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv"),
                          usecols=["sample_id", "dataset_year"])
        year_map = dict(zip(off.sample_id, off.dataset_year))
        df = df[df.sample_id.map(year_map) == args.year]

    rows = []
    for species, drug in ALL_TASKS:
        g = df[(df.species == species) & (df.drug == drug)]
        if len(g) < 20 or g.response.nunique() < 2:
            continue
        m = compute_metrics(g.response.values, g.Predictions.values)
        rows.append({"task": SHORT[(species, drug)], "species": species, "drug": drug,
                     "n": len(g), "n_pos": int(g.response.sum()), **m})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print(f"macro AUROC {out.auroc.mean():.4f} | macro AUPRC {out.auprc.mean():.4f}")
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()