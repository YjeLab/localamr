"""Build raw-spectra experiment folders for official ZeroShotAMR reruns.

These folders parallel results/official_zsamr/experiments but use the aligned
6000-dimensional binned spectra rather than the separately year-trained MAE
matrices.  Unlike the distributed year archives, foreign global-test isolates
are removed here, so every row belongs to the intended hospital-year.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.data import get_year, official_year_map

OUT = os.path.join(ROOT, "results", "official_zsamr", "experiments_raw")


def write_experiment(name: str, table: pd.DataFrame, spectra: np.ndarray, splits: pd.DataFrame) -> None:
    folder = os.path.join(OUT, name)
    os.makedirs(folder, exist_ok=True)
    table = table.copy()
    table["dataset"] = "any"
    table = table[["species", "sample_id", "drug", "response", "dataset"]]
    table.to_csv(os.path.join(folder, "combined_long_table.csv"), index=False)
    np.save(os.path.join(folder, "raw_matrix.npy"), spectra.astype(np.float32))
    splits[["sample_id", "Set"]].drop_duplicates().to_csv(os.path.join(folder, "data_splits.csv"), index=False)
    print(f"{name}: rows {len(table)}, samples {len(splits)}, raw {spectra.shape}", flush=True)


def subset_year(year: str, sample_ids: set[str]):
    yd = get_year(year)
    table = yd.table[yd.table.sample_id.isin(sample_ids)].copy()
    ids = sorted(table.sample_id.unique())
    rows = [yd.index[s] for s in ids]
    spectra = np.asarray(yd.raw[rows], dtype=np.float32)
    return table, spectra, ids


def main() -> None:
    year_map = official_year_map()
    os.makedirs(OUT, exist_ok=True)

    # In-domain: correct A2017 isolates only, using the distributed train/validation/test split.
    yd = get_year("A2017")
    valid_a2017 = set(yd.table.loc[yd.table.sample_id.map(year_map) == "A2017", "sample_id"])
    table, spectra, ids = subset_year("A2017", valid_a2017)
    src_splits_all = pd.read_csv(os.path.join(ROOT, "data", "raw_driams", "A2017", "data_splits.csv"))
    splits = src_splits_all[src_splits_all.sample_id.isin(ids)][["sample_id", "Set"]]
    write_experiment("A2017_in_domain", table, spectra, splits)

    # Temporal/cross-site: correct A2017 train+validation -> all correct target isolates.
    src_train_ids = set(splits.loc[splits.Set.isin(["train", "validation"]), "sample_id"])
    src_table, src_spectra, src_ids = subset_year("A2017", src_train_ids)
    src_splits = splits[splits.sample_id.isin(src_train_ids)][["sample_id", "Set"]]

    for target in ["A2018", "B2018", "C2018", "D2018"]:
        ydt = get_year(target)
        tgt_ids = set(ydt.table.loc[ydt.table.sample_id.map(year_map) == target, "sample_id"])
        tgt_table, tgt_spectra, _ = subset_year(target, tgt_ids)
        overlap = set(src_ids) & tgt_ids
        if overlap:
            raise ValueError(f"{target}: overlapping sample ids {len(overlap)}")

        combined_ids = sorted(set(src_ids) | tgt_ids)
        order = {s: i for i, s in enumerate(combined_ids)}
        spectra_all = np.empty((len(combined_ids), src_spectra.shape[1]), dtype=np.float32)
        for i, s in enumerate(src_ids):
            spectra_all[order[s]] = src_spectra[i]
        for i, s in enumerate(sorted(tgt_ids)):
            spectra_all[order[s]] = tgt_spectra[i]

        table_all = pd.concat([src_table, tgt_table], ignore_index=True)
        splits_all = pd.concat([
            src_splits,
            pd.DataFrame({"sample_id": sorted(tgt_ids), "Set": "test"}),
        ], ignore_index=True)
        write_experiment(f"A2017_to_{target}", table_all, spectra_all, splits_all)

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"experiments": sorted(os.listdir(OUT)), "matrix": "raw_matrix.npy"}, fh, indent=2)


if __name__ == "__main__":
    main()
