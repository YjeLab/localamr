"""Build experiment folders in the exact format expected by official ZeroShotAMR.

For each experiment we write:
  combined_long_table.csv  (species, sample_id, drug, response, dataset='any')
  mae_matrix.npy           (rows sorted by sample_id)
  data_splits.csv          (sample_id, Set)

Experiments:
  A2017_in_domain          official A2017 train/validation/test split
  A2017_to_{A2018,B2018,C2018,D2018}  A2017 train+validation -> target test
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

OUT = os.path.join(ROOT, "results", "official_zsamr", "experiments")


def mae_of(year: str) -> np.ndarray:
    folder = os.path.join(ROOT, "data", "raw_driams", year)
    name = next(f for f in os.listdir(folder) if f.startswith("maskedAE"))
    return np.load(os.path.join(folder, name))


def write_experiment(name: str, table: pd.DataFrame, mae: np.ndarray, splits: pd.DataFrame) -> None:
    folder = os.path.join(OUT, name)
    os.makedirs(folder, exist_ok=True)
    table = table.copy()
    table["dataset"] = "any"
    table = table[["species", "sample_id", "drug", "response", "dataset"]]
    table.to_csv(os.path.join(folder, "combined_long_table.csv"), index=False)
    np.save(os.path.join(folder, "mae_matrix.npy"), mae.astype(np.float32))
    splits[["sample_id", "Set"]].drop_duplicates().to_csv(os.path.join(folder, "data_splits.csv"), index=False)
    print(f"{name}: rows {len(table)}, samples {len(splits)}, mae {mae.shape}")


def subset_arrays(year: str, sample_ids: set[str]):
    yd = get_year(year)
    table = yd.table[yd.table.sample_id.isin(sample_ids)].copy()
    mae = mae_of(year)
    ids = sorted(table.sample_id.unique())
    rows = [yd.index[s] for s in ids]
    sub_mae = np.asarray(mae[rows], dtype=np.float32)
    return table, sub_mae, ids


def main() -> None:
    year_map = official_year_map()
    os.makedirs(OUT, exist_ok=True)

    # In-domain: official A2017 split, all samples in the archive.
    yd = get_year("A2017")
    mae = mae_of("A2017")
    ids = sorted(yd.table.sample_id.unique())
    assert ids == yd.sample_ids
    splits = pd.read_csv(os.path.join(ROOT, "data", "raw_driams", "A2017", "data_splits.csv"))
    write_experiment("A2017_in_domain", yd.table, np.asarray(mae, dtype=np.float32), splits)

    # Temporal / cross-site: A2017 train+validation -> target all samples.
    src = pd.read_csv(os.path.join(ROOT, "data", "raw_driams", "A2017", "data_splits.csv"))
    src_train_ids = set(src.loc[src.Set.isin(["train", "validation"]), "sample_id"])
    src_table, src_mae, src_ids = subset_arrays("A2017", src_train_ids)
    src_splits = src[src.sample_id.isin(src_train_ids)][["sample_id", "Set"]]

    for target in ["A2018", "B2018", "C2018", "D2018"]:
        tgt = get_year(target)
        tgt_ids = set(tgt.table.loc[tgt.table.sample_id.map(year_map) == target, "sample_id"])
        tgt_table, tgt_mae, _ = subset_arrays(target, tgt_ids)
        overlap = set(src_ids) & tgt_ids
        if overlap:
            raise ValueError(f"{target}: overlapping sample ids {len(overlap)}")

        combined_ids = sorted(set(src_ids) | tgt_ids)
        order = {s: i for i, s in enumerate(combined_ids)}
        mae_all = np.empty((len(combined_ids), src_mae.shape[1]), dtype=np.float32)
        for i, s in enumerate(src_ids):
            mae_all[order[s]] = src_mae[i]
        tgt_ids_sorted = sorted(tgt_ids)
        for i, s in enumerate(tgt_ids_sorted):
            mae_all[order[s]] = tgt_mae[i]

        table_all = pd.concat([src_table, tgt_table], ignore_index=True)
        splits_all = pd.concat([
            src_splits,
            pd.DataFrame({"sample_id": tgt_ids_sorted, "Set": "test"}),
        ], ignore_index=True)
        write_experiment(f"A2017_to_{target}", table_all, mae_all, splits_all)

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump({"experiments": sorted(os.listdir(OUT))}, fh, indent=2)


if __name__ == "__main__":
    main()