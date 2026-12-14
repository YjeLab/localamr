"""DRIAMS data access layer.

Each GigaDB year archive contains that year's train+validation samples plus a
shared 5,432-sample global test set. Spectra rows are sorted by sample_id.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw_driams")
OFFICIAL_CSV = os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv")
YEARS = ["A2015", "A2016", "A2017", "A2018", "B2018", "C2018", "D2018"]

_cache: dict[str, "YearData"] = {}


def official_year_map() -> dict[str, str]:
    df = pd.read_csv(OFFICIAL_CSV, usecols=["sample_id", "dataset_year"])
    return dict(zip(df.sample_id, df.dataset_year))


class YearData:
    def __init__(self, year: str):
        self.year = year
        folder = os.path.join(RAW_DIR, year)
        self.raw = np.load(os.path.join(folder, "rawSpectra_data.npy"), mmap_mode="r")
        self.table = pd.read_csv(os.path.join(folder, "combined_long_table.csv"))
        self.sample_ids = sorted(self.table.sample_id.unique())
        if len(self.sample_ids) != self.raw.shape[0]:
            raise ValueError(f"{year}: {len(self.sample_ids)} ids vs {self.raw.shape[0]} rows")
        self.index = {sid: i for i, sid in enumerate(self.sample_ids)}

    def task_arrays(
        self,
        species: str,
        drug: str,
        year_map: dict[str, str],
        restrict_to_year: bool = True,
        feature: str = "raw",
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        sub = self.table[(self.table.species == species) & (self.table.drug == drug)]
        if restrict_to_year:
            sub = sub[sub.sample_id.map(year_map) == self.year]
        rows = np.fromiter((self.index[s] for s in sub.sample_id), dtype=np.int64, count=len(sub))
        if feature != "raw":
            raise ValueError(
                "The archived MAE embeddings are trained separately within each year "
                "and are not cross-year comparable; use rawSpectra_data.npy for the "
                "controlled analyses here or pass explicitly validated embeddings."
            )
        X = np.asarray(self.raw[rows], dtype=np.float32)
        y = sub.response.to_numpy(dtype=np.int8)
        return X, y, sub.reset_index(drop=True)


def get_year(year: str) -> YearData:
    if year not in _cache:
        _cache[year] = YearData(year)
    return _cache[year]