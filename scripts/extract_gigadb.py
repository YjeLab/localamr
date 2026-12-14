"""Extract DRIAMS year archives and verify arrays against the official split table.

Each GigaDB year zip contains rawSpectra_data.npy [N,6000], a MAE embedding
[N,512], combined_long_table.csv and data_splits.csv. The internal top-level
folder can be mislabeled (B2018.zip contains B2017/), so the output folder is
named after the zip, not the inner folder.
"""
from __future__ import annotations

import csv
import json
import os
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw_gigadb")
OUT = os.path.join(ROOT, "data", "raw_driams")
SPLIT = os.path.join(ROOT, "data", "metadata", "DRIAMS_5folds_trainTestVal.csv")
YEARS = ["A2015", "A2016", "A2017", "A2018", "B2018", "C2018", "D2018"]


def official_samples() -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    with open(SPLIT, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            sets.setdefault(row["dataset_year"], set()).add(row["sample_id"])
    return sets


def extract(zip_path: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith("/"):
                continue
            inner = name.split("/", 1)[1] if "/" in name else name
            if not inner:
                continue
            target = os.path.realpath(os.path.join(dest, inner))
            assert target.startswith(os.path.realpath(dest) + os.sep), name
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    dst.write(block)


def read_samples(path: str, set_col: str | None = None) -> tuple[set[str], dict[str, int]]:
    samples: set[str] = set()
    sets: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            samples.add(row["sample_id"])
            if set_col and set_col in row:
                sets[row[set_col]] = sets.get(row[set_col], 0) + 1
    return samples, sets


def main() -> None:
    official = official_samples()
    report = []
    manifest = {}
    for year in YEARS:
        zip_path = os.path.join(RAW, f"{year}.zip")
        dest = os.path.join(OUT, year)
        extract(zip_path, dest)
        raw = np.load(os.path.join(dest, "rawSpectra_data.npy"), mmap_mode="r")
        mae_path = [f for f in os.listdir(dest) if f.startswith("maskedAE")]
        mae = np.load(os.path.join(dest, mae_path[0]), mmap_mode="r")
        samples, set_counts = read_samples(os.path.join(dest, "data_splits.csv"), "Set")
        comb_samples, _ = read_samples(os.path.join(dest, "combined_long_table.csv"))
        ref = official.get(year, set())
        row = {
            "year": year,
            "raw_shape": list(raw.shape),
            "raw_dtype": str(raw.dtype),
            "mae_shape": list(mae.shape),
            "mae_dtype": str(mae.dtype),
            "split_samples": len(samples),
            "table_samples": len(comb_samples),
            "official_samples": len(ref),
            "split_vs_official_common": len(samples & ref),
            "split_vs_official_jaccard": round(len(samples & ref) / len(samples | ref), 4) if samples | ref else 0,
            "table_vs_official_common": len(comb_samples & ref),
            "set_counts": set_counts,
        }
        report.append(row)
        manifest[year] = row
        print(year, row)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "data_integrity.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    lines = ["# DRIAMS 数据完整性校验", "",
             "| 年份 | raw 形状 | MAE 形状 | 切分样本 | 标签表样本 | 官方样本 | 交集 | Jaccard | Set 分布 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in report:
        lines.append(f"| {r['year']} | {r['raw_shape']} | {r['mae_shape']} | {r['split_samples']} | "
                     f"{r['table_samples']} | {r['official_samples']} | {r['split_vs_official_common']} | "
                     f"{r['split_vs_official_jaccard']} | {r['set_counts']} |")
    with open(os.path.join(ROOT, "results", "data_integrity.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote results/data_integrity.md")


if __name__ == "__main__":
    main()