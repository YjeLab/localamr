"""Audit row-order and cross-year usability of the distributed MAE matrices.

The GigaDB year archives contain both raw binned spectra and 512-dimensional
MAE matrices.  This audit separates two distinct questions:

1. Are rows within each archive ordered by sorted sample_id?
2. Are the MAE latent spaces comparable across hospital-years?

Species nearest-centroid classification is used as a simple functional probe.
Raw spectra provide a positive control: species identity is highly recoverable
within and across years.  If sorted-ID row alignment is correct, the same probe
should work within year for MAE.  If MAE latents are cross-year comparable,
a centroid classifier trained on A2017 should transfer to other years.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from utils.data import official_year_map

CORE = {"Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"}
OUT = os.path.join(ROOT, "results", "diag")
os.makedirs(OUT, exist_ok=True)


def load_table(year: str):
    folder = os.path.join(ROOT, "data", "raw_driams", year)
    table = pd.read_csv(os.path.join(folder, "combined_long_table.csv"), usecols=["sample_id", "species"])
    labelmap = table.groupby("sample_id").species.agg(lambda x: x.mode().iloc[0]).to_dict()
    ids = np.array(sorted(table.sample_id.unique()))
    return folder, ids, labelmap


def load_matrix(year: str, kind: str, mmap: bool = True):
    folder, _, _ = load_table(year)
    if kind == "raw":
        arr = np.load(os.path.join(folder, "rawSpectra_data.npy"), mmap_mode="r" if mmap else None)
    else:
        name = next(f for f in os.listdir(folder) if f.startswith("maskedAE"))
        arr = np.load(os.path.join(folder, name), mmap_mode="r" if mmap else None)
    return arr


def nearest_centroid_accuracy(X: np.ndarray, labels: np.ndarray, seed: int = 0):
    train, test = train_test_split(np.arange(len(labels)), test_size=0.3, random_state=seed, stratify=labels)
    Xn = normalize(X.astype(np.float32), copy=True)
    classes = sorted(set(labels[train]))
    centroids = np.asarray([Xn[train][labels[train] == c].mean(0) for c in classes])
    pred = np.array(classes)[(Xn[test] @ centroids.T).argmax(1)]
    return {
        "accuracy": float(accuracy_score(labels[test], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels[test], pred)),
        "majority_fraction": float(pd.Series(labels).value_counts(normalize=True).max()),
        "n": int(len(labels)),
    }


def row_order_rows(year: str):
    folder, ids, labelmap = load_table(year)
    split = pd.read_csv(os.path.join(folder, "data_splits.csv"))
    orders = {
        "sorted_sample_id": ids,
        "train_val_test_sorted_within": np.array([
            s for st in ["train", "validation", "test"] for s in sorted(split.loc[split.Set == st, "sample_id"].unique())
        ]),
    }
    rows = []
    for order_name, order_ids in orders.items():
        if len(order_ids) != len(ids):
            continue
        candidate_labels = np.array([labelmap.get(s) for s in order_ids], dtype=object)
        candidate_core = np.array([x in CORE for x in candidate_labels])
        for kind in ["raw", "mae"]:
            arr = load_matrix(year, kind)
            # Interpret physical row i as candidate id i.  High accuracy is only
            # possible when that candidate ordering matches the actual matrix rows.
            X = np.asarray(arr[candidate_core])
            X = np.log1p(X) if kind == "raw" else X
            labels = candidate_labels[candidate_core]
            m = nearest_centroid_accuracy(X.astype(np.float32), labels)
            rows.append({"year": year, "probe": "within_year_row_order", "order": order_name, "matrix": kind, **m})
    return rows


def load_correct_core(year: str, kind: str):
    year_map = official_year_map()
    _, ids, labelmap = load_table(year)
    correct = np.array([year_map.get(s) == year and labelmap.get(s) in CORE for s in ids])
    arr = np.asarray(load_matrix(year, kind)[correct])
    if kind == "raw":
        arr = np.log1p(arr)
    X = normalize(arr.astype(np.float32), copy=True)
    labels = np.array([labelmap[s] for s in ids[correct]])
    return X, labels


def centroids(X, labels):
    classes = sorted(set(labels))
    return classes, np.asarray([X[labels == c].mean(0) for c in classes])


def cross_year_rows(source="A2017", targets=("A2018", "B2018", "C2018", "D2018")):
    rows = []
    for target in targets:
        for kind in ["raw", "mae"]:
            Xs, ys = load_correct_core(source, kind)
            Xt, yt = load_correct_core(target, kind)
            classes, cs = centroids(Xs, ys)
            pred = np.array(classes)[(Xt @ cs.T).argmax(1)]
            rows.append({
                "probe": "cross_year_species_centroid",
                "source": source,
                "target": target,
                "matrix": kind,
                "accuracy": float(accuracy_score(yt, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(yt, pred)),
                "majority_fraction": float(pd.Series(yt).value_counts(normalize=True).max()),
                "n": int(len(yt)),
            })
    return rows


def main():
    rows = []
    for year in ["B2018", "A2017"]:
        rows.extend(row_order_rows(year))
    rows.extend(cross_year_rows())
    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT, "mae_alignment_audit.csv")
    df.to_csv(out_csv, index=False)

    lines = [
        "# MAE alignment audit", "",
        "Nearest-centroid species classification probes whether distributed matrices are row-aligned and whether latent spaces transfer across years.", "",
        df.round(3).to_markdown(index=False), "",
        "Interpretation: high within-year MAE accuracy under sorted_sample_id supports sorted row alignment. Low cross-year MAE transfer despite high raw-spectra transfer indicates that the distributed per-year MAE latent spaces are not directly comparable across hospital-years.",
    ]
    with open(os.path.join(OUT, "mae_alignment_audit.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(df.round(3).to_string(index=False), flush=True)
    print("wrote", out_csv, flush=True)


if __name__ == "__main__":
    main()
