"""Diagnostic 1: lineage (clone) structure in species spectra.

Per species:
  - pool all spectra across the 7 site-years (dedup shared test set)
  - log1p + L2 normalize, IncrementalPCA to 64 dims (memory-safe, batched)
  - KMeans at fine and coarse granularity
  - cache features + cluster labels to results/diag/clusters_<species>.npz

Analyses:
  - cluster composition per site; Jensen-Shannon divergence between sites
  - cluster-resistance association per task x site (LOO cluster-mean AUROC)

Output: results/diag/clone_report.md, clone_composition_shift.csv,
        clone_resistance_assoc.csv, clusters_*.npz
"""
from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
from sklearn.decomposition import IncrementalPCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score

from utils.data import official_year_map, YEARS
from utils.tasks import ALL_TASKS, SHORT
from dgcommon import (
    DIAG_DIR, species_samples, load_spectra_for, normalize_spectra, task_data,
)

SPECIES_LIST = sorted({s for s, _ in ALL_TASKS})
BATCH = 2048


def cache_path(species: str) -> str:
    return os.path.join(DIAG_DIR, f"clusters_{species.replace(' ', '_')}.npz")


def build_species_cache(species: str) -> dict:
    """Fit PCA + KMeans for one species, cache and return the data dict."""
    t0 = time.time()
    df = species_samples(species)
    n = len(df)
    print(f"{species}: {n} samples across sites", flush=True)

    # species totals are <= ~7.5k samples, so the full matrix fits in memory
    # (~200MB float32): load everything, then plain PCA (robust to small sites)
    from sklearn.decomposition import PCA
    blocks = []
    for site in YEARS:
        ids = df[df.site == site].sample_id.tolist()
        if not ids:
            continue
        X = load_spectra_for(site, ids)
        blocks.append((df[df.site == site].index.to_numpy(), normalize_spectra(X)))
        del X
    n_rows = sum(b[1].shape[0] for b in blocks)
    feats_raw = np.zeros((n, 6000), dtype=np.float32)
    pos = 0
    order = []
    for idx, Xn in blocks:
        feats_raw[pos:pos + len(Xn)] = Xn
        order.extend(idx.tolist())
        pos += len(Xn)
    inv = np.argsort(np.array(order))
    feats_raw = feats_raw[inv]
    ncomp = min(64, n - 1, feats_raw.shape[1])
    feats = PCA(n_components=ncomp, svd_solver="randomized", random_state=0).fit_transform(feats_raw).astype(np.float32)
    del feats_raw

    k_fine = int(np.clip(n // 25, 40, 300))
    k_coarse = int(np.clip(n // 100, 10, 80))
    km_fine = MiniBatchKMeans(n_clusters=k_fine, random_state=0, batch_size=4096, n_init=3).fit(feats)
    km_coarse = MiniBatchKMeans(n_clusters=k_coarse, random_state=0, batch_size=4096, n_init=3).fit(feats)

    out = {
        "sample_id": df.sample_id.to_numpy(),
        "site": df.site.to_numpy(),
        "feats": feats,
        "cluster_fine": km_fine.labels_.astype(np.int32),
        "cluster_coarse": km_coarse.labels_.astype(np.int32),
    }
    tmp = cache_path(species).replace(".npz", ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, cache_path(species))
    print(f"  cached, k_fine={k_fine} k_coarse={k_coarse}, {time.time()-t0:.0f}s", flush=True)
    return out


def load_cache(species: str) -> dict:
    p = cache_path(species)
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return {k: z[k] for k in z.files}
    return build_species_cache(species)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(a * np.log2(a / b))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def main():
    year_map = official_year_map()
    shift_rows = []
    assoc_rows = []
    report = ["# Clone structure diagnostics\n"]

    for species in SPECIES_LIST:
        data = load_cache(species)
        sites = data["site"]
        cf = data["cluster_fine"]
        cc = data["cluster_coarse"]
        report.append(f"\n## {species}: {len(sites)} samples, "
                      f"{len(np.unique(cf))} fine clusters, {len(np.unique(cc))} coarse clusters\n")

        # --- composition shift: cluster distribution per site ---
        for gran, labels in (("fine", cf), ("coarse", cc)):
            k = labels.max() + 1
            dists = {}
            for site in sorted(set(sites)):
                counts = np.bincount(labels[sites == site], minlength=k).astype(float)
                dists[site] = counts / max(counts.sum(), 1)
            base = dists.get("A2017")
            if base is None:
                continue
            for site in sorted(set(sites)):
                if site == "A2017":
                    continue
                js = js_divergence(base, dists[site])
                # fraction of target mass in clusters covering x% of source
                order = np.argsort(-base)
                cum = np.cumsum(base[order])
                n80 = int(np.searchsorted(cum, 0.8) + 1)
                shared80 = float(dists[site][order[:n80]].sum())
                shift_rows.append({
                    "species": species, "granularity": gran, "site": site,
                    "js_divergence": js, "target_mass_in_source_top80pct_clusters": shared80,
                })

        # --- cluster-resistance association per task x site ---
        idx_by_id = {s: i for i, s in enumerate(data["sample_id"])}
        for sp, drug in ALL_TASKS:
            if sp != species:
                continue
            tag = SHORT[(sp, drug)]
            for site in ["A2017", "A2018", "B2018", "C2018", "D2018"]:
                try:
                    X, y, sub = task_data(site, species, drug, year_map)
                except Exception:
                    continue
                if len(y) < 60 or y.sum() < 10 or (len(y) - y.sum()) < 10:
                    continue
                clu = np.array([cf[idx_by_id[s]] for s in sub.sample_id])
                # LOO cluster mean resistance as predictor (in-site)
                dfq = pd.DataFrame({"c": clu, "y": y})
                sums = dfq.groupby("c").y.transform("sum")
                cnts = dfq.groupby("c").y.transform("count")
                loo = (sums - dfq.y) / np.maximum(cnts - 1, 1)
                # samples in singleton clusters get global mean
                loo = np.where(cnts > 1, loo, y.mean())
                try:
                    auc = roc_auc_score(y, loo)
                except ValueError:
                    continue
                # spread of cluster resistance rates (only clusters with >=10 samples)
                stats = dfq.groupby("c").y.agg(["mean", "count"])
                big = stats[stats["count"] >= 10]
                spread = float(big["mean"].std()) if len(big) > 1 else 0.0
                frac_in_big = float(dfq.c.isin(big.index).mean()) if len(big) else 0.0
                assoc_rows.append({
                    "task": tag, "site": site, "n": len(y),
                    "cluster_only_auroc_loo": auc,
                    "cluster_rate_spread_std": spread,
                    "frac_samples_in_big_clusters": frac_in_big,
                    "n_big_clusters": len(big),
                })

    shift = pd.DataFrame(shift_rows)
    assoc = pd.DataFrame(assoc_rows)
    shift.to_csv(os.path.join(DIAG_DIR, "clone_composition_shift.csv"), index=False)
    assoc.to_csv(os.path.join(DIAG_DIR, "clone_resistance_assoc.csv"), index=False)

    report.append("\n## Composition shift (fine clusters): JS divergence vs A2017\n")
    piv = shift[shift.granularity == "fine"].pivot_table(index="species", columns="site", values="js_divergence")
    report.append(piv.round(3).to_markdown())
    report.append("\n\n## Fraction of target-site samples in clusters covering top-80% of A2017 (fine)\n")
    piv2 = shift[shift.granularity == "fine"].pivot_table(index="species", columns="site", values="target_mass_in_source_top80pct_clusters")
    report.append(piv2.round(3).to_markdown())
    report.append("\n\n## Cluster-only resistance predictor (LOO AUROC, in-site)\n")
    piv3 = assoc.pivot_table(index="task", columns="site", values="cluster_only_auroc_loo")
    report.append(piv3.round(3).to_markdown())
    report.append("\n\n## Cluster resistance-rate spread (std across big clusters)\n")
    piv4 = assoc.pivot_table(index="task", columns="site", values="cluster_rate_spread_std")
    report.append(piv4.round(3).to_markdown())

    txt = "\n".join(report)
    with open(os.path.join(DIAG_DIR, "clone_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt[:2500], flush=True)
    print("clone diagnostics done", flush=True)


if __name__ == "__main__":
    main()
