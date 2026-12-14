"""Diagnostic 5: m/z calibration shift between sites.

Per species: mean log-spectrum per site-year; cross-correlate each site's mean
with A2017's at integer lags -8..+8 bins (1 bin = 3 Da in DRIAMS binned_6000).
A consistent nonzero lag means the drift has a physical calibration component
that can be estimated and corrected from unlabeled spectra.

Output: results/diag/mzshift.csv + mzshift_report.md
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from utils.data import YEARS
from utils.tasks import ALL_TASKS
from dgcommon import DIAG_DIR, species_samples, load_spectra_for

LAGS = range(-8, 9)


def xcorr_lags(a: np.ndarray, b: np.ndarray) -> dict[int, float]:
    """Pearson corr between a and b shifted by each lag (b shifted relative to a)."""
    out = {}
    az = a - a.mean()
    for lag in LAGS:
        if lag < 0:
            bs = np.roll(b, -lag)[:lag]
            as_ = a[:lag]
        elif lag > 0:
            as_ = a[lag:]
            bs = np.roll(b, -lag)[lag:]
        else:
            as_, bs = a, b
        # use simple shifted overlap without wraparound artifacts
        if lag > 0:
            as_ = a[lag:]
            bs = b[:-lag]
        elif lag < 0:
            as_ = a[:lag]
            bs = b[-lag:]
        else:
            as_, bs = a, b
        asz = as_ - as_.mean()
        bsz = bs - bs.mean()
        denom = (np.linalg.norm(asz) * np.linalg.norm(bsz))
        out[lag] = float(np.dot(asz, bsz) / denom) if denom > 0 else 0.0
    return out


def main():
    species_set = sorted({s for s, _ in ALL_TASKS})
    rows = []
    lines = ["# m/z calibration shift diagnostic\n"]
    for species in species_set:
        df = species_samples(species)
        means = {}
        for site in YEARS:
            ids = df[df.site == site].sample_id.tolist()
            if len(ids) < 30:
                continue
            X = load_spectra_for(site, ids)
            Xl = np.log1p(X.astype(np.float32))
            means[site] = Xl.mean(axis=0)
            del X, Xl
        if "A2017" not in means:
            continue
        base = means["A2017"]
        for site, m in sorted(means.items()):
            cors = xcorr_lags(base, m)
            best_lag = max(cors, key=cors.get)
            rows.append({
                "species": species, "site": site,
                "corr_lag0": cors[0], "best_lag": best_lag, "corr_best": cors[best_lag],
                **{f"corr_lag{l}": cors[l] for l in LAGS},
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DIAG_DIR, "mzshift.csv"), index=False)
    lines.append("## Best integer-bin shift vs A2017 (positive = target spectrum shifted to higher m/z bins)\n")
    piv = df.pivot_table(index="species", columns="site", values="best_lag")
    lines.append(piv.fillna(np.nan).to_markdown())
    lines.append("\n## Correlation at lag 0 vs at best lag\n")
    lines.append(df[["species", "site", "corr_lag0", "corr_best", "best_lag"]].round(4).to_markdown(index=False))
    txt = "\n".join(lines)
    with open(os.path.join(DIAG_DIR, "mzshift_report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, flush=True)
    print("mzshift diagnostic done", flush=True)


if __name__ == "__main__":
    main()
