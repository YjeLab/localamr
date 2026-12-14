# LocalAMR — analysis code

Analysis code accompanying a manuscript on the inter-hospital generalization of
antimicrobial resistance (AMR) prediction from MALDI-TOF mass spectra, and on
local (panel) adaptation with a drug-conditioned multi-task backbone.

The code reproduces the study pipeline from the public DRIAMS data
(Weis et al., *Nature Medicine* 2022; Duroux et al., *GigaScience* 2026):
data preprocessing, contamination controls, external baselines, transfer-failure
measurements, local adaptation, calibration, mechanism controls and the
clinical operating-characteristic analysis.

## Data

Raw spectra and antimicrobial susceptibility labels are from DRIAMS
(Dryad: 10.5061/dryad.bzkh1899q). Data files are **not** included here; place
them under `data/` following the paths expected by `utils/` and `scripts/`.
Large intermediate artifacts (`data/`, `results/`, `models/`) are git-ignored.

## Repository layout

```
scripts/    experiment drivers (baselines, diagnostics, paper exhibits, meta)
utils/      data loading, task definitions, metrics, runners
pilots/     prototype experiments (adaptation, thresholds, mechanism probes)
```

## Environment

Python 3.10 with PyTorch. Core dependencies are listed in `requirements.txt`.
Some optional scripts require `rdkit`, `PyMuPDF`, `python-pptx` or `pywin32`
(Windows only).

```bash
pip install -r requirements.txt
```

## Notes

- Transfer metrics are scored per species–drug task; macro averages are
  hospital-balanced (equal weight per site, then equal weight across sites).
- Zero-shot baselines never use target labels; the published ZeroShotAMR rows
  reflect the public implementation and its preprocessing caveats.
- Local adaptation uses a small number of routine validation isolates per
  species; the validation isolates are drawn from a fixed split with a held-out
  test set.

## License

To be determined by the authors.