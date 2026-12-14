"""Run official ZeroShotAMR raw-spectra--Morgan ResMLP with a 20-epoch cap.

This sensitivity analysis uses exactly aligned binned spectra, avoiding the
cross-year latent-space mismatch of the distributed per-year MAE matrices.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".tmp/zsamr/ZeroShotAMR-main/code/ResAMR_classifier.py"
LOG_PATH = ROOT / "results/official_zsamr/raw_e20_driver.log"


def main() -> int:
    experiments = ["A2017_in_domain"] + [f"A2017_to_{x}" for x in ["A2018", "B2018", "C2018", "D2018"]]
    with LOG_PATH.open("w", encoding="utf-8") as log:
        for exp_name in experiments:
            exp = ROOT / "results/official_zsamr/experiments_raw" / exp_name
            short = "A2017" if exp_name == "A2017_in_domain" else exp_name.replace("A2017_to_", "")
            cmd = [
                sys.executable,
                str(SCRIPT),
                "--driams_long_table", str(exp / "combined_long_table.csv"),
                "--spectra_matrix", str(exp / "raw_matrix.npy"),
                "--sample_embedding_dim", "6000",
                "--drugs_df", str(ROOT / "data/raw_gigadb/drug_fingerprints_Mol_selfies.csv"),
                "--fingerprint_class", "morgan_1024",
                "--fingerprint_size", "1024",
                "--split_type", "specific",
                "--split_ids", str(exp / "data_splits.csv"),
                "--experiment_group", "official_raw_e20",
                "--experiment_name", f"rawresmlp_{short}_e20",
                "--output_folder", str(ROOT / "results/official_zsamr/outputs"),
                "--seed", "0",
                "--n_epochs", "20",
                "--learning_rate", "0.0003",
                "--patience", "5",
                "--batch_size", "128",
            ]
            print("START", exp_name, " ".join(cmd), flush=True, file=log)
            started = time.time()
            result = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, text=True)
            print("DONE", exp_name, "code", result.returncode, "minutes", round((time.time() - started) / 60, 2), flush=True, file=log)
            if result.returncode != 0:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
