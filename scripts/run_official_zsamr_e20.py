"""Run ZeroShotAMR MAE--Morgan ResMLP transfer experiments with a 20-epoch cap.

This is a consistency extension of the original seed-0 official-code reruns.  It
uses the same MAE spectra representation, Morgan fingerprint, model size, batch
size, learning rate, and early-stopping patience across temporal/cross-site
transfer experiments.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".tmp/zsamr/ZeroShotAMR-main/code/ResAMR_classifier.py"
LOG_PATH = ROOT / "results/official_zsamr/e20_transfer_driver.log"


def main() -> int:
    with LOG_PATH.open("w", encoding="utf-8") as log:
        for target in ["A2018", "B2018", "C2018", "D2018"]:
            exp = ROOT / f"results/official_zsamr/experiments/A2017_to_{target}"
            cmd = [
                sys.executable,
                str(SCRIPT),
                "--driams_long_table", str(exp / "combined_long_table.csv"),
                "--spectra_matrix", str(exp / "mae_matrix.npy"),
                "--sample_embedding_dim", "512",
                "--drugs_df", str(ROOT / "data/raw_gigadb/drug_fingerprints_Mol_selfies.csv"),
                "--fingerprint_class", "morgan_1024",
                "--fingerprint_size", "1024",
                "--split_type", "specific",
                "--split_ids", str(exp / "data_splits.csv"),
                "--experiment_group", "official_e20",
                "--experiment_name", f"resmlp_to_{target}_e20",
                "--output_folder", str(ROOT / "results/official_zsamr/outputs"),
                "--seed", "0",
                "--n_epochs", "20",
                "--learning_rate", "0.0003",
                "--patience", "5",
                "--batch_size", "128",
            ]
            print("START", target, " ".join(cmd), flush=True, file=log)
            started = time.time()
            result = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, text=True)
            print("DONE", target, "code", result.returncode, "minutes", round((time.time() - started) / 60, 2), flush=True, file=log)
            if result.returncode != 0:
                return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
