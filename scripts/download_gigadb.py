"""Download the DRIAMS GigaDB (dataset 102786) compact mirrors.

Only the small 'binned + MAE pre-processed spectra' archives are fetched;
the ~7 GB per-year 'model weights' archives are intentionally skipped.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/102000_103000/102786"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw_gigadb")

# name: (size_bytes, md5)
FILES = {
    "README.md": (1359, "1b1cc1fbff7cc89e0b5b365235b3be5d"),
    "readme_102786.txt": (5491, "b8883f76353789eff2a915d4637b0332"),
    "drug_fingerprints_Mol_selfies.csv": (3482173, "9ee09fe5fa24f35a173b814c28f589f9"),
    "DRIAMS-A_ws_long_table.csv": (41622197, "c8c6d4376abdf4857ec90c16f42db271"),
    "DRIAMS_combined_long_table.csv": (50133770, "ee4cab2d35b12c777aa59c8d2713f327"),
    "FigureReproduction.zip": (5142051, "e5b1a8ffd98f9fbfd3df0f13e8ebde8b"),
    "github_ZeroShotAMR-main.zip": (158470, "7c06ac14fe402b358141d238411db4d1"),
    "A2015.zip": (291324430, "ed7496a916b2a51d560fe170379d8cb9"),
    "A2016.zip": (741052203, "89bd45f833d0ada5c620b18e9c14d325"),
    "A2017.zip": (873500414, "d8a13feeb2987742e0e41ccf9d957ebe"),
    "A2018.zip": (620807372, "4d5686061463fd8b31efa3de0232b9b2"),
    "B2018.zip": (350867326, "752f27b54abfac65d61d5d831da10139"),
    "C2018.zip": (449701709, "4215dc1465974143c3669c17a3ebd092"),
    "D2018.zip": (691493386, "505b299b45709d1901f0cd51e77bbc6d"),
}


def md5sum(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> tuple[str, str]:
    size, md5 = FILES[name]
    dest = os.path.join(OUT, name)
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        if md5sum(dest) == md5:
            return name, "cached"
    part = dest + ".part"
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(BASE + "/" + name)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "ab") as out:
                while True:
                    block = resp.read(1 << 20)
                    if not block:
                        break
                    out.write(block)
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[retry {attempt}] {name}: {exc}", flush=True)
            time.sleep(3 * attempt)
    else:
        return name, "failed"
    if os.path.getsize(part) != size:
        return name, f"size mismatch {os.path.getsize(part)}!={size}"
    if md5sum(part) != md5:
        return name, "md5 mismatch"
    os.replace(part, dest)
    return name, "ok"


def main(names: list[str]) -> None:
    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, n): n for n in names}
        for fut in as_completed(futures):
            name, status = fut.result()
            print(f"{name:40s} {status}", flush=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or sorted(FILES, key=lambda n: FILES[n][0])
    main(targets)