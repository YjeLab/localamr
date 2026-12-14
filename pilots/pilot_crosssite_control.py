"""Pilot M: cross-site adaptation control.

If Hours adaptation learns site-specific corrections (the claim), then adapting
on site B's labels should NOT improve performance on site C -- the gain should
be specific to the site the labels came from. This is the control reviewers
will demand to rule out 'adaptation is just generic extra training'.

For species in EC/KP/SA, adapt with k=100 labels from adapt_site, evaluate on
eval_site in {same, other sites}. Compare delta vs zero.

Output: results/pilots/crosssite_control.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "diag"))

import numpy as np
import pandas as pd
import torch

from utils.data import official_year_map
from utils.tasks import ALL_TASKS, SHORT
import pilot_hours_adapt as pa
from pilot_hours_base import Model, load_fingerprints

TARGETS = ["A2018", "B2018", "C2018", "D2018"]
DEVICE = pa.DEVICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "pilots", "crosssite_control.csv"))
    args = ap.parse_args()

    year_map = official_year_map()
    ckpt = torch.load(args.ckpt, map_location=DEVICE, weights_only=False)
    pa.PREPROC = ckpt.get("preproc", "raw")
    drug_idx = ckpt["dr_idx"]
    sp_idx = ckpt["sp_idx"]
    fp = torch.from_numpy(load_fingerprints(ckpt["drugs"])).to(DEVICE)

    def fresh():
        m = Model(ckpt["hidden"], 1024, len(ckpt["species"]), ckpt["hidden"], ckpt["dropout"], ckpt.get("norm", "bn")).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m

    rows_out = []
    species_list = sorted({sp for sp, _ in ALL_TASKS})
    for species in species_list:
        if species not in sp_idx:
            continue
        sp_i = sp_idx[species]
        task_drugs = [d for sp, d in ALL_TASKS if sp == species]
        # load all sites once
        datas = {}
        for site in TARGETS:
            d = pa.build_species_site(species, site, year_map)
            if d is None or len(d["samples"]) < 150:
                continue
            srcd = pa.build_source_species(species, year_map)
            nt = len(d["samples"])
            d["X"] = torch.cat([d["X"], srcd["X"]], 0)
            d["src_offset"] = nt
            d["src_Y"] = srcd["Y"]
            d["src_n"] = len(srcd["samples"])
            datas[site] = d
        if len(datas) < 2:
            continue
        for adapt_site in sorted(datas):
            da = datas[adapt_site]
            n = len(da["samples"])
            Y = da["Y"]
            strat = np.full(n, -1.0)
            for j in range(Y.shape[1]):
                miss = strat == -1.0
                strat[miss] = np.where(np.isnan(Y[miss, j]), -1.0, Y[miss, j])
            valid_idx = np.where(strat >= 0)[0]
            if len(valid_idx) < 150:
                continue
            for seed in args.seeds:
                rs = np.random.RandomState(1000 + seed)
                idx_perm = rs.permutation(valid_idx)
                lab_idx = idx_perm[: min(args.k, len(idx_perm) // 2)]
                if len(lab_idx) < 20:
                    continue
                base = fresh()
                # build panel rows + full replay, same recipe as Hours
                rows = []
                for j, drug in enumerate(da["drugs"]):
                    if drug not in drug_idx:
                        continue
                    yv = Y[lab_idx, j]
                    ok = ~np.isnan(yv)
                    rows += [(int(lab_idx[i]), drug, float(yv[i]), 5.0) for i in np.where(ok)[0]]
                off = da["src_offset"]
                sY = da["src_Y"]
                for i in range(da["src_n"]):
                    for j in range(sY.shape[1]):
                        if not np.isnan(sY[i, j]):
                            rows.append((off + i, da["drugs"][j], float(sY[i, j]), 1.0))
                wsum_t = sum(d for a, b, c, d in rows if a < off)
                wsum_r = sum(d for a, b, c, d in rows if a >= off)
                scale = (0.7 / 0.3) * (wsum_r / wsum_t)
                rows = [(a, b, c, d * scale if a < off else d) for a, b, c, d in rows]
                ftm = pa.finetune_mt(base, da, fp, drug_idx, sp_i, rows, epochs=12, lr=3e-4, seed=seed, batch_size=256)

                for eval_site in sorted(datas):
                    de = datas[eval_site]
                    ne = len(de["samples"])
                    # evaluate on all target isolates of eval site; exclude labeled rows when
                    # evaluating on the adaptation site itself
                    eval_idx = np.arange(ne)
                    if eval_site == adapt_site:
                        eval_idx = np.array([i for i in eval_idx if i not in set(lab_idx.tolist())])
                    # note: fine-tuned model shares trunk across species; input distribution is eval site's
                    aucs_zero = pa.eval_tasks(base, de, fp, drug_idx, sp_i, eval_idx, species, task_drugs)
                    aucs_ft = pa.eval_tasks(ftm, de, fp, drug_idx, sp_i, eval_idx, species, task_drugs)
                    for drug in aucs_zero:
                        z = aucs_zero[drug]
                        f = aucs_ft.get(drug)
                        if f is None:
                            continue
                        za = z["auroc"] if isinstance(z, dict) else z
                        fa = f["auroc"] if isinstance(f, dict) else f
                        rows_out.append({"species": species, "drug": drug, "task": SHORT[(species, drug)],
                                         "adapt_site": adapt_site, "eval_site": eval_site, "seed": seed,
                                         "same_site": int(adapt_site == eval_site),
                                         "zero": za, "adapted": fa, "delta": fa - za})
                print(f"{species} adapt={adapt_site} seed{seed} done", flush=True)
                pd.DataFrame(rows_out).to_csv(args.out, index=False)

    df = pd.DataFrame(rows_out)
    df.to_csv(args.out, index=False)
    print("\n=== delta by same_site ===", flush=True)
    print(df.groupby("same_site")["delta"].agg(["mean", "count", "std"]).round(4).to_string(), flush=True)
    print(f"wrote {args.out} ({len(rows_out)} rows)", flush=True)


if __name__ == "__main__":
    main()
