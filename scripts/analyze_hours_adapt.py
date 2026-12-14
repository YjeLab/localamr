"""Final analysis for Hours adaptation grid: paper-ready tables.
Reads results/pilots/hours_adapt.csv and oracle ceiling from diag outputs.
"""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv("results/pilots/hours_adapt.csv")

print("=" * 70)
print("1. MACRO ADAPTATION CURVE (all task x site x seed cells)")
print("=" * 70)
piv = df.pivot_table(index="method", columns="k", values="auroc", aggfunc="mean").round(4)
cnt = df.pivot_table(index="method", columns="k", values="auroc", aggfunc="count")
print(piv.to_string())
print("(n cells):", cnt.iloc[0].to_dict())

print()
print("=" * 70)
print("2. PAIRED DELTA VS ZERO (per cell, then averaged) - the honest comparison")
print("=" * 70)
z = df[df.method == "zero"][["species", "site", "seed", "k", "drug", "auroc"]].rename(columns={"auroc": "zero"})
m = df[df.method != "zero"].merge(z, on=["species", "site", "seed", "k", "drug"])
m["delta"] = m.auroc - m.zero
for k in sorted(m.k.unique()):
    sub = m[m.k == k]
    print(f"--- k={k}")
    t = sub.groupby("method").delta.agg(["mean", "std", "count"]).round(4)
    t["sem"] = (t["std"] / np.sqrt(t["count"])).round(4)
    print(t.to_string())

print()
print("=" * 70)
print("3. PANEL VS SINGLE-DRUG: the key ablation (positive = panel wins)")
print("=" * 70)
wide = m.pivot_table(index=["species", "site", "seed", "k", "drug"], columns="method", values="auroc").reset_index()
if "ft_panel" in wide and "ft_sd" in wide:
    wide["panel_minus_sd"] = wide["ft_panel"] - wide["ft_sd"]
    g = wide.groupby(["species", "k"])["panel_minus_sd"].agg(["mean", "count"]).round(4)
    print(g.to_string())

print()
print("=" * 70)
print("4. PER-CELL ADAPTATION CURVES (method x k, mean over seeds)")
print("=" * 70)
df["cell"] = df["task"] + "-" + df["site"]
t = df.groupby(["cell", "method", "k"]).auroc.mean().round(3).unstack(["method", "k"])
print(t.to_string())

print()
print("=" * 70)
print("5. MECHANISM-SHARING ANALYSIS: cephalosporins (ESBL-shared) vs ciprofloxacin")
print("=" * 70)
ceph = ["Ceftriaxone", "Cefepime", "Ceftazidime"]
m2 = m.copy()
m2["grp"] = np.where(m2.drug.isin(ceph), "cephalosporin", np.where(m2.drug == "Ciprofloxacin", "ciprofloxacin", "other"))
print(m2[m2.grp != "other"].groupby(["grp", "method"]).delta.mean().round(4).unstack().to_string())
