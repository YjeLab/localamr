"""Build data-driven paper figures for the Chinese manuscript.

All figures are generated from stored experiment artifacts.  The design follows
the internal visual brief: wide 2x3 master panels, consistent within-figure
chart families, closed black axes, inward ticks, muted blue/teal/green/ochre
colors, and compact spacing.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from exhibit_utils import (
    BLUE_GREEN_CMAP,
    DIV_CMAP,
    PALETTE,
    SEQ_CMAP,
    bootstrap_mean_ci,
    finish_panel,
    jitter_positions,
    make_2x3,
    mean_sem,
    save_figure,
    set_paper_style,
    style_ax,
)
from utils.tasks import ALL_TASKS

FIGDIR = Path(ROOT) / "paper" / "figures"
DATAOUT = Path(ROOT) / "results" / "paper_exhibits" / "figure_data"
FIGDIR.mkdir(parents=True, exist_ok=True)
DATAOUT.mkdir(parents=True, exist_ok=True)

SITE_ORDER = ["A2018", "B2018", "C2018", "D2018"]
CROSS_SITES = ["B2018", "C2018", "D2018"]
K_ORDER = [25, 50, 200]
METHOD_LABELS = {
    "zero": "Zero-shot",
    "target_only": "Local-only",
    "ft_sd": "Single-drug FT",
    "ft_panel": "Panel FT",
    "ft_panel_pl": "Panel FT + PL",
}
METHOD_COLORS = {
    "zero": PALETTE["grey"],
    "target_only": PALETTE["ochre"],
    "ft_sd": PALETTE["blue"],
    "ft_panel": PALETTE["green"],
    "ft_panel_pl": PALETTE["teal"],
}
SPECIES_SHORT = {
    "Escherichia coli": "EC",
    "Klebsiella pneumoniae": "KP",
    "Staphylococcus aureus": "SA",
    "Escherichia_coli": "EC",
    "Klebsiella_pneumoniae": "KP",
    "Staphylococcus_aureus": "SA",
}
SPECIES_COLORS = {
    "Escherichia coli": PALETTE["blue"],
    "Klebsiella pneumoniae": PALETTE["teal"],
    "Staphylococcus aureus": PALETTE["ochre"],
    "EC": PALETTE["blue"],
    "KP": PALETTE["teal"],
    "SA": PALETTE["ochre"],
}
DRUG_SHORT = {
    "Ciprofloxacin": "CIP",
    "Ceftriaxone": "CRO",
    "Cefepime": "FEP",
    "Ceftazidime": "CAZ",
    "Oxacillin": "OXA",
    "Clindamycin": "CLI",
}


def task_label(species, drug):
    sp = SPECIES_SHORT.get(species, SPECIES_SHORT.get(str(species).replace(" ", "_"), str(species)[:2].upper()))
    return f"{sp}-{DRUG_SHORT.get(drug, str(drug)[:3].upper())}"


def read_csv(rel):
    return pd.read_csv(Path(ROOT) / rel)


def x_logk(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(K_ORDER)
    ax.set_xticklabels([str(k) for k in K_ORDER])
    ax.set_xlim(22, 220)
    ax.set_xlabel("Local validation isolates per species (k)")


def plot_xy_summary(ax, df, xcol, ycol, groupcol, groups, colors, labels, marker="o", linewidth=1.6):
    for g in groups:
        rows = []
        for x, sub in df[df[groupcol] == g].groupby(xcol):
            m, se, n = mean_sem(sub[ycol].values)
            rows.append((x, m, se, n))
        rows = sorted(rows)
        if not rows:
            continue
        x = np.array([r[0] for r in rows], dtype=float)
        y = np.array([r[1] for r in rows], dtype=float)
        se = np.array([r[2] for r in rows], dtype=float)
        ax.plot(x, y, marker=marker, color=colors[g], linewidth=linewidth, markersize=4.2,
                label=labels.get(g, g), zorder=3)
        if np.any(se > 0):
            ax.fill_between(x, y - se, y + se, color=colors[g], alpha=0.16, linewidth=0, zorder=2)


def site_balanced_macro(cell, value="auroc", sites=CROSS_SITES):
    """Hospital-balanced macro statistic matching Table 3.

    Value: per-site equal-task mean, then equal-weight mean over sites. The
    reported dispersion is the SEM across task-site cells (cell variability),
    kept for the figure bands only. Using this here removes the small offset
    between the simple cell mean (~0.633) and the table's site-balanced macro
    (~0.637) for zero-shot performance.
    """
    x = cell[cell.site.isin(sites)]
    rows = []
    for (m, k), g in x.groupby(["method", "k"]):
        per_site = g.groupby(["site", "task"])[value].mean().groupby("site").mean()
        vals = g[value].dropna().values
        sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        rows.append({"method": m, "k": int(k), "macro": float(per_site.mean()),
                     "sem": sem, "n": int(len(vals))})
    return pd.DataFrame(rows)


def plot_macro_summary(ax, summary, groups, colors, labels, marker="o", linewidth=1.6):
    for g in groups:
        sub = summary[summary.method == g].sort_values("k")
        if sub.empty:
            continue
        ax.plot(sub.k.values, sub["macro"].values, marker=marker, color=colors[g],
                linewidth=linewidth, markersize=4.2, label=labels.get(g, g), zorder=3)
        if np.any(sub["sem"].values > 0):
            ax.fill_between(sub.k.values, sub["macro"].values - sub["sem"].values,
                            sub["macro"].values + sub["sem"].values,
                            color=colors[g], alpha=0.16, linewidth=0, zorder=2)


def write_figdata(df, name):
    df.to_csv(DATAOUT / name, index=False)


# -----------------------------------------------------------------------------
# Figure 1: evaluation integrity.  All panels use points/dumbbells/lollipops.
# -----------------------------------------------------------------------------

def parse_landscape():
    rows = []
    for line in (Path(ROOT) / "results/baselines/landscape.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "---" in line or "Family" in line:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) != 5 or "†" in parts[1]:
            continue
        try:
            indomain = float(parts[2]) if parts[2] not in ("-", "—") else np.nan
            external = float(parts[3])
        except ValueError:
            continue
        display = {"GROUPDRO": "GroupDRO", "MIXSTYLE": "MixStyle", "CAT": "CatBoost", "ZeroShotAMR ResMLP": "ZeroShotAMR"}.get(parts[1], parts[1])
        rows.append({"family": parts[0], "method": display, "in_domain": indomain, "external": external})
    return pd.DataFrame(rows)


def official_metric_contrast():
    meta = pd.read_csv(Path(ROOT) / "data/metadata/DRIAMS_5folds_trainTestVal.csv", usecols=["sample_id", "dataset_year"], low_memory=False)
    year_map = dict(zip(meta.sample_id, meta.dataset_year))
    rows = []
    # Use the unified 20-epoch/patience-5 transfer reruns.  The initial transfer
    # outputs had a 2-epoch cap and are retained only as a sensitivity comparison
    # in results/official_zsamr/epoch_regime_comparison.csv.
    for site in ["A2017"] + SITE_ORDER:
        if site == "A2017":
            exp = "resmlp_A2017_e20"
            group = "official"
        else:
            exp = f"resmlp_to_{site}_e20"
            group = "official_e20"
        path = Path(ROOT) / f"results/official_zsamr/outputs/{group}/{exp}_DRIAMS-any_specific_results/test_set_seed0.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df.sample_id.map(year_map) == site]
        if len(df) == 0:
            continue
        pooled = roc_auc_score(df.response, df.Predictions)
        pooled_auprc = average_precision_score(df.response, df.Predictions)
        # Decompose the aggregate: full-matrix pooling can be dominated by the
        # wider species/drug composition, whereas core-row pooling uses exactly
        # the rows belonging to the nine clinically central tasks.
        core_mask = [(sp, dr) in set(ALL_TASKS) for sp, dr in zip(df.species, df.drug)]
        core = df[core_mask]
        pooled_core = roc_auc_score(core.response, core.Predictions)
        pooled_core_auprc = average_precision_score(core.response, core.Predictions)
        # Per-task score on the nine clinically central tasks used throughout the manuscript.
        nine = []
        nine_ap = []
        nine_prev = []
        for sp, dr in ALL_TASKS:
            g = df[(df.species == sp) & (df.drug == dr)]
            if len(g) >= 20 and g.response.nunique() == 2:
                nine.append(roc_auc_score(g.response, g.Predictions))
                nine_ap.append(average_precision_score(g.response, g.Predictions))
                nine_prev.append(float(g.response.mean()))
        rows.append({
            "site": site,
            "run_regime": "in-domain 20-epoch cap" if site == "A2017" else "transfer 20-epoch cap, patience 5",
            "pooled": pooled,
            "pooled_core": pooled_core,
            "per_task": float(np.mean(nine)),
            "pooled_auprc": pooled_auprc,
            "pooled_core_auprc": pooled_core_auprc,
            "per_task_auprc": float(np.mean(nine_ap)),
            "pooled_prevalence": float(df.response.mean()),
            "pooled_core_prevalence": float(core.response.mean()),
            "per_task_prevalence": float(np.mean(nine_prev)),
            "n_tasks": len(nine),
            "n_rows": len(df),
            "n_core_rows": len(core),
        })
    out = pd.DataFrame(rows)
    write_figdata(out, "fig1_official_metric_contrast.csv")
    return out


def figure1():
    fig, axs = make_2x3(width=12.9, height=6.45)

    # a. Hospital composition of the random train/validation/test split released with FigureReproduction.
    meta = pd.read_csv(Path(ROOT) / "data/metadata/DRIAMS_5folds_trainTestVal.csv", low_memory=False)
    tr = meta[meta.Set == "train"].copy()
    tr["hospital"] = tr.dataset_year.str[0]
    counts = tr.groupby("hospital").sample_id.nunique().reindex(list("ABCD"))
    comp = counts.reset_index(name="samples")
    write_figdata(comp, "fig1_official_split_composition.csv")
    ax = axs[0]
    y = np.arange(len(counts))[::-1]
    cols = [PALETTE["teal"] if s == "A" else PALETTE["ochre"] for s in counts.index]
    ax.hlines(y, 500, counts.values, color="#C9C9C9", linewidth=1.5, zorder=1)
    ax.scatter(counts.values, y, s=48, color=cols, edgecolor="black", linewidth=0.55, zorder=3)
    for yy, v in zip(y, counts.values):
        ax.text(v * 1.12, yy, f"{v:,}", va="center", ha="left", fontsize=7.3)
    ax.set_yticks(y, [f"Hospital {s}" for s in counts.index])
    ax.set_xscale("log")
    ax.set_xlim(500, 65000)
    ax.set_xlabel("Unique sample IDs in random-split training pool")
    finish_panel(ax, "a", "Random split mixes hospitals")

    # b. Contamination paired means by task.
    contam = read_csv("results/diag/contamination.csv")
    cm = contam.groupby("task")[["proper", "contaminated"]].mean().dropna().sort_values("proper")
    cm["delta"] = cm.contaminated - cm.proper
    write_figdata(cm.reset_index(), "fig1_contamination_by_task.csv")
    ax = axs[1]
    yy = np.arange(len(cm))
    ax.hlines(yy, cm.proper, cm.contaminated, color="#B7B7B7", linewidth=1.2, zorder=1)
    ax.scatter(cm.proper, yy, s=38, color=PALETTE["teal"], label="Honest training", zorder=3)
    ax.scatter(cm.contaminated, yy, s=38, color=PALETTE["rust"], label="Site-contaminated", zorder=3)
    ax.set_yticks(yy, cm.index)
    ax.set_xlim(0.45, 0.94)
    ax.set_xlabel("External macro AUROC")
    ax.legend(loc="upper left", handletextpad=0.4, borderaxespad=0.1)
    finish_panel(ax, "b", "Leakage inflates every task")

    # c. Distribution of inflation by test site.
    cd = contam.dropna().copy()
    cd["delta"] = cd.contaminated - cd.proper
    write_figdata(cd, "fig1_contamination_deltas_long.csv")
    ax = axs[2]
    site_colors = dict(zip(SITE_ORDER, [PALETTE["blue"], PALETTE["teal"], PALETTE["green"], PALETTE["ochre"]]))
    for xi, site in enumerate(SITE_ORDER):
        vals = cd[cd.site == site].delta.values
        xj = jitter_positions(len(vals), xi, width=0.13, seed=17)
        ax.scatter(xj, vals, s=16, color=site_colors[site], alpha=0.72, edgecolor="none", zorder=3)
        ax.scatter([xi], [np.mean(vals)], marker="D", s=46, color="black", zorder=4)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(SITE_ORDER)), SITE_ORDER)
    ax.set_ylabel("Contaminated − honest AUROC")
    ax.set_ylim(-0.04, 0.42)
    finish_panel(ax, "c", "Inflation is systematic across sites")

    # d. Aggregate versus per-task scoring of official ZeroShotAMR predictions.
    off = official_metric_contrast()
    ax = axs[3]
    x = np.arange(len(off))
    for xi, row in enumerate(off.itertuples()):
        ax.vlines(xi, row.per_task, row.pooled, color="#C6C6C6", linewidth=0.8, zorder=1)
    ax.scatter(x - 0.16, off.pooled, s=34, color=PALETTE["blue"], label="Full matrix", zorder=3)
    ax.scatter(x, off.pooled_core, s=34, facecolor="white", edgecolor=PALETTE["teal"], linewidth=1.2,
               label="Core rows", zorder=3)
    ax.scatter(x + 0.16, off.per_task, s=34, color=PALETTE["rust"], label="Per-task", zorder=3)
    ax.set_xticks(x, off.site)
    ax.set_ylim(0.43, 0.93)
    ax.set_ylabel("AUROC")
    ax.legend(loc="upper right", ncol=1, fontsize=6.7)
    finish_panel(ax, "d", "Wide-matrix aggregation masks core-task failure")

    # e. Corrected baseline landscape.
    land = parse_landscape().sort_values("external")
    write_figdata(land, "fig1_baseline_landscape.csv")
    ax = axs[4]
    fam_colors = {
        "classic": PALETTE["sage"], "deep": PALETTE["blue"],
        "domain generalization": PALETTE["teal"], "domain adaptation": PALETTE["purple"],
        "test-time adaptation": PALETTE["ochre"],
    }
    yy = np.arange(len(land))
    ax.axvspan(0.619, 0.633, color=PALETTE["teal"], alpha=0.10, zorder=0)
    ax.scatter(land.external, yy, s=28, color=[fam_colors.get(f, PALETTE["grey"]) for f in land.family], zorder=3)
    ax.set_yticks(yy, land.method)
    ax.tick_params(axis="y", labelsize=6.4)
    ax.set_xlim(0.49, 0.67)
    ax.set_xlabel("Strict cross-hospital macro AUROC")
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=c, label=f.replace("domain ", "domain\n")) for f, c in fam_colors.items()]
    ax.legend(handles=handles, loc="upper left", fontsize=5.9, handletextpad=0.2, borderaxespad=0.05)
    finish_panel(ax, "e", "Corrected baselines plateau together")

    # f. Random versus clone-grouped within-site validation.
    oracle = read_csv("results/diag/oracle.csv")
    oracle_cg = read_csv("results/diag/oracle_cg.csv")
    oo = oracle.merge(oracle_cg, on=["task", "site"], how="inner")
    om = oo.groupby("task")[["oracle_auroc", "oracle_cg_auroc"]].mean().dropna().sort_values("oracle_auroc")
    write_figdata(om.reset_index(), "fig1_random_vs_clonegrouped.csv")
    ax = axs[5]
    yy = np.arange(len(om))
    ax.hlines(yy, om.oracle_cg_auroc, om.oracle_auroc, color="#B7B7B7", linewidth=1.2, zorder=1)
    ax.scatter(om.oracle_auroc, yy, s=37, color=PALETTE["blue"], label="Random CV", zorder=3)
    ax.scatter(om.oracle_cg_auroc, yy, s=37, color=PALETTE["teal"], label="Clone-grouped CV", zorder=3)
    ax.set_yticks(yy, om.index)
    ax.set_xlim(0.52, 0.88)
    ax.set_xlabel("Within-site AUROC")
    ax.legend(loc="upper left")
    finish_panel(ax, "f", "Random validation overestimates local signal")

    save_figure(fig, str(FIGDIR / "fig1_evaluation_integrity"))


# -----------------------------------------------------------------------------
# Figure 2: transfer-failure measurements.  All panels are annotated heatmaps.
# -----------------------------------------------------------------------------

def heatmap_panel(fig, ax, mat, row_labels, col_labels, letter, title, cmap, vmin, vmax, cbar_label,
                  fmt=".2f", text_threshold=None):
    mat = np.asarray(mat, dtype=float)
    masked = np.ma.masked_invalid(mat)
    cm = cmap.copy()
    cm.set_bad("#EFEFEF")
    im = ax.imshow(masked, aspect="auto", cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks(np.arange(len(col_labels)), col_labels, rotation=0)
    ax.set_yticks(np.arange(len(row_labels)), row_labels)
    ax.tick_params(axis="x", labelsize=6.9)
    ax.tick_params(axis="y", labelsize=6.8)
    # Closed white cell boundaries keep the matrix readable without visual clutter.
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.75)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                val = mat[i, j]
                color = "white" if abs(val - vmin) > 0.62 * abs(vmax - vmin) else "#222222"
                if text_threshold is not None and abs(val) < text_threshold:
                    color = "#555555"
                ax.text(j, i, format(val, fmt), ha="center", va="center", fontsize=6.2, color=color)
            else:
                ax.text(j, i, "—", ha="center", va="center", fontsize=6.4, color="#8A8A8A")
    style_ax(ax, grid=False)
    ax.set_title(title, loc="center", pad=5.5)
    # Panel label slightly closer for heatmaps.
    ax.text(-0.18, 1.06, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.ax.tick_params(labelsize=6.2, direction="in")
    cb.outline.set_linewidth(0.7)
    cb.set_label(cbar_label, fontsize=7)
    return im


def species_site_matrix(df, value_col, sites):
    rows = []
    labels = []
    for sp in ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]:
        row = []
        for site in sites:
            z = df[(df.species == sp) & (df.site == site)]
            row.append(float(z[value_col].iloc[0]) if len(z) else np.nan)
        rows.append(row)
        labels.append(SPECIES_SHORT[sp])
    return np.array(rows), labels


def figure2():
    fig, axs = make_2x3(width=13.0, height=6.55)
    sites = ["A2015", "A2016", "A2018", "B2018", "C2018", "D2018"]

    comp = read_csv("results/diag/clone_composition_shift.csv")
    comp = comp[comp.granularity == "fine"]

    mat, rl = species_site_matrix(comp, "js_divergence", sites)
    js_out = pd.DataFrame(mat, index=rl, columns=sites)
    write_figdata(js_out.reset_index(names="species"), "fig2_clone_js_divergence.csv")
    heatmap_panel(fig, axs[0], mat, rl, sites, "a", "Clone composition diverges", SEQ_CMAP, 0, 1,
                  "JS divergence", fmt=".2f")

    mat, rl = species_site_matrix(comp, "target_mass_in_source_top80pct_clusters", sites)
    overlap_out = pd.DataFrame(mat * 100, index=rl, columns=sites)
    write_figdata(overlap_out.reset_index(names="species"), "fig2_shared_clone_mass_percent.csv")
    heatmap_panel(fig, axs[1], mat * 100, rl, sites, "b", "Shared clone mass collapses across hospitals", SEQ_CMAP, 0, 100,
                  "Overlap (%)", fmt=".0f")

    mz = read_csv("results/diag/mzshift.csv")
    mat, rl = species_site_matrix(mz, "corr_lag0", sites)
    mz_out = pd.DataFrame(mat, index=rl, columns=sites)
    write_figdata(mz_out.reset_index(names="species"), "fig2_mean_spectra_lag0_correlation.csv")
    heatmap_panel(fig, axs[2], mat, rl, sites, "c", "Mean spectra remain aligned", BLUE_GREEN_CMAP, 0.75, 1.0,
                  "Lag-0 correlation", fmt=".2f")

    wc = read_csv("results/diag/within_cluster.csv")
    base = wc[wc["eval"] == "A2017cv"].set_index("task").within_cluster_auroc
    ext = wc[wc["eval"].isin(SITE_ORDER)].copy()
    ext["drop"] = ext.within_cluster_auroc - ext.task.map(base)
    tasks = sorted(ext.task.unique())
    mat = []
    for task in tasks:
        mat.append([float(ext.loc[(ext.task == task) & (ext["eval"] == site), "drop"].iloc[0]) if len(ext.loc[(ext.task == task) & (ext["eval"] == site), "drop"]) else np.nan for site in SITE_ORDER])
    drop_df = pd.DataFrame(mat, index=tasks, columns=SITE_ORDER)
    write_figdata(drop_df.reset_index(names="task"), "fig2_within_clone_auroc_drop.csv")
    heatmap_panel(fig, axs[3], np.array(mat), tasks, SITE_ORDER, "d", "Mechanism signal degrades", DIV_CMAP, -0.16, 0.16,
                  "Within-clone ΔAUROC", fmt="+.2f", text_threshold=0.015)

    crs = read_csv("results/meta/clone_rate_stability.csv")
    crs = crs[crs.gran == "coarse"].copy()
    crs["task"] = [task_label(sp, dr) for sp, dr in zip(crs.species, crs.drug)]
    stability_tasks = []
    for pref in ["EC", "KP", "SA"]:
        stability_tasks += [t for t in sorted(crs.task.unique()) if t.startswith(pref)]
    cols = ["A2018", "C2018", "D2018"]
    mat = []
    for task in stability_tasks:
        row = []
        for site in cols:
            z = crs[(crs.task == task) & (crs.site == site)]
            row.append(float(z.wcorr.iloc[0]) if len(z) else np.nan)
        mat.append(row)
    stab_out = pd.DataFrame(mat, index=stability_tasks, columns=cols)
    write_figdata(stab_out.reset_index(names="task"), "fig2_clone_rate_stability.csv")
    heatmap_panel(fig, axs[4], np.array(mat), stability_tasks, cols, "e", "Clone resistance is locally unstable", DIV_CMAP, -0.8, 0.8,
                  "Weighted correlation", fmt="+.1f", text_threshold=0.08)

    sc = read_csv("results/meta/shift_correct.csv")
    b = sc[(sc.site == "B2018") & (sc.variant.isin(["raw", "shift+1"]))].copy()
    piv = b.pivot_table(index=["species", "drug"], columns="variant", values="auroc", aggfunc="first").dropna()
    piv["delta"] = piv["shift+1"] - piv["raw"]
    species_order = ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]
    drug_order = ["Ciprofloxacin", "Ceftriaxone", "Cefepime", "Ceftazidime", "Oxacillin", "Clindamycin"]
    mat = []
    for sp in species_order:
        row = []
        for dr in drug_order:
            row.append(float(piv.delta.loc[(sp, dr)]) if (sp, dr) in piv.index else np.nan)
        mat.append(row)
    shift_out = pd.DataFrame(mat, index=[SPECIES_SHORT[s] for s in species_order], columns=[DRUG_SHORT[d] for d in drug_order])
    write_figdata(shift_out.reset_index(names="species"), "fig2_shift_correction_delta.csv")
    heatmap_panel(fig, axs[5], np.array(mat), [SPECIES_SHORT[s] for s in species_order], [DRUG_SHORT[d] for d in drug_order],
                  "f", "B2018 naive m/z correction is unsafe", DIV_CMAP, -0.12, 0.12,
                  "Shift-corrected ΔAUROC", fmt="+.2f", text_threshold=0.015)

    save_figure(fig, str(FIGDIR / "fig2_transfer_failure_measurements"))


# -----------------------------------------------------------------------------
# Figure 4: adaptation performance.  All panels use lines/points with error bands.
# -----------------------------------------------------------------------------

def adaptation_cell_table():
    h = read_csv("results/pilots/hours_final_5seed.csv")
    cell = h.groupby(["species", "site", "task", "k", "method"], as_index=False)[["auroc", "ece", "brier"]].mean()
    return h, cell


def paired_delta(cell, value="auroc", sites=CROSS_SITES):
    x = cell[cell.site.isin(sites)]
    p = x.pivot_table(index=["species", "site", "task", "k"], columns="method", values=value).reset_index()
    for m in ["ft_sd", "ft_panel", "ft_panel_pl", "target_only"]:
        if m in p:
            p[m + "_delta"] = p[m] - p["zero"]
    return p


def figure3():
    h, cell = adaptation_cell_table()
    cross = cell[cell.site.isin(CROSS_SITES)].copy()
    delta = paired_delta(cell, "auroc", CROSS_SITES)
    write_figdata(cross, "fig3_seed_averaged_crosssite_metrics.csv")
    write_figdata(delta, "fig3_paired_auroc_deltas.csv")

    # Reference-scale gap closure uses the target-site clone-grouped CV estimate.
    # It is a scale reference, not a true oracle: the comparator is a within-site
    # single-task MLP trained with access to all target-site data.
    oracle_cg = read_csv("results/diag/oracle_cg.csv")
    closure_rows = []
    for k, sub in delta.groupby("k"):
        sub = sub.dropna(subset=["zero", "ft_panel"]).merge(oracle_cg, on=["task", "site"], how="inner")
        if len(sub):
            z = float(sub.zero.mean())
            a = float(sub.ft_panel.mean())
            o = float(sub.oracle_cg_auroc.mean())
            closure_rows.append({
                "k": int(k), "n_pairs": int(len(sub)), "zero": z, "adapted": a,
                "clone_grouped_reference": o,
                "macro_gap_closure": float((a - z) / (o - z)) if abs(o - z) > 1e-12 else np.nan,
            })
    write_figdata(pd.DataFrame(closure_rows), "fig3_gap_closure.csv")

    fig, axs = make_2x3(width=12.9, height=6.45)

    # a. Macro AUROC curves (hospital-balanced, matching Table 3).
    ax = axs[0]
    macro = site_balanced_macro(cross, "auroc")
    write_figdata(macro, "fig3_macro_auroc_site_balanced.csv")
    plot_macro_summary(ax, macro, ["zero", "target_only", "ft_sd", "ft_panel", "ft_panel_pl"], METHOD_COLORS, METHOD_LABELS)
    x_logk(ax)
    ax.set_ylim(0.565, 0.70)
    ax.set_ylabel("Cross-hospital macro AUROC")
    ax.legend(loc="lower right", ncol=1, fontsize=6.8)
    finish_panel(ax, "a", "Adaptation improves cross-hospital ranking")

    # b. Paired gains relative to zero-shot.
    ax = axs[1]
    rows = []
    for m in ["target_only", "ft_sd", "ft_panel", "ft_panel_pl"]:
        for k, sub in delta.groupby("k"):
            rows.append({"k": k, "method": m, "value": sub[m + "_delta"].mean(), "sem": sub[m + "_delta"].sem()})
    # Recompute SEM robustly through plot helper input format.
    dl = []
    for m in ["target_only", "ft_sd", "ft_panel", "ft_panel_pl"]:
        for k, sub in delta.groupby("k"):
            for v in sub[m + "_delta"].dropna().values:
                dl.append({"k": k, "method": m, "cell_delta": v})
    dl = pd.DataFrame(dl)
    # Collapse is unnecessary: one row per cell; use helper through a tiny summary frame.
    for m in ["target_only", "ft_sd", "ft_panel", "ft_panel_pl"]:
        xs, ys, ses = [], [], []
        for k in K_ORDER:
            vals = dl[(dl.method == m) & (dl.k == k)].cell_delta.values
            mn, se, n = mean_sem(vals)
            xs.append(k); ys.append(mn); ses.append(se)
        ax.plot(xs, ys, marker="o", color=METHOD_COLORS[m], linewidth=1.6, markersize=4.2, label=METHOD_LABELS[m])
        ax.fill_between(xs, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=METHOD_COLORS[m], alpha=0.15, linewidth=0)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    x_logk(ax)
    ax.set_ylabel("Paired ΔAUROC vs zero-shot")
    ax.set_ylim(-0.07, 0.065)
    finish_panel(ax, "b", "Gains increase with local evidence")

    # c. Species-specific gains of the final method.
    ax = axs[2]
    for sp in ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]:
        xs, ys, ses = [], [], []
        for k in K_ORDER:
            sub = delta[(delta.k == k) & (delta.species == sp)]
            mn, se, n = mean_sem(sub.ft_panel_delta.values)
            xs.append(k); ys.append(mn); ses.append(se)
        ax.plot(xs, ys, marker="o", color=SPECIES_COLORS[sp], linewidth=1.7, label=SPECIES_SHORT[sp])
        ax.fill_between(xs, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=SPECIES_COLORS[sp], alpha=0.16, linewidth=0)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    x_logk(ax)
    ax.set_ylabel("Panel FT + replay ΔAUROC")
    ax.legend(loc="upper left", title=None)
    finish_panel(ax, "c", "Benefit is consistent across species")

    # d. Same-hospital temporal transfer.
    ax = axs[3]
    temp = cell[cell.site == "A2018"].copy()
    long = temp.melt(id_vars=["species", "site", "task", "k", "method"], value_vars=["auroc"], var_name="metric", value_name="value")
    plot_xy_summary(ax, long, "k", "value", "method", ["zero", "target_only", "ft_panel"], METHOD_COLORS, METHOD_LABELS)
    x_logk(ax)
    ax.set_ylim(0.50, 0.70)
    ax.set_ylabel("Temporal macro AUROC (A2018)")
    finish_panel(ax, "d", "Within-hospital transfer needs less adaptation")

    # e. Fraction of positive cells.
    ax = axs[4]
    for m in ["ft_sd", "ft_panel", "ft_panel_pl"]:
        xs, ys, ses = [], [], []
        for k in K_ORDER:
            vals = delta[delta.k == k][m + "_delta"].dropna().values
            xs.append(k); ys.append(100 * np.mean(vals > 0)); ses.append(100 * np.sqrt(np.mean(vals > 0) * (1 - np.mean(vals > 0)) / len(vals)))
        ax.plot(xs, ys, marker="o", color=METHOD_COLORS[m], linewidth=1.6, label=METHOD_LABELS[m])
        ax.fill_between(xs, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=METHOD_COLORS[m], alpha=0.14, linewidth=0)
    ax.axhline(50, color="#555555", linewidth=0.8, linestyle="--")
    x_logk(ax)
    ax.set_ylim(35, 105)
    ax.set_ylabel("Positive cells (%)")
    ax.legend(loc="lower right", fontsize=6.8)
    finish_panel(ax, "e", "Benefits are broad, not driven by outliers")

    # f. Correct-site versus wrong-site adaptation control.
    ax = axs[5]
    cc = read_csv("results/pilots/crosssite_control.csv")
    cc = cc[cc.adapt_site.isin(CROSS_SITES) & cc.eval_site.isin(CROSS_SITES)].copy()
    species_order = ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]
    x = np.arange(len(species_order))
    endpoint_labels = []
    for same, color, label in [(1, PALETTE["teal"], "Correct-site"), (0, PALETTE["rust"], "Wrong-site")]:
        ys, es = [], []
        for sp in species_order:
            vals = cc[(cc.species == sp) & (cc.same_site == same)].delta.values
            mn, se, n = mean_sem(vals)
            ys.append(mn); es.append(se)
        ax.errorbar(x, ys, yerr=es, marker="o", linewidth=1.6, capsize=2.5, color=color)
        endpoint_labels.append((ys[-1], color, label))
    for yv, color, label in endpoint_labels:
        ax.text(2.10, yv, label, color=color, va="center", ha="left", fontsize=7.2, fontweight="bold")
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, [SPECIES_SHORT[s] for s in species_order])
    ax.set_xlim(-0.25, 2.72)
    ax.set_ylabel("Adaptation ΔAUROC (k=100)")
    finish_panel(ax, "f", "Adaptation is site-specific")

    save_figure(fig, str(FIGDIR / "fig3_adaptation_performance"))


# -----------------------------------------------------------------------------
# Figure 5: calibration.  Reliability curves and line-based metric summaries.
# -----------------------------------------------------------------------------

def reliability_curve(y, p, bins=8):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        if m.sum():
            rows.append((float(np.mean(p[m])), float(np.mean(y[m])), int(m.sum())))
    return pd.DataFrame(rows, columns=["pred", "observed", "n"])


def quantile_reliability(y, p, bins=5):
    z = pd.DataFrame({"y": y, "p": p})
    z["bin"] = pd.qcut(z.p, q=bins, duplicates="drop")
    out = z.groupby("bin", observed=True).agg(pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    out["se"] = np.sqrt(out.observed * (1 - out.observed) / out.n)
    return out


def smooth_calibration(y, p, nboot=120, frac=0.65, seed=0):
    """LOWESS calibration curve with a bootstrap envelope.

    The small representative cohorts make ordinary equal-width reliability
    curves dominated by sparse-bin noise.  LOWESS preserves the empirical
    pre/post-adaptation relationship without fitting a recalibration model.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    y, p = y[order], p[order]
    grid = np.linspace(0, 1, 141)

    def one_curve(yy, pp):
        z = lowess(yy, pp, frac=frac, it=0, return_sorted=True)
        vals = np.interp(grid, z[:, 0], z[:, 1], left=np.nan, right=np.nan)
        return np.clip(vals, 0, 1)

    base = one_curve(y, p)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(nboot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2 or len(np.unique(p[idx])) < 8:
            continue
        try:
            boots.append(one_curve(y[idx], p[idx]))
        except Exception:
            pass
    if len(boots) >= 10:
        arr = np.vstack(boots)
        lo = np.nanpercentile(arr, 2.5, axis=0)
        hi = np.nanpercentile(arr, 97.5, axis=0)
    else:
        lo = hi = base
    return grid, base, lo, hi


def figure4_calibration():
    h, cell = adaptation_cell_table()
    cross = cell[cell.site.isin(CROSS_SITES)].copy()
    fig, axs = make_2x3(width=12.9, height=6.45)
    # a-c. Paired calibration-error slopegraphs at the clinically relevant k=50 budget.
    # Thin lines are task-site cells (seed-averaged); the thick line is the species mean.
    ece50 = cross[cross.k == 50].pivot_table(
        index=["species", "site", "task"], columns="method", values="ece"
    ).dropna(subset=["zero", "ft_panel"])
    write_figdata(ece50.reset_index(), "fig4_paired_ece_k50.csv")
    species_panels = [
        ("Escherichia coli", "EC calibration error falls across cells"),
        ("Klebsiella pneumoniae", "KP calibration error falls across cells"),
        ("Staphylococcus aureus", "SA calibration error falls across cells"),
    ]
    for ax, (sp, title), letter in zip(axs[:3], species_panels, "abc"):
        sub = ece50.xs(sp, level="species").sort_values("zero")
        for (_, row) in sub.iterrows():
            decrease = row.ft_panel <= row.zero
            ax.plot([0, 1], [row.zero, row.ft_panel], color=PALETTE["teal"] if decrease else PALETTE["rust"],
                    linewidth=0.9, alpha=0.38, zorder=2)
            ax.scatter([0, 1], [row.zero, row.ft_panel], s=8,
                       color=PALETTE["teal"] if decrease else PALETTE["rust"], alpha=0.5, zorder=2)
        mz, ma = sub.zero.mean(), sub.ft_panel.mean()
        sez = sub.zero.sem(); sea = sub.ft_panel.sem()
        ax.errorbar([0, 1], [mz, ma], yerr=[sez, sea], color="#222222", marker="o", markersize=5.0,
                    linewidth=2.0, capsize=3.0, zorder=4)
        frac = np.mean(sub.ft_panel < sub.zero)
        ax.text(0.03, 0.95, f"mean {mz:.2f} → {ma:.2f}\n{int(round(frac * len(sub)))}/{len(sub)} cells lower",
                transform=ax.transAxes, va="top", fontsize=7.2)
        ax.set_xlim(-0.18, 1.18)
        ax.set_xticks([0, 1], ["Zero-shot", "Adapted"])
        ax.set_ylim(0, 0.32)
        ax.set_ylabel("ECE at k=50")
        finish_panel(ax, letter, title)

    # d/e. Calibration metric dose response across the full cross-hospital grid.
    for ax, metric, letter, title, ylab in [
        (axs[3], "ece", "d", "Calibration error falls with adaptation", "ECE (lower is better)"),
        (axs[4], "brier", "e", "Probability accuracy improves in parallel", "Brier score (lower is better)"),
    ]:
        macro = site_balanced_macro(cross, metric)
        write_figdata(macro, f"fig4_macro_{metric}_site_balanced.csv")
        plot_macro_summary(ax, macro, ["zero", "target_only", "ft_panel", "ft_panel_pl"], METHOD_COLORS, METHOD_LABELS)
        x_logk(ax)
        ax.set_ylabel(ylab)
        finish_panel(ax, letter, title)
    axs[3].legend(loc="upper right", fontsize=6.8)

    # f. Species-specific ECE reduction of the final method.
    ax = axs[5]
    deldf = paired_delta(cell, "ece", CROSS_SITES)
    deldf["reduction"] = -deldf["ft_panel_delta"]  # positive means lower ECE after adaptation
    for sp in ["Escherichia coli", "Klebsiella pneumoniae", "Staphylococcus aureus"]:
        xs, ys, ses = [], [], []
        for k in K_ORDER:
            vals = deldf[(deldf.k == k) & (deldf.species == sp)].reduction.values
            mn, se, n = mean_sem(vals)
            xs.append(k); ys.append(mn); ses.append(se)
        ax.plot(xs, ys, marker="o", color=SPECIES_COLORS[sp], linewidth=1.7, label=SPECIES_SHORT[sp])
        ax.fill_between(xs, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), color=SPECIES_COLORS[sp], alpha=0.15, linewidth=0)
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    x_logk(ax)
    ax.set_ylabel("ECE reduction (zero − adapted)")
    ax.legend(loc="upper left")
    finish_panel(ax, "f", "Calibration repair spans species")

    save_figure(fig, str(FIGDIR / "fig4_calibration"))


# -----------------------------------------------------------------------------
# Figure 6: decomposition.  All panels use dot/forest/strip representations.
# -----------------------------------------------------------------------------

def forest_rows(ax, rows, xlabel, xlim=None, row_colors=None):
    yy = np.arange(len(rows))[::-1]
    for y, row, color in zip(yy, rows, row_colors or [PALETTE["teal"]] * len(rows)):
        lo, hi = row["lo"], row["hi"]
        ax.plot([lo, hi], [y, y], color=color, linewidth=1.4, alpha=0.75, zorder=2)
        ax.scatter([row["mean"]], [y], s=46, color=color, edgecolor="black", linewidth=0.5, zorder=3)
    ax.axvline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_yticks(yy, [r["label"] for r in rows])
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    return yy


def ci_row(label, values, color=None, exact=None):
    if exact is not None:
        return {"label": label, "mean": exact, "lo": exact, "hi": exact, "n": 0}
    m, lo, hi = bootstrap_mean_ci(values, seed=42)
    return {"label": label, "mean": m, "lo": lo, "hi": hi, "n": len(values)}


def figure5_decomposition():
    fig, axs = make_2x3(width=12.9, height=6.45)

    # Shared source data.
    h, cell = adaptation_cell_table()
    cross = cell[cell.site.isin(CROSS_SITES)].copy()
    pcell = cross.pivot_table(index=["species", "site", "task", "k"], columns="method", values="auroc").reset_index()
    p200 = pcell[pcell.k == 200].dropna(subset=["zero", "ft_panel", "target_only"])
    clu = read_csv("results/meta/cluster_oracle_strict.csv")
    clu_cross = clu[clu.site.isin(CROSS_SITES)].copy()

    # Same-split mechanism controls, seed-averaged per task-site.
    main = read_csv("results/pilots/hours_final_5seed.csv")
    main = main[main.site.isin(CROSS_SITES)]
    mainc = main.groupby(["task", "site", "k", "method"], as_index=False).auroc.mean()
    mainp = mainc.pivot_table(index=["task", "site", "k"], columns="method", values="auroc").reset_index()
    mech = read_csv("results/pilots/mechanism_same_split.csv")
    mech = mech[mech.site.isin(CROSS_SITES)]
    mechc = mech.groupby(["task", "site", "k", "method"], as_index=False).auroc.mean()
    mechp = mechc.pivot_table(index=["task", "site", "k"], columns="method", values="auroc").reset_index()
    mechp = mechp.merge(mainp[["task", "site", "k", "ft_panel"]].rename(columns={"ft_panel": "full_ft"}),
                        on=["task", "site", "k"], how="left")
    m200 = mechp[mechp.k == 200].dropna(subset=["zero", "full_ft"])

    # a. Headline decomposition.
    rows = [
        ci_row("Constant prior shift", None, exact=0.0),
        ci_row("Lineage-ecology oracle", clu_cross.delta.values),
        ci_row("Frozen features + XGB", (m200.frozen_xgb - m200.zero).values),
        ci_row("Local-only training", (p200.target_only - p200.zero).values),
        ci_row("Full adaptation", (m200.full_ft - m200.zero).values),
    ]
    colors = [PALETTE["grey"], PALETTE["sage"], PALETTE["blue"], PALETTE["ochre"], PALETTE["teal"]]
    write_figdata(pd.DataFrame(rows), "fig5_mechanism_decomposition_summary.csv")
    ax = axs[0]
    forest_rows(ax, rows, "AUROC gain vs zero-shot (k=200)", xlim=(-0.012, 0.082), row_colors=colors)
    finish_panel(ax, "a", "Full adaptation exceeds simpler routes")

    # b. Strict cluster oracle remains near zero.
    ax = axs[1]
    for xi, site in enumerate(CROSS_SITES):
        vals = clu_cross[clu_cross.site == site].delta.values
        xj = jitter_positions(len(vals), xi, width=0.14, seed=29)
        ax.scatter(xj, vals, s=18, color=[PALETTE["blue"], PALETTE["green"], PALETTE["ochre"]][xi], alpha=0.75, edgecolor="none")
        ax.scatter([xi], [np.mean(vals)], marker="D", s=45, color="black")
    ax.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(CROSS_SITES)), CROSS_SITES)
    ax.set_ylabel("Cluster-oracle ΔAUROC")
    finish_panel(ax, "b", "Lineage ecology has little to infer")

    # c. Same-split controls at k=200.
    rows = [
        ci_row("Frozen features + XGB", (m200.frozen_xgb - m200.zero).values),
        ci_row("Input gate", (m200.gate - m200.zero).values),
        ci_row("Gate + head", (m200.gate_head - m200.zero).values),
        ci_row("Full adaptation", (m200.full_ft - m200.zero).values),
    ]
    ax = axs[2]
    forest_rows(ax, rows, "ΔAUROC vs zero-shot (k=200)", xlim=(-0.006, 0.078),
                row_colors=[PALETTE["blue"], PALETTE["purple"], PALETTE["ochre"], PALETTE["teal"]])
    finish_panel(ax, "c", "Simpler routes recover only part of the gain")

    # d. Low-degree input gating cannot replace full fine-tuning (same split).
    rows = []
    for k in [50, 200]:
        sub = mechp[mechp.k == k].dropna(subset=["full_ft", "gate"])
        rows.append(ci_row(f"Gate · k={k}", (sub.gate - sub.full_ft).values))
        rows.append(ci_row(f"Gate+head · k={k}", (sub.gate_head - sub.full_ft).values))
    ax = axs[3]
    forest_rows(ax, rows, "ΔAUROC vs full adaptation", xlim=(-0.09, 0.006),
                row_colors=[PALETTE["blue"], PALETTE["cyan"], PALETTE["teal"], PALETTE["green"]])
    finish_panel(ax, "d", "Parameter-efficient gates underperform")

    # e. Meta-learned in-context adaptation.
    rows = []
    for fn, label, color in [
        ("icl_Escherichia_coli_smoke20k.csv", "Real labels", PALETTE["rust"]),
        ("icl_Escherichia_coli_synthv2.csv", "Synthetic ecology", PALETTE["blue"]),
    ]:
        d = read_csv(f"results/meta/{fn}")
        x = d[d.site.isin(CROSS_SITES)].copy()
        rows.append(ci_row(label, (x.auroc_icl - x.auroc_zero).values))
        # Also retain cluster-only reference from the first file once.
    d = read_csv("results/meta/icl_Escherichia_coli_smoke20k.csv")
    x = d[d.site.isin(CROSS_SITES)].copy()
    rows.append(ci_row("Cluster only", (x.auroc_clu - x.auroc_zero).values))
    ax = axs[4]
    forest_rows(ax, rows, "ΔAUROC vs zero-shot", xlim=(-0.18, 0.025), row_colors=[PALETTE["rust"], PALETTE["blue"], PALETTE["sage"]])
    finish_panel(ax, "e", "In-context adaptation underperforms")

    # f. Saliency is preserved while weights move.
    ax = axs[5]
    summary = pd.read_csv(Path(ROOT) / "results/paper_exhibits/representative_adaptation/summary.csv")
    write_figdata(summary, "fig5_representative_saliency_summary.csv")
    labels = summary.task + " · " + summary.site.str.replace("2018", "", regex=False)
    yy = np.arange(len(summary))[::-1]
    ax.hlines(yy, summary.saliency_top20_overlap, summary.saliency_pearson, color="#C3C3C3", linewidth=1.2, zorder=1)
    ax.scatter(summary.saliency_pearson, yy, s=48, color=PALETTE["teal"], label="Pearson correlation", zorder=3)
    ax.scatter(summary.saliency_top20_overlap, yy, s=43, color=PALETTE["ochre"], label="Top-20% bin overlap", zorder=3)
    ax.set_yticks(yy, labels)
    ax.set_xlim(0.70, 1.0)
    ax.set_xlabel("Pre/post-adaptation similarity")
    ax.legend(loc="upper left")
    finish_panel(ax, "f", "Adaptation largely preserves spectral evidence")

    save_figure(fig, str(FIGDIR / "fig5_adaptation_decomposition"))


def official_zero_shot_split_audit():
    """Audit experiment-specific ZeroShotAMR split membership by hospital-year.

    This is distinct from the original DRIAMS random train/validation/test
    partition shown in Figure 1a.  The official transfer experiments are
    hospital-separated by construction: training and validation isolates come
    from the source hospital-year, whereas test isolates come from the target
    hospital-year.  The long-format audit is stored as figure intermediate
    data so that this distinction remains machine-checkable.
    """
    meta = pd.read_csv(Path(ROOT) / "data/metadata/DRIAMS_5folds_trainTestVal.csv", usecols=["sample_id", "dataset_year"], low_memory=False)
    meta["base_sample_id"] = meta.sample_id.str.replace(r"_MALDI\d+$", "", regex=True)
    exact_map = meta.drop_duplicates("sample_id").set_index("sample_id").dataset_year.to_dict()
    base_map = meta.drop_duplicates("base_sample_id").set_index("base_sample_id").dataset_year.to_dict()
    rows = []
    exp_root = Path(ROOT) / "results/official_zsamr/experiments"
    for exp_dir in sorted(p for p in exp_root.iterdir() if p.is_dir()):
        split_path = exp_dir / "data_splits.csv"
        if not split_path.exists():
            continue
        df = pd.read_csv(split_path)
        df["base_sample_id"] = df.sample_id.str.replace(r"_MALDI\d+$", "", regex=True)
        df["dataset_year"] = df.sample_id.map(exact_map).fillna(df.base_sample_id.map(base_map))
        for split, g in df.groupby("Set"):
            for site, h in g.groupby("dataset_year", dropna=False):
                rows.append({
                    "experiment": exp_dir.name,
                    "split": split,
                    "dataset_year": site,
                    "n_rows": len(h),
                    "n_unique_samples": h.base_sample_id.nunique(),
                    "metadata_match_rate": float(g.dataset_year.notna().mean()),
                })
    out = pd.DataFrame(rows)
    write_figdata(out, "fig1_zero_shot_split_audit.csv")
    return out


def main():
    set_paper_style()
    official_zero_shot_split_audit()
    figure1()
    figure2()
    figure3()
    figure4_calibration()
    figure5_decomposition()
    print(f"wrote figures to {FIGDIR}")
    print(f"wrote intermediate data to {DATAOUT}")


if __name__ == "__main__":
    main()
