"""Build publication-ready tables T1-T3 for the Chinese manuscript.

T1 is a curated literature/protocol table.  T2 and T3 are computed directly from
stored experiment artifacts so every number can be regenerated.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "paper"))

import numpy as np
import pandas as pd

from exhibit_utils import bootstrap_mean_ci

OUT = Path(ROOT) / "paper" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
CROSS_SITES = ["B2018", "C2018", "D2018"]


def read_csv(rel):
    return pd.read_csv(Path(ROOT) / rel)


def write_markdown_table(df, path, float_cols=None):
    float_cols = float_cols or []
    lines = []
    lines.append("| " + " | ".join(df.columns) + " |")
    lines.append("|" + "|".join(["---"] * len(df.columns)) + "|")
    for _, row in df.iterrows():
        vals = []
        for col in df.columns:
            v = row[col]
            if col in float_cols and pd.notna(v):
                fv = float(v)
                if fv == 0.0:
                    vals.append("0.000")
                elif abs(fv) < 0.01:
                    vals.append(f"{fv:.4f}")
                else:
                    vals.append(f"{fv:.3f}")
            elif pd.isna(v):
                vals.append("—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def table1():
    rows = [
        {
            "Study": "Weis et al. 2022 [3]",
            "Prediction unit": "Species–drug classifiers",
            "Primary evaluation": "Random train/test validation; within-DRIAMS development",
            "Cross-hospital design": "Exploratory site transfer; not a systematic zero-shot grid",
            "Metric view": "Task-specific AUROC/AUPRC",
            "Public code": "Yes",
            "Protocol issue addressed here": "Random or weakly grouped validation can overstate deployment performance",
        },
        {
            "Study": "Astudillo et al. 2024 [4]",
            "Prediction unit": "Multi-label species–drug outputs",
            "Primary evaluation": "Internal validation with external-site validation on selected DRIAMS cohorts",
            "Cross-hospital design": "External validation, but no systematic local-label budget",
            "Metric view": "Primarily weighted F1 and multi-label summaries; not directly comparable with AUROC",
            "Public code": "Yes",
            "Protocol issue addressed here": "External validation does not by itself separate spectra, lineage, and resistance-ecology shift",
        },
        {
            "Study": "De Waele et al. 2024 [7]",
            "Prediction unit": "Dual-branch drug recommender",
            "Primary evaluation": "Temporal split within DRIAMS-A",
            "Cross-hospital design": "Fine-tuning to other hospitals using local training data",
            "Metric view": "Label-matrix performance and recommender-style summaries",
            "Public code": "Yes",
            "Protocol issue addressed here": "Adaptation is demonstrated, but not under a small, clinically explicit validation-isolate budget",
        },
        {
            "Study": "Duroux et al. 2026 [5]",
            "Prediction unit": "Joint antimicrobial–spectrum pair classifier",
            "Primary evaluation": "Hospital zero-shot split using 2018 data",
            "Cross-hospital design": "Train on one hospital; test on unseen hospitals",
            "Metric view": "AUPRC, balanced accuracy, and MCC reported for the joint antimicrobial–spectrum prediction task rather than a per-species–drug deployment grid; AUROC is re-scored here only for comparability",
            "Public code": "Yes",
            "Protocol issue addressed here": "Aggregate metrics mask per-species–drug failure; official outputs are re-scored here per task",
        },
        {
            "Study": "Aro-Sati et al. 2026 [6]",
            "Prediction unit": "Multi-label CNN / pseudo-labeling framework",
            "Primary evaluation": "DRIAMS-A validation followed by transfer analyses on DRIAMS-B/C/D",
            "Cross-hospital design": "Zero-shot, frozen-backbone, and warm-start transfer; exact preprocessing/filtering are difficult to audit",
            "Metric view": "Task-level AUROC/AUPRC plus multi-label summaries",
            "Public code": "No public implementation found",
            "Protocol issue addressed here": "Claims cannot yet be independently reproduced; therefore treated conservatively in this manuscript",
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table1_protocol_comparison.csv", index=False)
    write_markdown_table(df, OUT / "table1_protocol_comparison.md")
    return df


def parse_landscape():
    rows = []
    for line in (Path(ROOT) / "results/baselines/landscape.md").read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "---" in line or "Family" in line:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) != 5:
            continue
        fam, method, indomain, external, external_auprc = parts
        try:
            indomain_v = float(indomain) if indomain not in ("-", "—") else np.nan
            external_v = float(external)
            external_ap = float(external_auprc)
        except ValueError:
            continue
        display = {"GROUPDRO": "GroupDRO", "MIXSTYLE": "MixStyle", "CAT": "CatBoost", "LGBM": "LightGBM",
                   "ZeroShotAMR ResMLP": "ZeroShotAMR MAE–Morgan ResMLP"}.get(method, method)
        rows.append({
            "Family": fam,
            "Method": display,
            "In-domain A2017 AUROC": indomain_v,
            "Cross-hospital macro AUROC": external_v,
            "Cross-hospital macro AUPRC": external_ap,
            "External rank": np.nan,
        })
    df = pd.DataFrame(rows).sort_values("Cross-hospital macro AUROC", ascending=False).reset_index(drop=True)
    df["External rank"] = np.arange(1, len(df) + 1)
    return df[["External rank", "Family", "Method", "In-domain A2017 AUROC",
               "Cross-hospital macro AUROC", "Cross-hospital macro AUPRC"]]


def table2():
    df = parse_landscape()
    df.to_csv(OUT / "table2_zero_shot_baselines.csv", index=False)
    write_markdown_table(df, OUT / "table2_zero_shot_baselines.md",
                         float_cols=["In-domain A2017 AUROC", "Cross-hospital macro AUROC",
                                     "Cross-hospital macro AUPRC"])
    return df


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    m, lo, hi = bootstrap_mean_ci(values, seed=123)
    return {
        "Mean ΔAUROC": m,
        "CI low": lo,
        "CI high": hi,
        "N": len(values),
        "Positive fraction": float(np.mean(values > 0)) if len(values) else np.nan,
    }


def control_row(experiment, comparison, cohort, budget, values, note):
    s = summarize(values)
    return {
        "Experiment": experiment,
        "Comparison": comparison,
        "Cohort": cohort,
        "Budget": budget,
        **s,
        "Interpretation": note,
    }


def paired_values(df, base, other, k, value="auroc"):
    g = (df[df.k == k].groupby(["task", "site", "method"])[value].mean().unstack())
    g = g.dropna(subset=[base, other])
    return (g[other] - g[base]).values


def table_adaptation():
    """Inline Table 3: primary dose-response + full component ablation."""
    from scipy.stats import wilcoxon
    h = read_csv("results/pilots/hours_final_5seed.csv")
    nr = read_csv("results/pilots/hours_noreplay.csv")
    h = h[h.site.isin(CROSS_SITES)]
    nr = nr[nr.site.isin(CROSS_SITES)]
    both = pd.concat([h, nr], ignore_index=True)

    def macro(d, val="auroc"):
        return float(d.groupby(["site", "task"])[val].mean().groupby("site").mean().mean())

    rows = []
    for k in [25, 50, 200]:
        z = h[(h.k == k) & (h.method == "zero") & h.site.isin(CROSS_SITES)]
        a = h[(h.k == k) & (h.method == "ft_panel") & h.site.isin(CROSS_SITES)]
        vals = paired_values(h[h.site.isin(CROSS_SITES)], "zero", "ft_panel", k)
        m, lo, hi = bootstrap_mean_ci(vals, seed=123)
        rows.append({"Panel": "A. 剂量-反应", "k": k,
                     "Zero-shot AUROC": macro(z), "Adapted AUROC": macro(a),
                     "ΔAUROC": m, "CI low": lo, "CI high": hi,
                     "Positive": f"{int((vals > 0).sum())}/{len(vals)}",
                     "p": wilcoxon(vals).pvalue,
                     "Zero-shot AUPRC": macro(z, "auprc"), "Adapted AUPRC": macro(a, "auprc")})
    pd.DataFrame(rows).to_csv(OUT / "table3a_dose_response.csv", index=False)
    write_markdown_table(
        pd.DataFrame(rows).drop(columns=["Panel"]),
        OUT / "table3a_dose_response.md",
        float_cols=["Zero-shot AUROC", "Adapted AUROC", "ΔAUROC", "CI low", "CI high",
                    "Zero-shot AUPRC", "Adapted AUPRC", "p"])

    abl = []
    for k in [25, 50, 200]:
        for method, label in [("zero", "Zero-shot"), ("ft_panel_noreplay", "Panel FT (no replay)"),
                              ("ft_panel", "Panel FT + replay"),
                              ("ft_panel_pl", "Panel FT + replay + PL")]:
            if method == "zero":
                d = both[(both.k == k) & (both.method == "zero")]
                abl.append({"k": k, "Configuration": label, "Macro AUROC": macro(d),
                            "ΔAUROC": 0.0, "CI low": np.nan, "CI high": np.nan, "Positive": "—"})
            elif method == "ft_panel_noreplay":
                d = nr[(nr.k == k) & (nr.method == "ft_panel")]
                # paired against main-grid zero with the same split
                comb = pd.concat([both[(both.k == k) & (both.method == "zero")], d], ignore_index=True)
                vals = paired_values(comb, "zero", "ft_panel", k)
                m, lo, hi = bootstrap_mean_ci(vals, seed=123)
                abl.append({"k": k, "Configuration": label, "Macro AUROC": macro(d), "ΔAUROC": m,
                            "CI low": lo, "CI high": hi, "Positive": f"{int((vals > 0).sum())}/{len(vals)}"})
            else:
                d = h[(h.k == k) & (h.method == method)]
                vals = paired_values(h, "zero", method, k)
                m, lo, hi = bootstrap_mean_ci(vals, seed=123)
                abl.append({"k": k, "Configuration": label, "Macro AUROC": macro(d), "ΔAUROC": m,
                            "CI low": lo, "CI high": hi, "Positive": f"{int((vals > 0).sum())}/{len(vals)}"})
    pd.DataFrame(abl).to_csv(OUT / "table3b_component_ablation.csv", index=False)
    write_markdown_table(pd.DataFrame(abl), OUT / "table3b_component_ablation.md",
                         float_cols=["Macro AUROC", "ΔAUROC", "CI low", "CI high"])
    return pd.DataFrame(rows), pd.DataFrame(abl)


def table3():
    from scipy.stats import wilcoxon
    rows = []

    contam = read_csv("results/diag/contamination.csv").dropna()
    rows.append(control_row(
        "Evaluation hygiene", "Site-contaminated vs honest", "9 tasks × 4 cohorts (B/C/D cross-hospital + A2018 temporal)", "—",
        (contam.contaminated - contam.proper).values,
        "Leakage inflates performance systematically",
    ))

    cc = read_csv("results/pilots/crosssite_control.csv")
    cc = cc[cc.adapt_site.isin(CROSS_SITES) & cc.eval_site.isin(CROSS_SITES)].copy()
    rows.append(control_row(
        "Site-label specificity", "Correct-site adaptation vs zero-shot", "Cross-hospital tasks", "k=100",
        cc[cc.same_site == 1].delta.values,
        "Positive; adaptation captures local information",
    ))
    rows.append(control_row(
        "Site-label specificity", "Wrong-site adaptation vs zero-shot", "Cross-hospital tasks", "k=100",
        cc[cc.same_site == 0].delta.values,
        "Near zero/negative; gain is not generic extra training",
    ))
    key = ["species", "drug", "task", "eval_site", "seed"]
    correct = cc[cc.same_site == 1].set_index(key)
    wrong_mean = cc[cc.same_site == 0].groupby(key).delta.mean().rename("wrong_delta")
    paired_cc = correct.join(wrong_mean, how="inner")
    rows.append(control_row(
        "Site-label specificity", "Correct-site vs mean wrong-site adaptation", "Paired task/eval-site/seed cells", "k=100",
        (paired_cc.delta - paired_cc.wrong_delta).values,
        "Directly paired evidence that adaptation is site-specific",
    ))

    h = read_csv("results/pilots/hours_final_5seed.csv")
    h = h[h.site.isin(CROSS_SITES)]
    hc = h.groupby(["species", "site", "task", "k", "method"], as_index=False).auroc.mean()
    piv = hc.pivot_table(index=["species", "site", "task", "k"], columns="method", values="auroc").reset_index()
    for k in [25, 50, 200]:
        x = piv[piv.k == k].dropna(subset=["zero", "ft_panel"])
        rows.append(control_row(
            "Local adaptation", "Panel FT + replay vs zero-shot", "Cross-hospital macro grid", f"k={k}",
            (x.ft_panel - x.zero).values,
            "Primary deployment result (no pseudo-labels)",
        ))
    x = piv[piv.k == 200].dropna(subset=["zero", "target_only"])
    rows.append(control_row(
        "Source-knowledge value", "Local-only training vs zero-shot", "Cross-hospital macro grid", "k=200",
        (x.target_only - x.zero).values,
        "Positive but smaller than source-conditioned adaptation",
    ))

    rev = read_csv("results/pilots/hours_reverse_d2018.csv")
    rev = rev[rev.site.isin(["A2018", "B2018", "C2018"])]
    revc = rev.groupby(["task", "site", "k", "method"], as_index=False).auroc.mean()
    rpiv = revc.pivot_table(index=["task", "site", "k"], columns="method", values="auroc").reset_index()
    for k in [50, 200]:
        x = rpiv[rpiv.k == k].dropna(subset=["zero", "ft_panel"])
        rows.append(control_row(
            "Source generality", "Panel FT + replay vs zero-shot", "D2018 → A/B/C2018 (reverse direction)", f"k={k}",
            (x.ft_panel - x.zero).values,
            "Reverse-direction transfer reproduces the same platform",
        ))

    # Cluster-clustered validation sampling (outbreak-like arrival order).
    cs = read_csv("results/pilots/hours_clustersample.csv")
    cs = cs[cs.site.isin(CROSS_SITES)]
    z = h[h.method == "zero"][["task", "site", "k", "seed", "method", "auroc"]]
    comb = pd.concat([z, cs[["task", "site", "k", "seed", "method", "auroc"]]], ignore_index=True)
    for k in [50, 200]:
        g = comb[comb.k == k].groupby(["task", "site", "method"]).auroc.mean().unstack().dropna(subset=["zero", "ft_panel"])
        rows.append(control_row(
            "Validation sampling robustness", "Cluster-sampled validation vs zero-shot",
            "Cross-hospital macro grid", f"k={k}",
            (g.ft_panel - g.zero).values,
            "Gains persist when validation isolates are drawn as spectral clusters",
        ))

    mech = read_csv("results/pilots/mechanism_same_split.csv")
    mech = mech[mech.site.isin(CROSS_SITES)]
    ft = h[h.method == "ft_panel"][["task", "site", "k", "seed", "method", "auroc"]]
    mech = pd.concat([mech[["task", "site", "k", "seed", "method", "auroc"]], ft], ignore_index=True)
    for k in [50, 200]:
        for m, label in [("frozen_xgb", "Frozen-feature XGB vs full FT"),
                         ("gate", "Input gate only vs full FT"),
                         ("gate_head", "Input gate + head vs full FT")]:
            g = mech[mech.k == k].groupby(["task", "site", "method"]).auroc.mean().unstack().dropna(subset=["ft_panel", m])
            rows.append(control_row(
                "Mechanism decomposition (paired split)", label, "Same 40/60 split as main grid", f"k={k}",
                (g[m] - g.ft_panel).values,
                "Significantly below full adaptation under identical split",
            ))
    for k in [50, 200]:
        g = mech[mech.k == k].groupby(["task", "site", "method"]).auroc.mean().unstack().dropna(subset=["zero", "frozen_xgb"])
        rows.append(control_row(
            "Mechanism decomposition (paired split)", "Frozen-feature XGB vs zero-shot", "Same 40/60 split as main grid", f"k={k}",
            (g.frozen_xgb - g.zero).values,
            "Recovers only part of the full-adaptation gain",
        ))

    for fn, label in [
        ("icl_Escherichia_coli_smoke20k.csv", "Real-label ICL episodes"),
        ("icl_Escherichia_coli_synthv2.csv", "Synthetic-ecology ICL episodes"),
    ]:
        d = read_csv(f"results/meta/{fn}")
        x = d[d.site.isin(CROSS_SITES)].copy()
        rows.append(control_row(
            "Meta-learning (EC, A2017 source)", f"{label} vs zero-shot", "EC cross-hospital tasks", "k=10–200",
            (x.auroc_icl - x.auroc_zero).values,
            "No practical recovery; limited to one source hospital",
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "table4_control_experiments.csv", index=False)
    write_markdown_table(
        df,
        OUT / "table4_control_experiments.md",
        float_cols=["Mean ΔAUROC", "CI low", "CI high", "Positive fraction"],
    )
    return df


def table5():
    """Clinical operating characteristics at fixed-0.5 and validation-Youden thresholds."""
    d = read_csv("results/paper_exhibits/revision/clinical_metrics.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append({"k": int(r.k), "Method": "LocalAMR" if r.method == "ft_panel" else "Zero-shot",
                     "Threshold": "validation Youden", "Sensitivity": r.sens, "Specificity": r.spec,
                     "PPV": r.ppv, "VME rate": r.vme, "ME rate": r.me})
        rows.append({"k": int(r.k), "Method": "LocalAMR" if r.method == "ft_panel" else "Zero-shot",
                     "Threshold": "fixed 0.5", "Sensitivity": r.sens05, "Specificity": r.spec05,
                     "PPV": r.ppv05, "VME rate": r.vme05, "ME rate": r.me05})
    df = pd.DataFrame(rows).sort_values(["k", "Method", "Threshold"])
    df.to_csv(OUT / "table5_clinical_operating_characteristics.csv", index=False)
    write_markdown_table(df, OUT / "table5_clinical_operating_characteristics.md",
                         float_cols=["Sensitivity", "Specificity", "PPV", "VME rate", "ME rate"])
    return df


def write_index():
    text = """# 表格文件说明

- `table1_protocol_comparison.md/csv`：已发表研究的评测协议对照。表内文献编号已按正文首次引用顺序同步。
- `table2_zero_shot_baselines.csv/md`：诚实去污染协议下 9 个核心物种–药物任务面板的无目标标签、严格跨院外部宏平均 AUROC 与 AUPRC，直接由 `results/baselines/landscape.md` 结构化生成；外部宏平均仅使用 B2018、C2018、D2018，并先在每个站点内对可评估任务等权平均、再对三个站点等权平均。院内数值只作描述性参考且口径不完全同质：经典模型与单任务 MLP/ResMLP 使用随机 5 折交叉验证，内部 MT-MLP 使用单次 10% 菌株级验证集，ZeroShotAMR 行使用定制划分中的固定 A2017 测试子集。领域泛化方法使用 A2016+A2017 两个源环境，DANN/CORAL 使用目标任务的无标签评测光谱进行无监督训练，TENT/T3A 在同一批无标签评测光谱上进行转导式测试时适应；四者均不使用目标标签，因此该表不是所有方法均为严格 zero-spectra 意义的 zero-shot 对比。ZeroShotAMR ResMLP 是官方仓库 MAE 光谱表示 + Morgan 药物指纹配置在本文 A2017 定制迁移划分下的统一 20 轮上限重跑；另列出原始分箱光谱替换的敏感性行（参数量约 2.18 亿，非等参数对照）。分发 MAE 矩阵跨年份潜在空间一致性未获支持，因此该行只代表公开发布实现；目标年份约 80% 的光谱曾以无标签形式参与该年份 MAE 拟合，因此该行也不是严格零光谱输入意义下的 zero-shot。
- `table3a_dose_response.csv/md` 与 `table3b_component_ablation.csv/md`：正文表 3 的两个面板。面板 A 为无伪标签主配方的剂量–反应结果（含 AUPRC）；面板 B 为成分消融（纯面板微调 vs 加经验回放 vs 再加伪标签），所有对比均在同一任务–站点–随机种子内配对。
- `table4_control_experiments.csv/md`：污染、错院标签、反向迁移、同划分机制对照、输入门控与元学习对照的配对 ΔAUROC 汇总；均值和 95% 自助置信区间由脚本重新计算。机制对照已改为与主实验完全相同的 40/60 划分与固定测试集。
- `table5_clinical_operating_characteristics.csv/md`：验证集 Youden 阈值与固定 0.5 阈值下的敏感度、特异度、PPV、极重大误差（VME）率与重大误差（ME）率。
- `tableS1_per_task_auprc.csv/md`：补充表 S1，推荐配方在 k=50/200 下的逐任务 AUPRC 与配对差值。
- `tableS2_fixed_sensitivity.csv/md`：补充表 S2，在测试队列上描述性固定 90% 敏感度（rule-out 视角）时的特异度、NPV、PPV、VME 与 ME。阈值由测试队列自身选择以报告“可达”的操作点，属偏乐观的描述性结果，非可部署阈值；可部署阈值需独立校准队列。

数值口径：除特别注明外，外部/跨院队列为 B2018、C2018、D2018；k 表示每个目标菌种用于本地适应/训练的菌株数。VME 定义为耐药菌被判定为敏感（1−敏感度），ME 定义为敏感菌被判定为耐药（1−特异度）。表 4 的 `N` 是配对任务–站点–种子或实验行数，不是独立患者数。
"""
    (OUT / "README_zh.md").write_text(text, encoding="utf-8")


def tableS1():
    """Supplementary Table S1: per-task AUPRC for the primary budgets."""
    h = read_csv("results/pilots/hours_final_5seed.csv")
    h = h[h.site.isin(CROSS_SITES)]
    g = (h.groupby(["k", "task", "site", "method"]).auprc.mean()
         .groupby(["k", "task", "method"]).mean().unstack())
    rows = []
    for k in [50, 200]:
        sub = g.loc[k].dropna(subset=["zero", "ft_panel"])
        for task, r in sub.iterrows():
            rows.append({"k": k, "Task": task, "Zero-shot AUPRC": r["zero"],
                         "Adapted AUPRC": r["ft_panel"], "ΔAUPRC": r["ft_panel"] - r["zero"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tableS1_per_task_auprc.csv", index=False)
    write_markdown_table(df, OUT / "tableS1_per_task_auprc.md",
                         float_cols=["Zero-shot AUPRC", "Adapted AUPRC", "ΔAUPRC"])
    return df


def tableS2():
    """Supplementary Table S2: descriptive operating point at fixed 90% sensitivity.

    Thresholds are chosen on the test cohort to report the achievable
    specificity/NPV at fixed sensitivity; this is an optimistic descriptive
    point, not a deployable rule (an independent calibration cohort is required).
    """
    d = read_csv("results/paper_exhibits/revision/clinical_sens90.csv")
    rows = []
    for _, r in d.iterrows():
        rows.append({"k": int(r.k), "Method": "LocalAMR" if r.method == "ft_panel" else "Zero-shot",
                     "Threshold": "fixed 90% sensitivity (test-cohort)",
                     "Sensitivity": r.sens, "Specificity": r.spec, "NPV": r.npv,
                     "PPV": r.ppv, "VME rate": r.vme, "ME rate": r.me})
    df = pd.DataFrame(rows).sort_values(["k", "Method"])
    df.to_csv(OUT / "tableS2_fixed_sensitivity.csv", index=False)
    write_markdown_table(df, OUT / "tableS2_fixed_sensitivity.md",
                         float_cols=["Sensitivity", "Specificity", "NPV", "PPV", "VME rate", "ME rate"])
    return df


def main():
    table1()
    table2()
    table_adaptation()
    table3()
    table5()
    tableS1()
    tableS2()
    write_index()
    print(f"wrote tables to {OUT}")


if __name__ == "__main__":
    main()
