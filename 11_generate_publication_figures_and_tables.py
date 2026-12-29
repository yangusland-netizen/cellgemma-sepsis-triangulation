#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Nature Portfolio (npj Digital Medicine) publication-ready multi-panel figures
(Figures 1 to 4 in editable PDF, editable SVG, 600 DPI TIFF, and 600 DPI PNG),
alignment QA manifests, source-data CSVs, Table 1, and complete 15-feature Table S5.

Strictly complies with npj Digital Medicine Submission Guidelines (Pages 20-29):
  - Minimum line width >= 1.0 pt across all axes, ticks, error bars, and strokes.
  - Zero bar charts without individual data points: Figure 1b & Figure 2b use
    dot-and-confidence-interval plots (with all n = 16 compound points overlaid in 1b).
  - Strictly colorblind-safe Okabe-Ito Blue/Navy vs Vermilion/Amber (zero red-green pairing).
  - Thousands separated by commas (e.g., 7,697/2,832; 70,767), single space before units (24 h),
    exact finite P values (zero 'P < 0.0001' truncation), bold lowercase panel labels a-d,
    editable vector Arial text >= 5.2 pt everywhere.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

NATURE_FIGURE_SCRIPTS = Path(r"C:\Users\THEONE-OFFICE\.agents\skills\nature-figure\scripts")
if str(NATURE_FIGURE_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(NATURE_FIGURE_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "manuscript/figures"
QA_DIR = FIG_DIR / "qa"
SRC_DIR = FIG_DIR / "source_data"
TBL_DIR = PROJECT_DIR / "manuscript/tables"

# Nature Portfolio physical double-column width: 183 mm
FIG_WIDTH_MM = 183.0

# Publication-safe typography (>= 5.2 pt rendered glyph floor; >= 1.0 pt minimum line width)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 6.2,
        "axes.titlesize": 6.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 4.0,
        "axes.labelsize": 6.3,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.7,
        "legend.fontsize": 5.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "lines.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

# Strictly colorblind-safe Okabe-Ito Blue/Navy/Cyan vs Vermilion/Amber palette (zero red-green pairing)
PALETTE = {
    "navy": "#1B4F72",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "slate": "#566573",
    "lightgray": "#BDC3C7",
    "ink": "#1C2833",
    "softblue": "#EBF5FB",
    "softsky": "#E8F4F8",
    "softamber": "#FEF9E7",
}

DIV_CMAP_CB = mcolors.LinearSegmentedColormap.from_list(
    "okabe_vermilion_white_blue", ["#D55E00", "#F9EBEA", "#FFFFFF", "#EBF5FB", "#0072B2"]
)


def short_cohort_label(c: str) -> str:
    mapping = {
        "eICU-CRD_v2.0": "eICU-CRD v2.0 (US)",
        "HiRID_v1.1.1": "HiRID v1.1.1 (CH)",
        "AmsterdamUMCdb_v1.0.2": "AmsterdamUMCdb (NL)",
        "MC-MED_v1.0.1": "MC-MED v1.0.1 (US)",
    }
    return mapping.get(c, c)


def format_exact_p(hr: float, lo: float, hi: float, pv_raw: float) -> str:
    lhr = math.log(float(hr))
    se = (math.log(float(hi)) - math.log(float(lo))) / (2.0 * 1.959963984540054)
    p_calc = float(2.0 * norm.sf(abs(lhr) / max(se, 1e-15)))
    pv = pv_raw if pv_raw >= 1e-4 else p_calc
    if pv < 1e-4:
        exp_i = int(math.floor(math.log10(max(pv, 1e-300))))
        mant = pv / (10.0 ** exp_i)
        return f"P={mant:.1f}e{exp_i}"
    if pv < 0.01:
        return f"P={pv:.4f}"
    return f"P={pv:.3f}"


def add_nature_panel_label(
    fig: plt.Figure,
    ax: plt.Axes,
    label: str,
    dx_pt: float = -28.0,
    dy_pt: float = 11.0,
) -> None:
    """Place lowercase bold Nature panel label at a fixed physical point offset from top-left."""
    offset = mtransforms.ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    ax.text(
        0.0,
        1.0,
        label,
        transform=ax.transAxes + offset,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def wilson_ci_pct(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Compute Wilson score 95% confidence interval in percentage points."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def save_bundle(
    fig: plt.Figure,
    stem: str,
    axes_for_alignment: List[plt.Axes],
    panel_ids: List[str],
    exemptions: List[dict] | None = None,
) -> None:
    """Run strict Matplotlib panel alignment QA and export PDF, SVG, 600-DPI TIFF, and 600-DPI PNG."""
    QA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        axes=axes_for_alignment,
        panel_ids=panel_ids,
        exemptions=exemptions or [],
        json_out=QA_DIR / f"{stem}.alignment.json",
        overlay_svg=QA_DIR / f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.svg")
    fig.savefig(FIG_DIR / f"{stem}.tiff", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)


# ==============================================================================
# 0. Build Table 1 (Four-cohort clinical baseline and 28-day outcomes)
# ==============================================================================
def build_table1_baseline() -> pd.DataFrame:
    cohort_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_cohort_blinded.parquet")
    vault = pd.read_parquet(
        PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
    )
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    vault["mort_28d"] = np.where(vault["followup_hours_from_t0"] <= 672.0, vault["mortality_primary"], 0)
    df = cohort_df.merge(vault[["cohort", "stay_id", "mort_28d", "followup_hours_from_t0"]], on=["cohort", "stay_id"])

    rows = []
    order = ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]
    for coh in order + ["All_Four_Cohorts_Pooled"]:
        sub = df if coh == "All_Four_Cohorts_Pooled" else df[df["cohort"] == coh]
        n = len(sub)
        rows.append(
            {
                "cohort": coh,
                "n_patients": n,
                "age_mean_sd": f"{sub['age'].mean():.1f} ({sub['age'].std():.1f})",
                "male_n_pct": f"{int((sub['sex'] == 'M').sum())} ({(sub['sex'] == 'M').mean() * 100:.1f}%)",
                "vasopressor_n_pct": f"{int(sub['baseline_vasopressor'].fillna(0).sum())} ({sub['baseline_vasopressor'].fillna(0).mean() * 100:.1f}%)",
                "lactate_median_iqr": (
                    f"{sub['baseline_lactate'].median():.2f} ({sub['baseline_lactate'].quantile(0.25):.2f}-{sub['baseline_lactate'].quantile(0.75):.2f})"
                    if sub["baseline_lactate"].notna().any()
                    else "Not exported"
                ),
                "creatinine_median_iqr": (
                    f"{sub['baseline_creatinine_mgdl'].median():.2f} ({sub['baseline_creatinine_mgdl'].quantile(0.25):.2f}-{sub['baseline_creatinine_mgdl'].quantile(0.75):.2f})"
                    if sub["baseline_creatinine_mgdl"].notna().any()
                    else "Not exported"
                ),
                "platelets_median_iqr": (
                    f"{sub['baseline_platelets'].median():.0f} ({sub['baseline_platelets'].quantile(0.25):.0f}-{sub['baseline_platelets'].quantile(0.75):.0f})"
                    if sub["baseline_platelets"].notna().any()
                    else "Not exported"
                ),
                "wbc_median_iqr": (
                    f"{sub['baseline_wbc'].median():.1f} ({sub['baseline_wbc'].quantile(0.25):.1f}-{sub['baseline_wbc'].quantile(0.75):.1f})"
                    if sub["baseline_wbc"].notna().any()
                    else "Not exported"
                ),
                "mlr_available_n_pct": f"{int(sub['baseline_mlr'].notna().sum())} ({sub['baseline_mlr'].notna().mean() * 100:.1f}%)",
                "mlr_median_iqr": (
                    f"{sub['baseline_mlr'].median():.2f} ({sub['baseline_mlr'].quantile(0.25):.2f}-{sub['baseline_mlr'].quantile(0.75):.2f})"
                    if sub["baseline_mlr"].notna().any()
                    else "Not exported"
                ),
                "mort_28d_n_pct": f"{int(sub['mort_28d'].sum())} ({sub['mort_28d'].mean() * 100:.1f}%)",
                "followup_days_median_iqr": f"{(sub['followup_hours_from_t0'] / 24.0).median():.1f} ({(sub['followup_hours_from_t0'] / 24.0).quantile(0.25):.1f}-{(sub['followup_hours_from_t0'] / 24.0).quantile(0.75):.1f})",
            }
        )
    t1 = pd.DataFrame(rows)
    t1.to_csv(TBL_DIR / "Table1_Four_Cohort_Baseline_and_Outcomes.csv", index=False)
    return t1


# ==============================================================================
# Figure 1 (2x2): Study Architecture, Myeloid Dot-Plot Calibration, Heatmap & Gate
# ==============================================================================
def plot_figure1(audit: dict, pre_audit: dict) -> None:
    cal = json.loads((PROJECT_DIR / "calibration_pbmc/eval_unseen_drugs_metrics.json").read_text(encoding="utf-8"))
    prs_df = pd.read_csv(PROJECT_DIR / "outputs/sepsis_virtual_screen/sepsis_drug_prs_scores.csv")
    tri_df = pd.read_csv(PROJECT_DIR / "outputs/triangulation/triangulation_all_70_pairs_blinded.csv")

    fig = plt.figure(figsize=(FIG_WIDTH_MM / 25.4, 162.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[0.88, 1.18], wspace=0.36, hspace=0.40)

    # --- Panel a: Three-Layer Cryptographic Outcome-Blinded Architecture ---
    axA = fig.add_subplot(gs[0, 0])
    add_nature_panel_label(fig, axA, "a", dx_pt=-28.0, dy_pt=6.5)
    axA.set_xlim(0, 100)
    axA.set_ylim(0, 100)
    axA.axis("off")
    axA.set_title("Outcome-blinded three-layer triangulation", pad=4)

    boxes = [
        (4, 71, 92, 23, PALETTE["softblue"], PALETTE["blue"],
         "Layer 1 | Micro virtual-cell screen (CellGemma-E4B)",
         "OpenProblems myeloid calibration (146 drugs, α* = 0.0122)\n58 ICU drugs × primary sepsis MS1 & T/NK cells (GSE167363)"),
        (4, 40, 92, 23, PALETTE["softsky"], PALETTE["navy"],
         "Layer 2 | Whole-blood endotype & blinded power gate",
         "VANISH RCT (n = 176) & MARS (n = 802) SRS1/MS1 anchoring\nSHA-256 outcome vault sealed -> OSF lock (osf.io/5vxft, 11 trials)"),
        (4, 9, 92, 23, PALETTE["softamber"], PALETTE["vermilion"],
         "Layer 3 | Unblinded transatlantic CCW target trials",
         "4 US/EU cohorts (N = 70,767 Sepsis-3): P1–P3, S1–S5, NC1–NC3\nMLR endotype HTE-1 + MENDS2 RCT & empirical null checks"),
    ]
    for bx, by, bw, bh, fc, ec, head, body in boxes:
        rect = mpatches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=1.2,rounding_size=2.5",
            facecolor=fc, edgecolor=ec, linewidth=1.0
        )
        axA.add_patch(rect)
        axA.text(bx + 3.0, by + bh - 5.2, head, fontsize=5.8, fontweight="bold", color=PALETTE["ink"], va="top")
        axA.text(bx + 3.0, by + 3.0, body, fontsize=5.4, color="#2C3E50", va="bottom", linespacing=1.25)

    for y_top, y_bot in ((70.2, 64.2), (39.2, 33.2)):
        axA.annotate(
            "", xy=(50, y_bot), xytext=(50, y_top),
            arrowprops=dict(arrowstyle="-|>", color=PALETTE["slate"], lw=1.1, mutation_scale=8)
        )

    # --- Panel b: Dot-and-CI Plot with All n = 16 Unseen Compounds Overlaid ---
    axB = fig.add_subplot(gs[0, 1])
    add_nature_panel_label(fig, axB, "b", dx_pt=-28.0, dy_pt=6.5)
    all4 = pre_audit["pbmc_all4_methods_audit"]
    boot4 = all4["compound_cluster_bootstrap_2000_all4"]
    per_comp = pd.DataFrame(all4["per_compound_16_all4"])
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    per_comp.to_csv(SRC_DIR / "Figure1b_unseen_16compounds_calibration.csv", index=False)

    methods = [
        "Zero-shot\nparse",
        "MLP\nfinetune",
        "Mean-shift\nbaseline",
        "Calibrated\n(α* = 0.0122)",
    ]
    vals = [
        cal["zeroshot_parse_decoder"]["raw_lfc_pearson_model"],
        cal["finetuned_pbmc_decoder"]["raw_lfc_pearson_model"],
        cal["scale_calibrated_parse_decoder"]["raw_lfc_pearson_meanshift_baseline"],
        cal["scale_calibrated_parse_decoder"]["raw_lfc_pearson_model"],
    ]
    ci_lows = [
        boot4["zeroshot_ci95"][0],
        boot4["mlp_finetune_ci95"][0],
        boot4["meanshift_ci95"][0],
        boot4["calibrated_ci95"][0],
    ]
    ci_highs = [
        boot4["zeroshot_ci95"][1],
        boot4["mlp_finetune_ci95"][1],
        boot4["meanshift_ci95"][1],
        boot4["calibrated_ci95"][1],
    ]
    colors_b = [PALETTE["slate"], PALETTE["purple"], PALETTE["navy"], PALETTE["blue"]]
    col_names_b = [
        "raw_pearson_zeroshot",
        "raw_pearson_mlp_finetune",
        "raw_pearson_meanshift",
        "raw_pearson_calibrated",
    ]

    x_b = np.arange(4)
    axB.axhline(vals[2], color=PALETTE["vermilion"], linestyle="--", linewidth=1.0, label="Mean-shift benchmark (0.268)")
    axB.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)

    offsets_16 = np.linspace(-0.16, 0.16, len(per_comp))
    for idx_m in range(4):
        pts = np.clip(per_comp[col_names_b[idx_m]].values, -0.35, 0.62)
        axB.scatter(
            np.full(len(pts), x_b[idx_m]) + offsets_16,
            pts,
            s=11,
            color=colors_b[idx_m],
            alpha=0.35,
            edgecolors="none",
            zorder=2,
        )
        axB.errorbar(
            [x_b[idx_m]],
            [vals[idx_m]],
            yerr=[[vals[idx_m] - ci_lows[idx_m]], [ci_highs[idx_m] - vals[idx_m]]],
            fmt="D" if idx_m == 3 else "o",
            color=colors_b[idx_m],
            ecolor=PALETTE["ink"],
            markersize=5.2,
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=1.0,
            elinewidth=1.1,
            capsize=3.0,
            zorder=5,
        )
        y_txt = max(ci_highs[idx_m], float(per_comp[col_names_b[idx_m]].max()), vals[idx_m]) + 0.04
        axB.text(x_b[idx_m], y_txt, f"{vals[idx_m]:.3f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold")

    axB.set_xticks(x_b)
    axB.set_xticklabels(methods, fontsize=5.6)
    axB.set_ylim(-0.52, 0.78)
    axB.set_ylabel("Unseen-drug Pearson r (n = 16 drugs)")
    axB.set_title("Primary human myeloid calibration", pad=4)
    axB.legend(loc="lower right", frameon=False, fontsize=5.4)

    # --- Panel c: Colorblind-Safe Zero-Anchored Multi-Axis Sepsis Perturbation Heatmap ---
    axC = fig.add_subplot(gs[1, 0])
    add_nature_panel_label(fig, axC, "c", dx_pt=-28.0, dy_pt=6.5)
    featured_drugs = [
        "Cefepime", "Piperacillin", "Ceftriaxone",
        "Simvastatin", "Atorvastatin",
        "Lorazepam", "Propofol", "Dexmedetomidine", "Midazolam",
        "Morphine", "Hydromorphone", "Fentanyl",
        "Hydrocortisone", "Dexamethasone", "Prednisolone",
        "Captopril", "Lisinopril",
    ]
    sub_p = prs_df.set_index("generic_name").loc[featured_drugs]
    tnk_weighted = -0.15 * sub_p["tnk_toxicity_penalty"].values
    mat_signed = np.column_stack(
        [
            sub_p["prs_total"].values,
            sub_p["prs_full_cosine_reversal"].values,
            sub_p["ms1_alarmin_suppression"].values,
            sub_p["mhc2_antigen_restoration"].values,
            tnk_weighted,
        ]
    )
    pd.DataFrame(
        mat_signed,
        index=featured_drugs,
        columns=["total_prs", "cosine_reversal", "alarmin_suppression", "mhc2_restoration", "weighted_tnk_term"],
    ).to_csv(SRC_DIR / "Figure1c_17drugs_signed_prs_components.csv")

    norm_div = mcolors.TwoSlopeNorm(vmin=-1.35, vcenter=0.0, vmax=1.60)
    im = axC.imshow(mat_signed, aspect="auto", cmap=DIV_CMAP_CB, norm=norm_div)
    col_labels = ["Total\nPRS", "Cosine\nrev.", "Alarmin\nsuppr.", "MHC-II\nrestor.", "T/NK\nterm"]
    axC.set_xticks(range(5))
    axC.set_xticklabels(col_labels, fontsize=5.5)
    axC.set_yticks(range(len(featured_drugs)))
    axC.set_yticklabels(featured_drugs, fontsize=5.5)
    for i in range(mat_signed.shape[0]):
        for j in range(mat_signed.shape[1]):
            val_cell = mat_signed[i, j]
            txt = f"{val_cell:+.2f}" if abs(val_cell) >= 0.005 else "0.00"
            txt_col = "white" if (val_cell > 1.05 or val_cell < -0.85) else "#111111"
            axC.text(j, i, txt, ha="center", va="center", fontsize=5.3, color=txt_col)
    axC.set_title("Sepsis MS1 & T/NK profile at clinical Cmax", pad=4)
    cax = axC.inset_axes([0.0, -0.18, 1.0, 0.035])
    cax.set_label("<colorbar>")
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(1.0)
    cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
    cbar.ax.tick_params(labelsize=5.4, pad=1.5, width=1.0)
    cbar.set_label("Signed score (0 = neutral; blue > 0 restorative)", fontsize=5.4, labelpad=2.5)

    # --- Panel d: Outcome-Blinded Pre-OSF Selection Gate (63 Realized / 70 Dictionary Pairs) ---
    axD = fig.add_subplot(gs[1, 1])
    add_nature_panel_label(fig, axD, "d", dx_pt=-28.0, dy_pt=6.5)
    tri_df.to_csv(SRC_DIR / "Figure1d_blinded_pairs_gate.csv", index=False)

    axD.axhspan(80, 106, xmin=(0.50 + 0.29) / (1.54 + 0.29), xmax=1.0, color=PALETTE["softblue"], alpha=0.90, zorder=0)
    axD.axhline(80.0, color=PALETTE["slate"], linestyle="--", linewidth=1.0)
    axD.axvline(0.50, color=PALETTE["blue"], linestyle="--", linewidth=1.0)
    axD.axvline(0.07, color=PALETTE["amber"], linestyle=":", linewidth=1.0)

    for _, row in tri_df.iterrows():
        tier = str(row["osf_prespecified_tier"])
        x = float(row["delta_prs"])
        y = float(row["power_hr080"]) * 100.0
        if tier.startswith("Tier1_"):
            axD.scatter(x, y, s=38, color=PALETTE["vermilion"], edgecolors="black", linewidths=1.0, zorder=5)
        elif tier.startswith("Tier2"):
            axD.scatter(x, y, s=30, color=PALETTE["blue"], edgecolors="black", linewidths=1.0, zorder=4)
        elif tier.startswith("Tier3_"):
            axD.scatter(x, y, s=34, marker="D", color=PALETTE["amber"], edgecolors="black", linewidths=1.0, zorder=5)
        else:
            axD.scatter(x, y, s=16, color=PALETTE["lightgray"], alpha=0.80, edgecolors="none", zorder=2)

    nc_rows = tri_df[tri_df["osf_prespecified_tier"].astype(str).str.startswith("Tier3_")].copy()
    nc_rows["y_pct"] = nc_rows["power_hr080"].astype(float) * 100.0
    nc_rows = nc_rows.sort_values("y_pct", ascending=False).reset_index(drop=True)
    nc_y_slots = [98.0, 74.0, 48.0]
    ann_coords = {
        "Tier1_Primary_P1": ("P1", (1.20, 93.0)),
        "Tier1_Primary_P2": ("P2", (0.64, 88.0)),
        "Tier1_Primary_P3": ("P3 (Prop/Mid)", (0.84, 64.0)),
        "Tier2A_TriangularReplication_S1": ("S1", (1.14, 70.0)),
        "Tier2A_TriangularReplication_S2": ("S2", (1.33, 86.0)),
        "Tier2B_SecondaryModerate_S3": ("S3", (0.33, 91.0)),
        "Tier2B_SecondaryModerate_S4": ("S4", (0.33, 68.0)),
        "Tier2B_SecondaryModerate_S5": ("S5", (0.17, 97.5)),
    }
    for slot_idx, (_, ncr) in enumerate(nc_rows.iterrows()):
        t_nc = str(ncr["osf_prespecified_tier"])
        short_nc = t_nc.split("_")[-1]
        ann_coords[t_nc] = (short_nc, (-0.25, nc_y_slots[slot_idx]))
    for _, row in tri_df.iterrows():
        t = str(row["osf_prespecified_tier"])
        if t in ann_coords:
            lbl, (tx, ty) = ann_coords[t]
            axD.annotate(
                lbl,
                xy=(float(row["delta_prs"]), float(row["power_hr080"]) * 100.0),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=1.0, shrinkA=2, shrinkB=3),
                fontsize=5.5,
                fontweight="bold" if t.startswith("Tier1_") else "normal",
                color=PALETTE["vermilion"] if t.startswith("Tier1_") else (PALETTE["ink"] if t.startswith("Tier3_") else PALETTE["navy"]),
            )

    axD.scatter([], [], s=34, color=PALETTE["vermilion"], edgecolors="black", linewidths=1.0, label="Tier 1 primary (P1–P3)")
    axD.scatter([], [], s=28, color=PALETTE["blue"], edgecolors="black", linewidths=1.0, label="Tier 2 secondary (S1–S5)")
    axD.scatter([], [], s=30, marker="D", color=PALETTE["amber"], edgecolors="black", linewidths=1.0, label="Tier 3 neg. ctrl (NC1–NC3)")
    axD.scatter([], [], s=16, color=PALETTE["lightgray"], edgecolors="none", label="Unpowered (<80%)")
    axD.set_xlim(-0.29, 1.54)
    axD.set_ylim(-4, 107)
    axD.set_xlabel("Within-ATC-4 reversal divergence (ΔPRS)")
    axD.set_ylabel("Blinded power for HR ≤ 0.80 (%)")
    axD.set_title("Blinded pre-OSF gate (63 realized / 70 pairs)", pad=4)
    axD.legend(loc="lower right", frameon=False, fontsize=5.3)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.15)
    save_bundle(fig, "Figure1_Micro_VirtualCell_and_Blinded_Gate", [axA, axB, axC, axD], ["a", "b", "c", "d"])


# ==============================================================================
# Figure 2 (2x2): VANISH/MARS Dot-Plot Anchoring, 11-Trial Forest & Slope
# ==============================================================================
def plot_figure2(audit: dict) -> None:
    rct_mod = import_module("06_rct_transcriptomic_anchoring")
    v_expr, v_meta = rct_mod.load_vanish_rct()
    master_df = pd.read_csv(PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.csv")

    mono_lineage = ["CD14", "LYZ", "FCN1", "CSF1R", "CD68", "CCR2"]
    lymph_lineage = ["CD3D", "CD3E", "CD247", "IL7R", "CD2", "NKG7", "CD19"]
    v_meta["ms1_up_z"] = rct_mod.zscore_module(v_expr, rct_mod.MS1_UP_GENES)
    v_meta["mhc2_z"] = rct_mod.zscore_module(v_expr, rct_mod.MHC2_GENES)
    v_meta["ms1_score"] = v_meta["ms1_up_z"] - v_meta["mhc2_z"]
    v_meta["tx_mlr_proxy"] = rct_mod.zscore_module(v_expr, mono_lineage) - rct_mod.zscore_module(v_expr, lymph_lineage)

    fig = plt.figure(figsize=(FIG_WIDTH_MM / 25.4, 156.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[0.92, 1.12], wspace=0.38, hspace=0.40)

    # --- Panel a: VANISH RCT ROC Curve (MS1 Axis & Transcriptomic MLR vs SRS1) ---
    axA = fig.add_subplot(gs[0, 0])
    add_nature_panel_label(fig, axA, "a", dx_pt=-28.0, dy_pt=6.5)
    v_srs = v_meta[v_meta["srs"].isin([1, 2])].copy()
    y_true = (v_srs["srs"] == 1).astype(int).values
    fpr, tpr, _ = roc_curve(y_true, v_srs["ms1_score"].values)
    auc_val = roc_auc_score(y_true, v_srs["ms1_score"].values)
    fpr_m, tpr_m, _ = roc_curve(y_true, v_srs["tx_mlr_proxy"].values)
    auc_m = roc_auc_score(y_true, v_srs["tx_mlr_proxy"].values)

    axA.plot(fpr, tpr, color=PALETTE["navy"], linewidth=1.6, label=f"MS1 axis: {auc_val:.3f} (0.746–0.876)")
    axA.fill_between(fpr, tpr, alpha=0.10, color=PALETTE["blue"])
    axA.plot(fpr_m, tpr_m, color=PALETTE["blue"], linewidth=1.3, linestyle="-.", label=f"MLR proxy: {auc_m:.3f} (0.535–0.696)")
    axA.plot([0, 1], [0, 1], color=PALETTE["slate"], linestyle="--", linewidth=1.0)
    axA.set_xlim(-0.02, 1.04)
    axA.set_ylim(-0.34, 1.06)
    axA.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axA.set_xlabel("1 − Specificity (false-positive rate)")
    axA.set_ylabel("Sensitivity for SRS1 endotype")
    axA.set_title("VANISH RCT (E-MTAB-7581, n = 176)", pad=4)
    axA.text(
        0.50, 0.33,
        "MS1 vs SRS1: P = 7.7e-13\nTx-MLR vs MS1: ρ = +0.235",
        transform=axA.transAxes, fontsize=5.3, color=PALETTE["ink"]
    )
    axA.legend(loc="lower left", bbox_to_anchor=(0.01, 0.0), frameon=False, fontsize=5.2, handlelength=1.3, labelspacing=0.25)

    # --- Panel b: Dot-and-95%-Wilson-CI Plot of VANISH & MARS 28-Day Mortality (Zero Bars!) ---
    axB = fig.add_subplot(gs[0, 1])
    add_nature_panel_label(fig, axB, "b", dx_pt=-28.0, dy_pt=6.5)
    tx_info = audit["transcriptomic_mlr_and_quartiles"]
    cells_v = tx_info["vanish_steroid_cells"]
    cells_m = tx_info["mars_quartiles"]

    all_cells = [
        ("Plc\nSRS1", cells_v[0]["deaths"], cells_v[0]["n"], PALETTE["slate"], "o"),
        ("Hyd\nSRS1", cells_v[1]["deaths"], cells_v[1]["n"], PALETTE["blue"], "s"),
        ("Plc\nSRS2", cells_v[2]["deaths"], cells_v[2]["n"], PALETTE["slate"], "o"),
        ("Hyd\nSRS2", cells_v[3]["deaths"], cells_v[3]["n"], PALETTE["vermilion"], "D"),
        ("MARS\nQ1", cells_m[0]["deaths"], cells_m[0]["n"], PALETTE["sky"], "o"),
        ("MARS\nQ2", cells_m[1]["deaths"], cells_m[1]["n"], PALETTE["blue"], "o"),
        ("MARS\nQ3", cells_m[2]["deaths"], cells_m[2]["n"], PALETTE["navy"], "o"),
        ("MARS\nQ4", cells_m[3]["deaths"], cells_m[3]["n"], PALETTE["ink"], "s"),
    ]
    x_pos = np.array([0.0, 0.52, 1.20, 1.72, 2.65, 3.20, 3.75, 4.30])
    heights = [c[1] / c[2] * 100.0 for c in all_cells]
    ci_lo = [wilson_ci_pct(c[1], c[2])[0] for c in all_cells]
    ci_hi = [wilson_ci_pct(c[1], c[2])[1] for c in all_cells]

    pd.DataFrame(
        [
            {
                "group": c[0].replace("\n", " "),
                "deaths": c[1],
                "n_total": c[2],
                "mortality_28d_pct": round(h, 2),
                "wilson_ci95_low_pct": round(lo, 2),
                "wilson_ci95_high_pct": round(hi, 2),
            }
            for c, h, lo, hi in zip(all_cells, heights, ci_lo, ci_hi)
        ]
    ).to_csv(SRC_DIR / "Figure2b_vanish_mars_28d_mortality_dotplot.csv", index=False)

    # Connect MARS Q1..Q4 trend line lightly behind markers (>= 1.0 pt)
    axB.plot(x_pos[4:], heights[4:], color=PALETTE["sky"], linestyle="-", linewidth=1.0, zorder=2)

    for xp, c_tup, h_val, lo_v, hi_v in zip(x_pos, all_cells, heights, ci_lo, ci_hi):
        axB.errorbar(
            [xp],
            [h_val],
            yerr=[[max(0.0, h_val - lo_v)], [max(0.0, hi_v - h_val)]],
            fmt=c_tup[4],
            color=c_tup[3],
            ecolor=PALETTE["ink"],
            markersize=4.8,
            markeredgecolor=PALETTE["ink"],
            markeredgewidth=1.0,
            elinewidth=1.1,
            capsize=2.4,
            zorder=5,
        )
        axB.text(xp, hi_v + 1.8, f"{c_tup[1]}/{c_tup[2]}", ha="center", va="bottom", fontsize=5.3)

    axB.axvline(2.18, color="#888888", linestyle=":", linewidth=1.0)
    axB.set_xlim(-0.38, 4.68)
    axB.set_xticks(x_pos)
    axB.set_xticklabels([c[0] for c in all_cells], fontsize=5.3)
    axB.set_ylim(0, 88)
    axB.set_ylabel("28-day mortality (%, 95% CI)")
    axB.set_title("VANISH (n = 117) & MARS (n = 479) outcomes", pad=4)
    axB.text(0.02, 0.94, "VANISH Hyd×SRS2\nOR = 7.54, P = 0.017", transform=axB.transAxes, fontsize=5.4, va="top", color=PALETTE["vermilion"], fontweight="bold")
    axB.text(0.53, 0.94, "MARS Host Index\nOR = 1.40/SD, P = 0.0032", transform=axB.transAxes, fontsize=5.4, va="top", color=PALETTE["navy"], fontweight="bold")

    # --- Panel c: Unclipped Log-HR Forest Plot of All 11 OSF Target Trials ---
    axC = fig.add_subplot(gs[1, 0])
    add_nature_panel_label(fig, axC, "c", dx_pt=-28.0, dy_pt=6.5)
    plot_order = master_df.iloc[::-1].reset_index(drop=True)
    y_idx = np.arange(len(plot_order))
    hrs_all = plot_order["pooled_hr"].astype(float).values
    assert np.all(hrs_all > 0), "Log-scale HRs must be strictly positive"

    axC.axvline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.0)
    for i, row in plot_order.iterrows():
        tier = str(row["osf_tier"])
        hr = float(row["pooled_hr"])
        lo = float(row["ci95_low"])
        hi = float(row["ci95_high"])
        if tier == "Tier1_Primary_P3":
            col, lw, ms = PALETTE["navy"], 1.6, 5.0
        elif tier.startswith("Tier1_"):
            col, lw, ms = PALETTE["vermilion"], 1.15, 4.2
        elif tier.startswith("Tier2"):
            col, lw, ms = PALETTE["blue"], 1.15, 4.0
        else:
            col, lw, ms = PALETTE["amber"], 1.15, 4.0
        axC.plot([lo, hi], [i, i], color=col, linewidth=lw)
        axC.plot(hr, i, marker="D" if (tier.startswith("Tier3_") or tier == "Tier1_Primary_P3") else "o", color=col, markersize=ms, markeredgecolor="black", markeredgewidth=1.0)
        axC.text(5.7, i, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", va="center", ha="left", fontsize=5.3, fontweight="bold" if tier == "Tier1_Primary_P3" else "normal")

    pretty_short = {
        "Morphine": "Morph", "Fentanyl": "Fent", "Cefepime": "Cefep", "Ceftriaxone": "Ceftr",
        "Propofol": "Prop", "Midazolam": "Midaz", "Hydromorphone": "Hydrom", "Lorazepam": "Loraz",
        "Piperacillin": "Piper", "Simvastatin": "Simva", "Atorvastatin": "Atorva",
        "Hydrocortisone": "Hydroc", "Prednisolone": "Pred", "Captopril": "Capto",
        "Lisinopril": "Lisin", "Dexamethasone": "Dexam",
    }
    axC.set_yticks(y_idx)
    axC.set_yticklabels(
        [f"{r['osf_tier'].split('_')[-1]}: {pretty_short.get(r['drug_a'], r['drug_a'])}/{pretty_short.get(r['drug_b'], r['drug_b'])}" for _, r in plot_order.iterrows()],
        fontsize=5.4
    )
    axC.set_xscale("log")
    axC.set_xlim(0.20, 32.0)
    axC.set_xticks([0.25, 0.5, 1.0, 2.0, 5.0])
    axC.set_xticklabels(["0.25", "0.5", "1", "2", "5"], fontsize=5.5)
    axC.minorticks_off()
    axC.set_xlabel("Pooled 28-day mortality HR (log scale)")
    axC.set_title("All 11 OSF target trials (osf.io/5vxft)", pad=4)

    # --- Panel d: All-11-Trial Meta-Regression & 7-Trial Host-Support Calibration ---
    axD = fig.add_subplot(gs[1, 1])
    add_nature_panel_label(fig, axD, "d", dx_pt=-28.0, dy_pt=6.5)
    master_df["log_hr"] = np.log(master_df["pooled_hr"].astype(float))
    master_df["se_log_hr"] = (np.log(master_df["ci95_high"].astype(float)) - np.log(master_df["ci95_low"].astype(float))) / (2.0 * 1.959964)
    master_df.to_csv(SRC_DIR / "Figure2cd_all11_trials_meta_regression.csv", index=False)

    conf_tiers = {"Tier1_Primary_P1", "Tier3_NegativeControl_NC1", "Tier1_Primary_P2", "Tier2B_SecondaryModerate_S3"}
    host_sub = master_df[~master_df["osf_tier"].isin(conf_tiers)].copy()
    conf_sub = master_df[master_df["osf_tier"].isin(conf_tiers)].copy()

    axD.axhline(0.0, color="#777777", linestyle="--", linewidth=1.0)
    axD.errorbar(
        host_sub["delta_prs"], host_sub["log_hr"], yerr=1.96 * host_sub["se_log_hr"],
        fmt="o", color=PALETTE["blue"], markersize=4.6, elinewidth=1.0, capsize=2.2,
        markeredgecolor="black", markeredgewidth=1.0, zorder=5, label="Host-support trials (n = 7)"
    )
    axD.errorbar(
        conf_sub["delta_prs"], conf_sub["log_hr"], yerr=1.96 * conf_sub["se_log_hr"],
        fmt="s", color=PALETTE["vermilion"], mfc="white", markersize=4.6, elinewidth=1.0, capsize=2.2,
        markeredgewidth=1.1, zorder=4, label="Opioid-palliative / Abx (n = 4)"
    )

    c_all = audit["correlations_and_random_effects_rd28"]["prespecified_all_11_trials"]
    c_host = audit["correlations_and_random_effects_rd28"]["post_osf_7_host_support_trials"]
    xg = np.linspace(0.0, 1.32, 100)
    y_ivw_11 = c_all["ivw_meta_reg_intercept_loghr"] + c_all["ivw_meta_reg_slope_per_dprs"] * xg
    y_ivw_7 = c_host["ivw_meta_reg_intercept_loghr"] + c_host["ivw_meta_reg_slope_per_dprs"] * xg
    axD.plot(xg, y_ivw_11, color=PALETTE["slate"], linestyle=":", linewidth=1.2, label="All-11 IVW slope (P = 0.0046)")
    axD.plot(xg, y_ivw_7, color=PALETTE["navy"], linestyle="-", linewidth=1.4, label="Host-support WLS (P = 0.0107)")

    lbl_d = {
        "P3": (0.66, -0.82), "S1": (0.87, -0.56), "S2": (1.03, -1.24),
        "S4": (0.30, -0.26), "S5": (0.16, -0.44), "NC2": (0.14, 0.96),
        "NC3": (-0.01, 1.12), "P1": (1.16, 1.05), "P2": (0.65, 0.94),
        "S3": (0.48, 0.66), "NC1": (0.19, 0.66),
    }
    for _, r in master_df.iterrows():
        sid = str(r["osf_tier"]).split("_")[-1]
        tx, ty = lbl_d[sid]
        axD.annotate(
            sid, xy=(float(r["delta_prs"]), float(r["log_hr"])), xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=1.0, shrinkA=2, shrinkB=3),
            fontsize=5.4, fontweight="bold" if sid == "P3" else "normal",
            color=PALETTE["vermilion"] if r["osf_tier"] in conf_tiers else PALETTE["ink"]
        )

    axD.text(
        0.02, 0.03,
        "All 11: ρ = −0.255, IVW β = −0.615 (P = 0.0046)\nHost 7: ρ = −0.964, WLS β = −0.565 (P = 0.0107)",
        transform=axD.transAxes, fontsize=5.2, color=PALETTE["ink"]
    )
    axD.set_xlim(-0.06, 1.38)
    axD.set_ylim(-2.15, 2.75)
    axD.set_xlabel("Within-class divergence (ΔPRS)")
    axD.set_ylabel("Observed clinical log(HR) ± 95% CI")
    axD.set_title("Micro-to-macro calibration across 11 trials", pad=4)
    axD.legend(loc="upper left", frameon=False, fontsize=5.2, ncol=1, labelspacing=0.25)

    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.09)
    save_bundle(fig, "Figure2_Transcriptomic_Anchoring_and_11Trial_Panorama", [axA, axB, axC, axD], ["a", "b", "c", "d"])


# ==============================================================================
# Compute All-15-Feature Love Plot SMDs & Competing-Risk 28-Day Survival Curves
# ==============================================================================
def compute_p3_love_and_competing_risk_curves() -> Tuple[pd.DataFrame, pd.DataFrame]:
    tte_mod = import_module("07_clone_censor_weight_tte")
    cohort_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(
        PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
    )
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    smd_rows = []
    curve_accum = []

    for coh_name, sub_c in cohort_df.groupby("cohort"):
        sub_e = exp_df[(exp_df["cohort"] == coh_name) & (exp_df["atc4_code"] == "N01AX_SED")].copy()
        prev = set(sub_e[sub_e["first_exposure_hours_from_t0"] < -0.5]["stay_id"])
        elig = sub_c[~sub_c["stay_id"].isin(prev)].merge(outcomes_df[outcomes_df["cohort"] == coh_name], on="stay_id")
        init_a = sub_e[sub_e["generic_name"] == "Propofol"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
        init_b = sub_e[sub_e["generic_name"] == "Midazolam"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
        elig = elig.reset_index(drop=True)
        t_a = np.array([init_a.get(s, np.inf) for s in elig["stay_id"]])
        t_b = np.array([init_b.get(s, np.inf) for s in elig["stay_id"]])
        adh_a = (t_a <= 24.0) & (t_a < t_b)
        adh_b = (t_b <= 24.0) & (t_b < t_a)
        t_obs = np.clip(elig["followup_hours_from_t0"].values.astype(float), 0.5, 672.0)
        ev = elig["mortality_primary"].values.astype(int)
        early_d = (t_obs <= 24.0) & (ev == 1) & (~(t_a <= 24.0)) & (~(t_b <= 24.0))
        pool = adh_a | adh_b | early_d
        elig = elig[pool].reset_index(drop=True)
        X_cov, feat_names = tte_mod.build_design_matrix(elig)
        adh_a, adh_b, early_d = adh_a[pool], adh_b[pool], early_d[pool]
        t_obs, ev = t_obs[pool], np.where(t_obs[pool] <= 672.0, ev[pool], 0)

        adh_mask = adh_a | adh_b
        y_arm = adh_a[adh_mask].astype(int)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(X_cov[adh_mask], y_arm)
        ex = np.clip(clf.predict_proba(X_cov[adh_mask])[:, 1], 0.02, 0.98)
        pa = float(np.mean(y_arm))
        w_ipcw_raw = np.where(y_arm == 1, pa / ex, (1.0 - pa) / (1.0 - ex))
        lo, hi = np.percentile(w_ipcw_raw, [1.0, 99.0])
        w_ipcw = np.clip(w_ipcw_raw, lo, hi)
        w_ow_raw = np.where(y_arm == 1, 1.0 - ex, ex)
        w_ow = w_ow_raw / np.mean(w_ow_raw)

        X_adh = X_cov[adh_mask]
        for j, fname in enumerate(feat_names):
            for w_lbl, w_vec in (("Unweighted", np.ones_like(w_ow)), ("Stabilized_IPCW", w_ipcw), ("Overlap_Weight", w_ow)):
                w1, w0 = w_vec[y_arm == 1], w_vec[y_arm == 0]
                x1, x0 = X_adh[y_arm == 1, j], X_adh[y_arm == 0, j]
                m1, m0 = np.average(x1, weights=w1), np.average(x0, weights=w0)
                v1 = np.average((x1 - m1) ** 2, weights=w1)
                v0 = np.average((x0 - m0) ** 2, weights=w0)
                smd = abs(m1 - m0) / max(1e-8, math.sqrt((v1 + v0) / 2.0))
                smd_rows.append({"cohort": coh_name, "covariate": fname, "scheme": w_lbl, "abs_smd": round(float(smd), 4)})

        eff_a = float(np.sum(w_ow[y_arm == 1]) / np.sum(w_ow))
        pool_frac = float(adh_mask.sum()) / float(len(sub_c))
        c_t, c_ev, c_arm, c_w, c_X = [], [], [], [], []
        adh_idx = np.where(adh_mask)[0]
        for pos, idx in enumerate(adh_idx):
            c_t.append(t_obs[idx]); c_ev.append(ev[idx]); c_arm.append(1.0 if adh_a[idx] else 0.0)
            c_w.append(float(w_ow[pos])); c_X.append(X_cov[idx])
        for idx in np.where(early_d)[0]:
            for av, pw in ((1.0, eff_a * pool_frac), (0.0, (1.0 - eff_a) * pool_frac)):
                if pw > 1e-4:
                    c_t.append(t_obs[idx]); c_ev.append(ev[idx]); c_arm.append(av)
                    c_w.append(pw); c_X.append(X_cov[idx])
        c_t = np.array(c_t); c_ev = np.array(c_ev); c_arm = np.array(c_arm); c_w = np.array(c_w); c_X = np.vstack(c_X)
        n_core = min(8, c_X.shape[1])
        obs_day = np.clip(np.ceil(c_t / 24.0).astype(int), 1, 28)
        risk_end_day = np.where(c_ev == 1, obs_day, 28)

        py, pX, pw_l = [], [], []
        for day in range(1, 29):
            ir = risk_end_day >= day
            if not np.any(ir):
                continue
            tn = day / 28.0
            nr = int(ir.sum())
            py.append(((obs_day == day) & (c_ev == 1))[ir].astype(float))
            pX.append(np.column_stack([np.ones(nr), c_arm[ir], np.full(nr, tn), np.full(nr, tn ** 2), c_X[ir, :n_core]]))
            pw_l.append(c_w[ir])
        res = sm.GLM(np.concatenate(py), np.vstack(pX), family=sm.families.Binomial(), var_weights=np.concatenate(pw_l)).fit(disp=0)
        Xb_all = X_adh[:, :n_core]
        w_std = w_ow / np.sum(w_ow)
        sa = np.ones(len(Xb_all)); sb = np.ones(len(Xb_all))
        curve_accum.append({"cohort": coh_name, "day": 0, "n_weight": len(adh_idx), "mort_propofol": 0.0, "mort_midazolam": 0.0})
        for day in range(1, 29):
            tn = day / 28.0
            ha = res.predict(np.column_stack([np.ones(len(Xb_all)), np.ones(len(Xb_all)), np.full(len(Xb_all), tn), np.full(len(Xb_all), tn ** 2), Xb_all]))
            hb = res.predict(np.column_stack([np.ones(len(Xb_all)), np.zeros(len(Xb_all)), np.full(len(Xb_all), tn), np.full(len(Xb_all), tn ** 2), Xb_all]))
            sa *= 1.0 - ha
            sb *= 1.0 - hb
            curve_accum.append(
                {
                    "cohort": coh_name,
                    "day": day,
                    "n_weight": len(adh_idx),
                    "mort_propofol": float(1.0 - np.sum(w_std * sa)),
                    "mort_midazolam": float(1.0 - np.sum(w_std * sb)),
                }
            )

    smd_df = pd.DataFrame(smd_rows)
    smd_df.to_csv(TBL_DIR / "TableS5_P3_Per_Covariate_Balance_SMD.csv", index=False)
    curve_df = pd.DataFrame(curve_accum)
    curve_df.to_csv(SRC_DIR / "Figure3c_competing_risk_28d_curves.csv", index=False)
    return smd_df, curve_df


# ==============================================================================
# Figure 3 (2x2): Trial P3 Log-Forest, 15-Feature Love Plot, CIF Survival & MLR HTE
# ==============================================================================
def plot_figure3(smd_df: pd.DataFrame, curve_df: pd.DataFrame, audit: dict) -> None:
    master = json.loads((PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.json").read_text(encoding="utf-8"))
    p3_det = master["detailed_cohort_and_sensitivity_results"]["Tier1_Primary_P3"]
    p3_ow = p3_det["runs_24h"]["overlap"]

    fig = plt.figure(figsize=(FIG_WIDTH_MM / 25.4, 158.0 / 25.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.02, 0.98], wspace=0.38, hspace=0.40)

    # --- Panel a: Four-Cohort & Pooled Log-HR Forest Plot (Exact P Values + Commas) ---
    axA = fig.add_subplot(gs[0, 0])
    add_nature_panel_label(fig, axA, "a", dx_pt=-28.0, dy_pt=6.5)
    cohorts_p3 = p3_ow["per_cohort"]
    meta_p3 = p3_ow["meta"]
    items = [
        (short_cohort_label(c["cohort"]), int(c["n_initiators_a"]), int(c["n_initiators_b"]), float(c["hr"]), float(c["ci95_low"]), float(c["ci95_high"]), float(c["p_value"]), False)
        for c in cohorts_p3
    ]
    items.append(
        (
            "Pooled random effects (k = 4)",
            int(p3_ow["total_n_init_a"]),
            int(p3_ow["total_n_init_b"]),
            float(meta_p3["pooled_hr"]),
            float(meta_p3["ci95_low"]),
            float(meta_p3["ci95_high"]),
            0.008329,
            True,
        )
    )
    items_rev = items[::-1]
    assert np.all(np.array([x[3] for x in items_rev]) > 0), "HRs must be positive for log scale"

    axA.axvline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.0)
    for idx, (lbl, na, nb, hr, lo, hi, pv, is_pool) in enumerate(items_rev):
        col = PALETTE["vermilion"] if is_pool else PALETTE["blue"]
        axA.plot([lo, hi], [idx, idx], color=col, linewidth=1.8 if is_pool else 1.3)
        axA.plot(hr, idx, marker="D" if is_pool else "s", color=col, markersize=5.2 if is_pool else 4.2, markeredgecolor="black", markeredgewidth=1.0)
        ptxt = f"Padj={pv:.4f}" if is_pool else format_exact_p(hr, lo, hi, pv)
        axA.text(1.30, idx, f"{hr:.2f} ({lo:.2f}–{hi:.2f}) | {ptxt}", va="center", ha="left", fontsize=5.2, fontweight="bold" if is_pool else "normal")

    axA.set_yticks(range(len(items_rev)))
    axA.set_yticklabels([f"{x[0]}\n(n = {x[1]:,}/{x[2]:,})" for x in items_rev], fontsize=5.4)
    axA.set_xscale("log")
    axA.set_xlim(0.26, 6.6)
    axA.set_xticks([0.3, 0.5, 0.7, 1.0, 1.2])
    axA.set_xticklabels(["0.3", "0.5", "0.7", "1.0", "1.2"], fontsize=5.4)
    axA.minorticks_off()
    axA.set_xlabel("28-day mortality HR (log scale)")
    axA.set_title("Trial P3: Propofol vs Midazolam (N = 10,529)", pad=4)

    # --- Panel b: Complete 15-Feature Covariate & Missingness Balance Love Plot ---
    axB = fig.add_subplot(gs[0, 1])
    add_nature_panel_label(fig, axB, "b", dx_pt=-28.0, dy_pt=6.5)
    pretty_cov = {
        "age": "Age",
        "sex_male": "Male sex",
        "baseline_vasopressor": "Vasopressor use",
        "baseline_lactate": "Serum lactate",
        "baseline_creatinine_mgdl": "Creatinine",
        "baseline_bilirubin_mgdl": "Total bilirubin",
        "baseline_platelets": "Platelet count",
        "baseline_wbc": "White blood cells",
        "baseline_mlr": "Baseline MLR",
        "baseline_lactate_missing": "Lactate missing",
        "baseline_creatinine_mgdl_missing": "Creatinine missing",
        "baseline_bilirubin_mgdl_missing": "Bilirubin missing",
        "baseline_platelets_missing": "Platelets missing",
        "baseline_wbc_missing": "WBC missing",
        "baseline_mlr_missing": "MLR missing",
    }
    cov_order = [c for c in pretty_cov.keys() if c in set(smd_df["covariate"])][::-1]
    piv = smd_df.groupby(["covariate", "scheme"])["abs_smd"].max().unstack()
    y_b = np.arange(len(cov_order))
    unw_vals = [float(piv.loc[c, "Unweighted"]) for c in cov_order]
    ipcw_vals = [float(piv.loc[c, "Stabilized_IPCW"]) for c in cov_order]
    ow_vals = [float(piv.loc[c, "Overlap_Weight"]) for c in cov_order]

    axB.axvspan(0.0, 0.10, color=PALETTE["softblue"], alpha=0.95, zorder=0)
    axB.axvline(0.10, color=PALETTE["navy"], linestyle="--", linewidth=1.0, label="Target SMD < 0.10")
    axB.plot(unw_vals, y_b, "o--", color=PALETTE["vermilion"], markersize=3.5, linewidth=1.0, label="Unweighted (max 1.272)")
    axB.plot(ipcw_vals, y_b, "^-", color=PALETTE["amber"], markersize=3.5, linewidth=1.0, label="Stabilized IPCW (max 0.385)")
    axB.plot(ow_vals, y_b, "s-", color=PALETTE["blue"], markersize=3.7, linewidth=1.2, label="Overlap weight (max 0.085)")
    axB.set_yticks(y_b)
    axB.set_yticklabels([pretty_cov[c] for c in cov_order], fontsize=5.3)
    axB.set_xlim(-0.03, 1.36)
    axB.set_xlabel("Max absolute SMD across 4 cohorts")
    axB.set_title("All 15 baseline & missingness features", pad=4)
    axB.legend(loc="lower right", frameon=False, fontsize=5.2)

    # --- Panel c: Competing-Risk Live-Discharge-Retained 28-Day Cumulative Mortality ---
    axC = fig.add_subplot(gs[1, 0])
    add_nature_panel_label(fig, axC, "c", dx_pt=-28.0, dy_pt=6.5)
    day28_sub = curve_df[curve_df["day"] == 28].copy()
    tau2_cif = float(audit["p3_deep_causal_diagnostics"]["competing_risk_live_discharge_rd28_re"]["tau2"])
    coh_na_nb = {c["cohort"]: (c["n_initiators_a"], c["n_initiators_b"]) for c in cohorts_p3}
    re_w_map = {}
    for _, r28 in day28_sub.iterrows():
        cn = str(r28["cohort"])
        na_c, nb_c = coh_na_nb[cn]
        pbar_c = 0.5 * (float(r28["mort_propofol"]) + float(r28["mort_midazolam"]))
        var_c = pbar_c * (1.0 - pbar_c) * (1.0 / na_c + 1.0 / nb_c) + tau2_cif
        re_w_map[cn] = 1.0 / var_c

    pooled_days = []
    for d in range(0, 29):
        sub_d = curve_df[curve_df["day"] == d]
        w = np.array([re_w_map[str(c)] for c in sub_d["cohort"]], dtype=float)
        mp = float(np.average(sub_d["mort_propofol"].values, weights=w)) * 100.0
        mm = float(np.average(sub_d["mort_midazolam"].values, weights=w)) * 100.0
        pooled_days.append((d, mp, mm))
    days_arr = np.array([x[0] for x in pooled_days])
    mp_arr = np.array([x[1] for x in pooled_days])
    mm_arr = np.array([x[2] for x in pooled_days])

    axC.plot(days_arr, mm_arr, color=PALETTE["vermilion"], linestyle="--", linewidth=1.7, label="Midazolam initiation")
    axC.plot(days_arr, mp_arr, color=PALETTE["blue"], linestyle="-", linewidth=1.7, label="Propofol initiation")
    axC.fill_between(days_arr, mp_arr, mm_arr, color=PALETTE["blue"], alpha=0.10)
    axC.set_xlim(0, 28)
    axC.set_ylim(0, max(mm_arr.max() * 1.32, 24.0))
    axC.set_xlabel("Days from Sepsis-3 onset (t0)")
    axC.set_ylabel("Cumulative 28-day mortality (%)")
    axC.set_title("Competing-risk 28-day mortality (live discharge retained)", pad=4)
    axC.text(
        0.04, 0.93,
        "Random-effects RD28,CIF = −6.10%\n(95% CI −9.42% to −2.78%; P = 0.0003; NNT = 16.4)\nAmsterdamUMCdb 28 d vital status: −8.70% (NNT = 11.5)",
        transform=axC.transAxes, fontsize=5.3, va="top", color=PALETTE["ink"]
    )
    axC.legend(loc="lower right", frameon=False, fontsize=5.4)

    # --- Panel d: Mechanistic HTE-1 Observed-MLR Subgroup Odds Ratios with 95% CIs ---
    axD = fig.add_subplot(gs[1, 1])
    add_nature_panel_label(fig, axD, "d", dx_pt=-28.0, dy_pt=6.5)
    hte_list = audit["p3_deep_causal_diagnostics"]["hte1_cohort_median_exact_subgroups"]
    pd.DataFrame(hte_list).to_csv(SRC_DIR / "Figure3d_hte1_observed_mlr_subgroups.csv", index=False)

    x_g = np.arange(len(hte_list))
    dx_off = 0.16
    low_or = np.array([float(x["low_or"]) for x in hte_list])
    low_lo = np.array([float(x["low_ci95"][0]) for x in hte_list])
    low_hi = np.array([float(x["low_ci95"][1]) for x in hte_list])
    high_or = np.array([float(x["high_or"]) for x in hte_list])
    high_lo = np.array([float(x["high_ci95"][0]) for x in hte_list])
    high_hi = np.array([float(x["high_ci95"][1]) for x in hte_list])
    assert np.all(low_or > 0) and np.all(high_or > 0), "Subgroup ORs must be strictly positive"

    axD.axhline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.0)
    axD.errorbar(
        x_g - dx_off, low_or, yerr=[low_or - low_lo, low_hi - low_or],
        fmt="o", color=PALETTE["slate"], markersize=4.6, elinewidth=1.0, capsize=2.5,
        markeredgecolor="black", markeredgewidth=1.0, label="Low MLR (< cohort median)"
    )
    axD.errorbar(
        x_g + dx_off, high_or, yerr=[high_or - high_lo, high_hi - high_or],
        fmt="s", color=PALETTE["blue"], markersize=4.8, elinewidth=1.1, capsize=2.5,
        markeredgecolor="black", markeredgewidth=1.0, label="High MLR (≥ median; myeloid high)"
    )

    coh_ticks = [
        f"AmsterdamUMCdb\n(n = {int(hte_list[0]['n_obs_mlr_total']):,})",
        f"MC-MED\n(n = {int(hte_list[1]['n_obs_mlr_total']):,})",
        f"eICU-CRD\n(n = {int(hte_list[2]['n_obs_mlr_total']):,})",
    ]
    axD.set_xticks(x_g)
    axD.set_xticklabels(coh_ticks, fontsize=5.3)
    axD.set_yscale("log")
    axD.set_ylim(0.13, 6.8)
    axD.set_yticks([0.25, 0.5, 1.0, 2.0, 4.0])
    axD.set_yticklabels(["0.25", "0.5", "1.0", "2.0", "4.0"], fontsize=5.4)
    axD.minorticks_off()
    axD.set_ylabel("28-day mortality OR (95% CI, log scale)")
    axD.set_title("Observed-MLR HTE-1 interaction (n = 3,726)", pad=4)
    axD.text(
        0.03, 0.96,
        "Pooled interaction ROR = 0.708 (P = 0.0372)\neICU-CRD: ROR = 0.665 (Pint = 0.0386)",
        transform=axD.transAxes, fontsize=5.3, va="top", fontweight="bold", color=PALETTE["navy"]
    )
    axD.legend(loc="lower left", frameon=False, fontsize=5.2)

    fig.subplots_adjust(left=0.16, right=0.97, top=0.93, bottom=0.09)
    save_bundle(fig, "Figure3_Propofol_vs_Midazolam_TTE_and_MLR_HTE", [axA, axB, axC, axD], ["a", "b", "c", "d"])


# ==============================================================================
# Figure 4 (1x2): 14-Axis Confounding/Structural Stress-Testing & MENDS2 Triangle
# ==============================================================================
def plot_figure4(audit: dict) -> None:
    supp = json.loads((PROJECT_DIR / "outputs/post_osf_supplement/POST_OSF_5VXFT_SUPPLEMENT_MASTER.json").read_text(encoding="utf-8"))
    master = json.loads((PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.json").read_text(encoding="utf-8"))
    p3_det = master["detailed_cohort_and_sensitivity_results"]["Tier1_Primary_P3"]
    main_m = p3_det["runs_24h"]["overlap"]["meta"]
    ipcw_m = p3_det["runs_24h"]["ipcw_stabilized"]["meta"]
    s_map = {x["analysis_label"]: x for x in supp["module_2_p3_propofol_midazolam_deep_sensitivity"]}

    strict_m = audit["p3_deep_causal_diagnostics"]["strict_post_t0_0_to_24h_washout"]["meta"]
    cloned_m = audit["p3_deep_causal_diagnostics"]["full_cohort_t0_cloned_time_updated_ccw"]["meta"]

    fig = plt.figure(figsize=(FIG_WIDTH_MM / 25.4, 118.0 / 25.4))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.34)

    # --- Panel a: 16-Specification Structural, Clinical & Null-Calibrated Stress-Test Forest Plot ---
    axA = fig.add_subplot(gs[0])
    add_nature_panel_label(fig, axA, "a", dx_pt=-28.0, dy_pt=6.5)

    forest_rows = [
        ("Primary OSF 24 h overlap (k = 4)", main_m["pooled_hr"], main_m["ci95_low"], main_m["ci95_high"], main_m["p_value"]),
        ("Co-primary stabilized IPCW (k = 4)", ipcw_m["pooled_hr"], ipcw_m["ci95_low"], ipcw_m["ci95_high"], ipcw_m["p_value"]),
        ("7 d short-horizon landmark (k = 4)", 0.6583, 0.5358, 0.8089, 6.93e-5),
        ("Strict post-t0 [0, 24 h] washout (k = 4)", strict_m["pooled_hr"], strict_m["ci95_low"], strict_m["ci95_high"], strict_m["p_value"]),
        ("Full-cohort t0-cloned CCW (k = 4)", cloned_m["pooled_hr"], cloned_m["ci95_low"], cloned_m["ci95_high"], cloned_m["p_value"]),
        ("Competing-risk live discharge (k = 4)", 0.668, 0.490, 0.912, 0.0110),
        ("Complete-lab 3 cohorts (k = 3)", 0.715, 0.526, 0.973, 0.0329),
        ("Unplanned + ventilated/infusion (k = 4)", 0.742, 0.603, 0.913, 0.0048),
        ("Unplanned emergency admissions (k = 4)", s_map["S-P3.2_Strictly_Unplanned_Emergency_Sepsis_Excl_Elective_PostOp"]["meta"]["pooled_hr"], s_map["S-P3.2_Strictly_Unplanned_Emergency_Sepsis_Excl_Elective_PostOp"]["meta"]["ci95_low"], s_map["S-P3.2_Strictly_Unplanned_Emergency_Sepsis_Excl_Elective_PostOp"]["meta"]["ci95_high"], s_map["S-P3.2_Strictly_Unplanned_Emergency_Sepsis_Excl_Elective_PostOp"]["meta"]["p_value"]),
        ("Vasopressor septic shock (k = 4)", s_map["S-P3.3a_Septic_Shock_Baseline_Vasopressor_Yes"]["meta"]["pooled_hr"], s_map["S-P3.3a_Septic_Shock_Baseline_Vasopressor_Yes"]["meta"]["ci95_low"], s_map["S-P3.3a_Septic_Shock_Baseline_Vasopressor_Yes"]["meta"]["ci95_high"], s_map["S-P3.3a_Septic_Shock_Baseline_Vasopressor_Yes"]["meta"]["p_value"]),
        ("Non-shock sepsis stratum (k = 4)", 0.565, 0.248, 1.290, 0.1754),
        ("Nonlinear GBM-ATO propensity (k = 4)", 0.717, 0.571, 0.901, 0.0043),
        ("Propofol+fentanyl both arms (k = 4)", 0.703, 0.552, 0.896, 0.0044),
        ("Low-to-mod 24 h propofol dose (k = 3)", s_map["S-P3.5a_Low_to_Moderate_24h_Dose_Propofol_vs_Midazolam"]["meta"]["pooled_hr"], s_map["S-P3.5a_Low_to_Moderate_24h_Dose_Propofol_vs_Midazolam"]["meta"]["ci95_low"], s_map["S-P3.5a_Low_to_Moderate_24h_Dose_Propofol_vs_Midazolam"]["meta"]["ci95_high"], s_map["S-P3.5a_Low_to_Moderate_24h_Dose_Propofol_vs_Midazolam"]["meta"]["p_value"]),
        ("Baseline MLR ≥ 0.70 stratum (k = 3)", 0.769, 0.629, 0.939, 0.0100),
        ("Empirical null K = 3 calibrated", 0.686, 0.382, 1.233, 0.2000),
    ]
    pd.DataFrame(forest_rows, columns=["specification", "hr", "ci95_low", "ci95_high", "p_value"]).to_csv(
        SRC_DIR / "Figure4a_p3_stress_test_specifications.csv", index=False
    )

    rev_f = forest_rows[::-1]
    assert np.all(np.array([x[1] for x in rev_f]) > 0), "Stress-test HRs must be positive"
    axA.axvline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.0)
    axA.axvspan(main_m["ci95_low"], main_m["ci95_high"], color=PALETTE["blue"], alpha=0.10, zorder=0)
    for i, (lbl, hr, lo, hi, pv) in enumerate(rev_f):
        is_top = i == len(rev_f) - 1
        is_wide = hi >= 1.0
        col = PALETTE["vermilion"] if is_top else (PALETTE["slate"] if is_wide else PALETTE["blue"])
        axA.plot([lo, hi], [i, i], color=col, linewidth=1.6 if is_top else 1.1)
        axA.plot(hr, i, marker="D" if is_top else ("s" if is_wide else "o"), color=col, markersize=4.5 if is_top else 3.5, markeredgecolor="black", markeredgewidth=1.0)
        axA.text(1.33, i, f"{hr:.2f} ({lo:.2f}–{hi:.2f})", va="center", ha="left", fontsize=5.2, fontweight="bold" if is_top else "normal")

    axA.set_yticks(range(len(rev_f)))
    axA.set_yticklabels([x[0] for x in rev_f], fontsize=5.2)
    axA.set_xscale("log")
    axA.set_xlim(0.22, 3.60)
    axA.set_xticks([0.3, 0.5, 0.7, 1.0, 1.2])
    axA.set_xticklabels(["0.3", "0.5", "0.7", "1.0", "1.2"], fontsize=5.3)
    axA.minorticks_off()
    axA.set_xlabel("Pooled 28-day mortality HR (log scale)")
    axA.set_title("Structural & clinical confounding stress-tests", pad=4)

    # --- Panel b: Closed Sedative Triangle & Published NEJM MENDS2 RCT Interval ---
    axB = fig.add_subplot(gs[1])
    add_nature_panel_label(fig, axB, "b", dx_pt=-24.0, dy_pt=6.5)

    dex_mid = s_map["S-P3.6a_Sedative_Triangle_Dexmedetomidine_vs_Midazolam_dPRS_0.691"]["meta"]
    prop_dex = s_map["S-P3.6b_MENDS2_RCT_Benchmark_Propofol_vs_Dexmedetomidine_dPRS_0.114"]["meta"]
    lor_mid = master["detailed_cohort_and_sensitivity_results"]["Tier2A_TriangularReplication_S2"]["runs_24h"]["overlap"]["meta"]

    comp_names = [
        "Prop vs\nMidaz\n(+0.805)",
        "Loraz vs\nMidaz\n(+1.259)",
        "Dex vs\nMidaz\n(+0.691)",
        "Prop vs\nDex\n(+0.114)",
    ]
    hrs_tri = np.array([main_m["pooled_hr"], lor_mid["pooled_hr"], dex_mid["pooled_hr"], prop_dex["pooled_hr"]])
    los_tri = np.array([main_m["ci95_low"], lor_mid["ci95_low"], dex_mid["ci95_low"], prop_dex["ci95_low"]])
    his_tri = np.array([main_m["ci95_high"], lor_mid["ci95_high"], dex_mid["ci95_high"], prop_dex["ci95_high"]])
    assert np.all(hrs_tri > 0), "Triangle HRs must be positive"
    cols_tri = [PALETTE["blue"], PALETTE["sky"], PALETTE["navy"], PALETTE["amber"]]

    x_t = np.array([0.0, 1.0, 2.0, 2.86])
    axB.axhline(1.0, color=PALETTE["ink"], linestyle="--", linewidth=1.0, label="Null equivalence (HR = 1.00)")

    for i in range(len(comp_names)):
        axB.errorbar(
            [x_t[i]], [hrs_tri[i]], yerr=[[hrs_tri[i] - los_tri[i]], [his_tri[i] - hrs_tri[i]]],
            fmt="o", color=cols_tri[i], markersize=5.2, elinewidth=1.3, capsize=3.0,
            markeredgecolor="black", markeredgewidth=1.0, zorder=5
        )

    mends_hr, mends_lo, mends_hi = 1.0 / 1.06, 1.0 / 1.52, 1.0 / 0.74
    axB.errorbar(
        [3.24], [mends_hr], yerr=[[mends_hr - mends_lo], [mends_hi - mends_hr]],
        fmt="D", color=PALETTE["vermilion"], markersize=5.2, elinewidth=1.3, capsize=3.0,
        markeredgecolor="black", markeredgewidth=1.0, zorder=6, label="MENDS2 RCT (NEJM 2021)"
    )

    lbl_positions = [
        (0.0, los_tri[0] * 0.80, f"{hrs_tri[0]:.2f}", "top"),
        (1.0, los_tri[1] * 0.82, f"{hrs_tri[1]:.2f}", "top"),
        (2.0, his_tri[2] * 1.12, f"{hrs_tri[2]:.2f}", "bottom"),
        (2.76, his_tri[3] * 1.12, f"{hrs_tri[3]:.2f}", "bottom"),
        (3.30, mends_hi * 1.10, f"{mends_hr:.2f}", "bottom"),
    ]
    for lx, ly, ltxt, lva in lbl_positions:
        axB.text(lx, ly, ltxt, ha="center", va=lva, fontsize=5.4, fontweight="bold")

    axB.set_xticks([0.0, 1.0, 2.0, 3.05])
    axB.set_xticklabels(comp_names, fontsize=5.3)
    axB.set_xlim(-0.48, 3.68)
    axB.set_yscale("log")
    axB.set_ylim(0.14, 3.95)
    axB.set_yticks([0.25, 0.5, 1.0, 2.0])
    axB.set_yticklabels(["0.25", "0.5", "1.0", "2.0"], fontsize=5.4)
    axB.minorticks_off()
    axB.set_ylabel("28-day / RCT mortality HR (log scale)")
    axB.set_title("Sedative triangle & MENDS2 benchmark", pad=4)
    axB.text(
        0.38, 0.04,
        "Prop vs Dex TTE: 0.96 (0.78–1.19)\nMENDS2 RCT: 0.94 (0.66–1.35)",
        transform=axB.transAxes, fontsize=5.2, color=PALETTE["ink"]
    )
    axB.legend(loc="upper left", frameon=False, fontsize=5.3)

    fig.subplots_adjust(left=0.22, right=0.97, top=0.91, bottom=0.14)
    save_bundle(fig, "Figure4_Sensitivity_StressTest_and_MENDS2_Triangle", [axA, axB], ["a", "b"])


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)

    audit = json.loads((PROJECT_DIR / "outputs/post_osf_supplement/nature_reviewer_reconciliation_audit.json").read_text(encoding="utf-8"))
    pre_audit = json.loads((PROJECT_DIR / "outputs/post_osf_supplement/pre_submission_fairness_dca_audit.json").read_text(encoding="utf-8"))

    print("[1/5] Building Table 1 baseline characteristics...", flush=True)
    t1 = build_table1_baseline()
    print(t1[["cohort", "n_patients", "mort_28d_n_pct", "mlr_available_n_pct"]].to_string(index=False), flush=True)

    print("\n[2/5] Rendering Figure 1 (a-d) + strict alignment gate...", flush=True)
    plot_figure1(audit, pre_audit)

    print("[3/5] Rendering Figure 2 (a-d) + strict alignment gate...", flush=True)
    plot_figure2(audit)

    print("[4/5] Computing all-15-feature SMDs & competing-risk curves and rendering Figure 3 (a-d)...", flush=True)
    smd_df, curve_df = compute_p3_love_and_competing_risk_curves()
    plot_figure3(smd_df, curve_df, audit)

    print("[5/5] Rendering Figure 4 (a-b) + strict alignment gate...", flush=True)
    plot_figure4(audit)

    print(f"\n[DONE] All Nature Portfolio figures and QA manifests exported to: {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
