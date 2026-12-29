#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_pre_submission_statistics_fairness_dca.py
Pre-submission statistical audit for npj Digital Medicine (`nature-statistics`):
  1. Verifies SHA-256 non-destructive integrity of the sealed outcome vault.
  2. Computes per-compound (n = 16) Pearson r and 2,000-draw compound-cluster bootstrap
     95% CIs across ALL FOUR PBMC myeloid calibration models (including MLP finetune).
  3. Computes exact finite scientific-notation two-sided P values for all 11 OSF target
     trials and all 34 cohort-level estimates (eliminating any 'P < 0.0001' truncation).
  4. Executes Trial P3 (Propofol vs Midazolam, N = 10,529) Subgroup Fairness audit across:
       - Sex (Female vs Male)
       - Age (< 65 years vs >= 65 years)
       - Geographic region (Europe [AmsterdamUMCdb + HiRID] vs United States [eICU-CRD + MC-MED])
     with overlap-weighted HRs, 95% CIs, exact P values, and two-sided Wald P_interaction.
  5. Computes Trial P3 28-day mortality model calibration (E/O ratio, calibration slope,
     Brier score, AUROC) and Vickers-Elkin Decision Curve Analysis (DCA) clinical net
     benefit (both prognostic risk DCA across p_t in [5%, 30%] and cross-fitted causal
     treatment-rule net avoidable deaths per 100 patients across required ARD thresholds).
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from importlib import import_module
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import safetensors.torch
import statsmodels.api as sm
import torch
from scipy.stats import norm, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
LOCAL_MODEL_DIR = Path(
    r"H:\Google Drive\0.Databases\14_AI_Foundation_Models_and_Embeddings\01_SingleCell_and_Perturbation_Models\CellGemma-E4B"
)
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
EXPECTED_VAULT_SHA256 = "d9050a44c095a26ea65e99cd6468ec6e7ae2e20c31f755a717c297e479368f48"
OUT_JSON = PROJECT_DIR / "outputs/post_osf_supplement/pre_submission_fairness_dca_audit.json"
TBL_DIR = PROJECT_DIR / "manuscript/tables"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_p_from_hr_ci(hr: float, ci_low: float, ci_high: float) -> Tuple[float, str]:
    lhr = math.log(float(hr))
    se = (math.log(float(ci_high)) - math.log(float(ci_low))) / (2.0 * 1.959963984540054)
    z = abs(lhr) / max(se, 1e-15)
    p = float(2.0 * norm.sf(z))
    if p < 1e-4:
        exp_i = int(math.floor(math.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp_i)
        p_str = f"{mant:.2f}e{exp_i}"
    else:
        p_str = f"{p:.4f}"
    return p, p_str


# ==============================================================================
# 1. All-4-Method PBMC Unseen-Compound (n = 16) Pearson r & Cluster Bootstrap
# ==============================================================================
def audit_all4_pbmc_methods() -> Dict:
    cal_mod = import_module("02_pbmc_calibration_pipeline")
    scr_mod = import_module("05_sepsis_ms1_virtual_screen")
    work = PROJECT_DIR / "calibration_pbmc"

    meta_df = pd.read_parquet(work / "samples_meta.parquet")
    npz = np.load(work / "expression_arrays.npz", allow_pickle=False)
    genes = [str(g).upper() for g in npz["genes"]]
    ctrl_mat = npz["ctrl_mat"]
    post_mat = npz["post_mat"]
    mean_delta = npz["mean_delta_global"]

    cache_map = {}
    with open(work / "stage1_cache.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                cache_map[int(obj["sample_idx"])] = str(obj["text"])

    prev_audit = json.loads(
        (PROJECT_DIR / "outputs/post_osf_supplement/nature_reviewer_reconciliation_audit.json").read_text(encoding="utf-8")
    )["pbmc_calibration_audit"]
    prev_map = {int(r["sample_idx"]): r for r in prev_audit["per_compound_16_unseen"]}

    dec_cfg = json.loads((work / "decoder_pbmc_calibrated/config.json").read_text(encoding="utf-8"))
    hdims = tuple(dec_cfg.get("hidden_dims", [32, 32, 32]))
    in_dim = int(dec_cfg.get("input_dim", 12))

    mlp_dec = cal_mod.ExpressionDecoder(input_dim=in_dim, hidden_dims=hdims)
    st_mlp = safetensors.torch.load_file(str(work / "decoder_pbmc_calibrated/model.safetensors"))
    for sfx in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
        if f"bn0.{sfx}" in st_mlp and f"mlp.0.{sfx}" not in st_mlp:
            st_mlp[f"mlp.0.{sfx}"] = st_mlp[f"bn0.{sfx}"]
    mlp_dec.load_state_dict(st_mlp)
    mlp_dec.eval()

    val_rows = meta_df[(meta_df["cell_type"] == "Myeloid cells") & (meta_df["split"] == "val_unseen_drug")].copy()
    val_cached = [idx for idx in val_rows.index.tolist() if idx in cache_map]

    per_drug = []
    all_true, all_mlp, all_ms = [], [], []
    for idx in val_cached:
        ctrl = ctrl_mat[idx]
        post = post_mat[idx]
        base = np.maximum(0.0, ctrl + mean_delta)
        true_lfc = post - ctrl
        ms_lfc = base - ctrl

        feats, c_vals, g_idxs = cal_mod.build_gene_features_from_tokens(cache_map[idx], genes, base)
        pred_res_mlp = np.zeros_like(ctrl, dtype=np.float32)
        if len(g_idxs) > 0:
            t_f = torch.from_numpy(feats)
            t_c = torch.from_numpy(c_vals)
            with torch.no_grad():
                pred_res_mlp[g_idxs] = mlp_dec(t_f, t_c).squeeze(-1).numpy()

        mlp_lfc = ms_lfc + pred_res_mlp
        r_mlp, _ = pearsonr(true_lfc, mlp_lfc)
        r_ms, _ = pearsonr(true_lfc, ms_lfc)

        all_true.append(true_lfc)
        all_mlp.append(mlp_lfc)
        all_ms.append(ms_lfc)

        pr = prev_map[int(idx)]
        per_drug.append(
            {
                "sample_idx": int(idx),
                "drug_name": str(meta_df.loc[idx, "drug_name"]),
                "raw_pearson_zeroshot": float(pr["raw_pearson_zeroshot"]),
                "raw_pearson_mlp_finetune": round(float(r_mlp), 5),
                "raw_pearson_meanshift": round(float(r_ms), 5),
                "raw_pearson_calibrated": float(pr["raw_pearson_calibrated"]),
            }
        )

    rng = np.random.default_rng(20261224)
    T_m = np.stack(all_true)
    F_m = np.stack(all_mlp)
    M_m = np.stack(all_ms)
    n_c = len(val_cached)
    b_mlp, b_ms = [], []
    for _ in range(2000):
        bi = rng.integers(0, n_c, size=n_c)
        tb = T_m[bi].ravel()
        b_mlp.append(float(np.corrcoef(tb, F_m[bi].ravel())[0, 1]))
        b_ms.append(float(np.corrcoef(tb, M_m[bi].ravel())[0, 1]))

    prev_boot = prev_audit["compound_cluster_bootstrap_2000"]
    return {
        "n_unseen_compounds": n_c,
        "per_compound_16_all4": per_drug,
        "compound_cluster_bootstrap_2000_all4": {
            "zeroshot_ci95": prev_boot["zeroshot_ci95"],
            "mlp_finetune_ci95": [round(float(np.percentile(b_mlp, 2.5)), 4), round(float(np.percentile(b_mlp, 97.5)), 4)],
            "meanshift_ci95": [round(float(np.percentile(b_ms, 2.5)), 4), round(float(np.percentile(b_ms, 97.5)), 4)],
            "calibrated_ci95": prev_boot["calibrated_ci95"],
        },
    }


# ==============================================================================
# 2. Exact Finite P-Value Audit Across All 11 OSF Trials & All 34 Cohort Estimates
# ==============================================================================
def audit_exact_p_values() -> Dict:
    master = json.loads((PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.json").read_text(encoding="utf-8"))
    det = master["detailed_cohort_and_sensitivity_results"]

    cohort_exact_p = []
    for tier, d_trial in det.items():
        sc = d_trial["chosen_primary_scheme"]
        run = d_trial["runs_24h"][sc]
        m = run["meta"]
        p_pool_calc, p_pool_str = exact_p_from_hr_ci(m["pooled_hr"], m["ci95_low"], m["ci95_high"])
        for c in run["per_cohort"]:
            pv_raw = float(c["p_value"])
            pv_calc, pv_str = exact_p_from_hr_ci(c["hr"], c["ci95_low"], c["ci95_high"])
            pv_best = pv_raw if pv_raw > 0 else pv_calc
            if pv_best < 1e-4:
                exp_i = int(math.floor(math.log10(max(pv_best, 1e-300))))
                mant = pv_best / (10.0 ** exp_i)
                best_str = f"{mant:.2f}e{exp_i}"
            else:
                best_str = f"{pv_best:.4f}"
            cohort_exact_p.append(
                {
                    "osf_tier": tier,
                    "cohort": c["cohort"],
                    "scheme": sc,
                    "n_a": int(c["n_initiators_a"]),
                    "n_b": int(c["n_initiators_b"]),
                    "hr": float(c["hr"]),
                    "ci95_low": float(c["ci95_low"]),
                    "ci95_high": float(c["ci95_high"]),
                    "exact_p": pv_best,
                    "exact_p_formatted": best_str,
                    "pooled_exact_p_formatted": p_pool_str,
                }
            )
    return {"all_34_cohort_exact_p_values": cohort_exact_p}


# ==============================================================================
# 3. Trial P3 Subgroup Fairness (Sex, Age <65 vs >=65, Region EU vs US)
# ==============================================================================
def audit_p3_subgroup_fairness() -> Dict:
    tte_mod = import_module("07_clone_censor_weight_tte")
    cohort_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(VAULT_PATH)
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    def run_pooled_stratum(sub_filter_fn, allowed_cohorts=None) -> Dict:
        cohorts = allowed_cohorts or ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]
        lhrs, ses, per_coh = [], [], []
        tot_a, tot_b = 0, 0
        for coh in cohorts:
            c_sub = cohort_df[cohort_df["cohort"] == coh].copy()
            c_sub = c_sub[sub_filter_fn(c_sub)].copy()
            e_sub = exp_df[exp_df["cohort"] == coh].copy()
            o_sub = outcomes_df[outcomes_df["cohort"] == coh].copy()
            res = tte_mod.run_single_cohort_ccw_tte(
                c_sub, e_sub, o_sub,
                atc4_code="N01AX_SED",
                drug_a="Propofol",
                drug_b="Midazolam",
                grace_hours=24.0,
                weight_scheme="overlap",
            )
            if res is not None:
                lhr = math.log(float(res["hr"]))
                se = (math.log(float(res["ci95_high"])) - math.log(float(res["ci95_low"]))) / (2.0 * 1.959963984540054)
                lhrs.append(lhr)
                ses.append(se)
                tot_a += int(res["n_initiators_a"])
                tot_b += int(res["n_initiators_b"])
                per_coh.append(
                    {
                        "cohort": coh,
                        "n_a": int(res["n_initiators_a"]),
                        "n_b": int(res["n_initiators_b"]),
                        "hr": round(float(res["hr"]), 4),
                        "ci95_low": round(float(res["ci95_low"]), 4),
                        "ci95_high": round(float(res["ci95_high"]), 4),
                        "p_value": float(res["p_value"]),
                        "max_smd": round(float(res["max_smd_ipcw"]), 4),
                    }
                )
        meta = tte_mod.random_effects_meta(lhrs, ses)
        se_re = (math.log(float(meta["ci95_high"])) - math.log(float(meta["ci95_low"]))) / (2.0 * 1.959963984540054)
        _, p_fmt = exact_p_from_hr_ci(meta["pooled_hr"], meta["ci95_low"], meta["ci95_high"])
        return {
            "n_cohorts": int(meta["n_cohorts"]),
            "total_n_propofol": tot_a,
            "total_n_midazolam": tot_b,
            "total_n": tot_a + tot_b,
            "pooled_hr": float(meta["pooled_hr"]),
            "ci95_low": float(meta["ci95_low"]),
            "ci95_high": float(meta["ci95_high"]),
            "p_value": float(meta["p_value"]),
            "p_formatted": p_fmt,
            "I2_pct": float(meta["I2_pct"]),
            "log_hr": math.log(float(meta["pooled_hr"])),
            "se_log_hr": se_re,
            "per_cohort": per_coh,
        }

    def wald_interaction(g1: Dict, g2: Dict) -> Dict:
        diff = g1["log_hr"] - g2["log_hr"]
        se_diff = math.sqrt(g1["se_log_hr"] ** 2 + g2["se_log_hr"] ** 2)
        z = abs(diff) / max(se_diff, 1e-12)
        p_int = float(2.0 * norm.sf(z))
        ror = math.exp(diff)
        return {
            "ratio_of_hrs": round(ror, 4),
            "ror_ci95": [round(math.exp(diff - 1.96 * se_diff), 4), round(math.exp(diff + 1.96 * se_diff), 4)],
            "z_stat": round(z, 4),
            "p_interaction": round(p_int, 4),
        }

    sex_female = run_pooled_stratum(lambda df: df["sex"].astype(str) != "M")
    sex_male = run_pooled_stratum(lambda df: df["sex"].astype(str) == "M")
    sex_int = wald_interaction(sex_female, sex_male)

    age_young = run_pooled_stratum(lambda df: pd.to_numeric(df["age"], errors="coerce") < 65.0)
    age_older = run_pooled_stratum(lambda df: pd.to_numeric(df["age"], errors="coerce") >= 65.0)
    age_int = wald_interaction(age_older, age_young)

    reg_eu = run_pooled_stratum(lambda df: pd.Series(True, index=df.index), allowed_cohorts=["AmsterdamUMCdb_v1.0.2", "HiRID_v1.1.1"])
    reg_us = run_pooled_stratum(lambda df: pd.Series(True, index=df.index), allowed_cohorts=["eICU-CRD_v2.0", "MC-MED_v1.0.1"])
    reg_int = wald_interaction(reg_eu, reg_us)

    fairness_rows = [
        {
            "dimension": "Sex",
            "subgroup": "Female",
            "k_cohorts": sex_female["n_cohorts"],
            "n_propofol": sex_female["total_n_propofol"],
            "n_midazolam": sex_female["total_n_midazolam"],
            "pooled_hr": sex_female["pooled_hr"],
            "ci95_low": sex_female["ci95_low"],
            "ci95_high": sex_female["ci95_high"],
            "p_value": sex_female["p_formatted"],
            "I2_pct": sex_female["I2_pct"],
            "p_interaction": sex_int["p_interaction"],
        },
        {
            "dimension": "Sex",
            "subgroup": "Male",
            "k_cohorts": sex_male["n_cohorts"],
            "n_propofol": sex_male["total_n_propofol"],
            "n_midazolam": sex_male["total_n_midazolam"],
            "pooled_hr": sex_male["pooled_hr"],
            "ci95_low": sex_male["ci95_low"],
            "ci95_high": sex_male["ci95_high"],
            "p_value": sex_male["p_formatted"],
            "I2_pct": sex_male["I2_pct"],
            "p_interaction": sex_int["p_interaction"],
        },
        {
            "dimension": "Age",
            "subgroup": "< 65 years",
            "k_cohorts": age_young["n_cohorts"],
            "n_propofol": age_young["total_n_propofol"],
            "n_midazolam": age_young["total_n_midazolam"],
            "pooled_hr": age_young["pooled_hr"],
            "ci95_low": age_young["ci95_low"],
            "ci95_high": age_young["ci95_high"],
            "p_value": age_young["p_formatted"],
            "I2_pct": age_young["I2_pct"],
            "p_interaction": age_int["p_interaction"],
        },
        {
            "dimension": "Age",
            "subgroup": ">= 65 years",
            "k_cohorts": age_older["n_cohorts"],
            "n_propofol": age_older["total_n_propofol"],
            "n_midazolam": age_older["total_n_midazolam"],
            "pooled_hr": age_older["pooled_hr"],
            "ci95_low": age_older["ci95_low"],
            "ci95_high": age_older["ci95_high"],
            "p_value": age_older["p_formatted"],
            "I2_pct": age_older["I2_pct"],
            "p_interaction": age_int["p_interaction"],
        },
        {
            "dimension": "Region",
            "subgroup": "Europe (NL + CH)",
            "k_cohorts": reg_eu["n_cohorts"],
            "n_propofol": reg_eu["total_n_propofol"],
            "n_midazolam": reg_eu["total_n_midazolam"],
            "pooled_hr": reg_eu["pooled_hr"],
            "ci95_low": reg_eu["ci95_low"],
            "ci95_high": reg_eu["ci95_high"],
            "p_value": reg_eu["p_formatted"],
            "I2_pct": reg_eu["I2_pct"],
            "p_interaction": reg_int["p_interaction"],
        },
        {
            "dimension": "Region",
            "subgroup": "United States (2 cohorts)",
            "k_cohorts": reg_us["n_cohorts"],
            "n_propofol": reg_us["total_n_propofol"],
            "n_midazolam": reg_us["total_n_midazolam"],
            "pooled_hr": reg_us["pooled_hr"],
            "ci95_low": reg_us["ci95_low"],
            "ci95_high": reg_us["ci95_high"],
            "p_value": reg_us["p_formatted"],
            "I2_pct": reg_us["I2_pct"],
            "p_interaction": reg_int["p_interaction"],
        },
    ]
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fairness_rows).to_csv(TBL_DIR / "TableS6b_P3_Subgroup_Fairness_Audit.csv", index=False)

    return {
        "sex_female": sex_female,
        "sex_male": sex_male,
        "sex_interaction": sex_int,
        "age_under_65": age_young,
        "age_65_or_older": age_older,
        "age_interaction": age_int,
        "region_europe": reg_eu,
        "region_us": reg_us,
        "region_interaction": reg_int,
    }


# ==============================================================================
# 4. Counterfactual 28-Day Risk Calibration & Vickers-Elkin Decision Curve Analysis
# ==============================================================================
def audit_p3_calibration_and_dca() -> Dict:
    tte_mod = import_module("07_clone_censor_weight_tte")
    cohort_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(VAULT_PATH)
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    cohort_cal_rows = []
    all_y_true, all_p_pred, all_p_prop, all_p_mid, all_arm, all_ex, all_w_ow, all_mlr, all_coh = (
        [], [], [], [], [], [], [], [], []
    )

    for coh_name in ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]:
        sub_c = cohort_df[cohort_df["cohort"] == coh_name].copy()
        sub_e = exp_df[(exp_df["cohort"] == coh_name) & (exp_df["atc4_code"] == "N01AX_SED")].copy()
        prev = set(sub_e[sub_e["first_exposure_hours_from_t0"] < -0.5]["stay_id"])
        elig = sub_c[~sub_c["stay_id"].isin(prev)].merge(
            outcomes_df[outcomes_df["cohort"] == coh_name], on="stay_id"
        ).reset_index(drop=True)

        init_a = sub_e[sub_e["generic_name"] == "Propofol"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
        init_b = sub_e[sub_e["generic_name"] == "Midazolam"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
        t_a = np.array([init_a.get(s, np.inf) for s in elig["stay_id"]])
        t_b = np.array([init_b.get(s, np.inf) for s in elig["stay_id"]])
        adh_a = (t_a <= 24.0) & (t_a < t_b)
        adh_b = (t_b <= 24.0) & (t_b < t_a)
        adh_mask = adh_a | adh_b

        sub = elig[adh_mask].reset_index(drop=True)
        X_cov, _ = tte_mod.build_design_matrix(sub)
        y_arm = adh_a[adh_mask].astype(int)
        t_obs = np.clip(sub["followup_hours_from_t0"].values.astype(float), 0.5, 672.0)
        y_28d = np.where(t_obs <= 672.0, sub["mortality_primary"].values.astype(int), 0)
        mlr_raw = pd.to_numeric(sub["baseline_mlr"], errors="coerce").values.astype(float)
        has_mlr = ~np.isnan(mlr_raw)
        mlr_high = np.where(has_mlr, (mlr_raw >= 0.70).astype(float), 0.0)

        # 5-fold cross-fitted propensity & counterfactual 28-day mortality risk model
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261229)
        oof_ex = np.zeros(len(sub), dtype=float)
        oof_p_factual = np.zeros(len(sub), dtype=float)
        oof_p_prop = np.zeros(len(sub), dtype=float)
        oof_p_mid = np.zeros(len(sub), dtype=float)

        for tr_idx, va_idx in skf.split(X_cov, y_28d):
            ps_clf = LogisticRegression(C=1.0, max_iter=500).fit(X_cov[tr_idx], y_arm[tr_idx])
            ex_tr = np.clip(ps_clf.predict_proba(X_cov[tr_idx])[:, 1], 0.02, 0.98)
            ex_va = np.clip(ps_clf.predict_proba(X_cov[va_idx])[:, 1], 0.02, 0.98)
            oof_ex[va_idx] = ex_va

            w_tr = np.where(y_arm[tr_idx] == 1, 1.0 - ex_tr, ex_tr)
            w_tr = w_tr / np.mean(w_tr)

            # Build outcome features including treatment arm and arm x high-MLR interaction when MLR exists
            if has_mlr.sum() >= 50:
                X_out_tr = np.column_stack([X_cov[tr_idx], y_arm[tr_idx], y_arm[tr_idx] * mlr_high[tr_idx]])
                X_va_factual = np.column_stack([X_cov[va_idx], y_arm[va_idx], y_arm[va_idx] * mlr_high[va_idx]])
                X_va_prop = np.column_stack([X_cov[va_idx], np.ones(len(va_idx)), mlr_high[va_idx]])
                X_va_mid = np.column_stack([X_cov[va_idx], np.zeros(len(va_idx)), np.zeros(len(va_idx))])
            else:
                X_out_tr = np.column_stack([X_cov[tr_idx], y_arm[tr_idx]])
                X_va_factual = np.column_stack([X_cov[va_idx], y_arm[va_idx]])
                X_va_prop = np.column_stack([X_cov[va_idx], np.ones(len(va_idx))])
                X_va_mid = np.column_stack([X_cov[va_idx], np.zeros(len(va_idx))])

            out_clf = LogisticRegression(C=1.0, max_iter=500).fit(X_out_tr, y_28d[tr_idx], sample_weight=w_tr)
            oof_p_factual[va_idx] = np.clip(out_clf.predict_proba(X_va_factual)[:, 1], 1e-4, 1.0 - 1e-4)
            oof_p_prop[va_idx] = np.clip(out_clf.predict_proba(X_va_prop)[:, 1], 1e-4, 1.0 - 1e-4)
            oof_p_mid[va_idx] = np.clip(out_clf.predict_proba(X_va_mid)[:, 1], 1e-4, 1.0 - 1e-4)

        w_ow = np.where(y_arm == 1, 1.0 - oof_ex, oof_ex)
        w_ow = w_ow / np.mean(w_ow)

        # Calibration metrics (out-of-fold)
        eo_ratio = float(np.mean(oof_p_factual) / max(np.mean(y_28d), 1e-8))
        brier = float(brier_score_loss(y_28d, oof_p_factual))
        auroc = float(roc_auc_score(y_28d, oof_p_factual))
        logit_p = np.log(oof_p_factual / (1.0 - oof_p_factual))
        cal_glm = sm.GLM(y_28d, sm.add_constant(logit_p), family=sm.families.Binomial()).fit(disp=0)
        cal_intercept = float(cal_glm.params[0])
        cal_slope = float(cal_glm.params[1])

        ps_eo = float(np.mean(oof_ex) / max(np.mean(y_arm), 1e-8))
        ps_brier = float(brier_score_loss(y_arm, oof_ex))

        cohort_cal_rows.append(
            {
                "cohort": coh_name,
                "n_initiators": int(len(sub)),
                "observed_28d_mortality_pct": round(float(np.mean(y_28d) * 100.0), 2),
                "predicted_28d_mortality_pct": round(float(np.mean(oof_p_factual) * 100.0), 2),
                "eo_ratio": round(eo_ratio, 4),
                "calibration_intercept": round(cal_intercept, 4),
                "calibration_slope": round(cal_slope, 4),
                "brier_score": round(brier, 4),
                "auroc": round(auroc, 4),
                "propensity_eo_ratio": round(ps_eo, 4),
                "propensity_brier_score": round(ps_brier, 4),
            }
        )

        all_y_true.append(y_28d)
        all_p_pred.append(oof_p_factual)
        all_p_prop.append(oof_p_prop)
        all_p_mid.append(oof_p_mid)
        all_arm.append(y_arm)
        all_ex.append(oof_ex)
        all_w_ow.append(w_ow)
        all_mlr.append(mlr_raw)
        all_coh.extend([coh_name] * len(sub))

    y_all = np.concatenate(all_y_true)
    p_all = np.concatenate(all_p_pred)
    p_prop_all = np.concatenate(all_p_prop)
    p_mid_all = np.concatenate(all_p_mid)
    arm_all = np.concatenate(all_arm)
    ex_all = np.concatenate(all_ex)
    mlr_all = np.concatenate(all_mlr)

    # Pooled calibration across N = 10,529 initiators
    logit_all = np.log(p_all / (1.0 - p_all))
    cal_pool = sm.GLM(y_all, sm.add_constant(logit_all), family=sm.families.Binomial()).fit(disp=0)
    pooled_calibration = {
        "n_total": int(len(y_all)),
        "observed_28d_mortality_pct": round(float(np.mean(y_all) * 100.0), 2),
        "predicted_28d_mortality_pct": round(float(np.mean(p_all) * 100.0), 2),
        "eo_ratio": round(float(np.mean(p_all) / np.mean(y_all)), 4),
        "calibration_intercept": round(float(cal_pool.params[0]), 4),
        "calibration_slope": round(float(cal_pool.params[1]), 4),
        "brier_score": round(float(brier_score_loss(y_all, p_all)), 4),
        "auroc": round(float(roc_auc_score(y_all, p_all)), 4),
    }

    # (A) Standard Vickers-Elkin (2006) Prognostic Risk-Model Decision Curve Analysis across p_t in [5%, 30%]
    prognostic_dca = []
    N_tot = float(len(y_all))
    prev = float(np.mean(y_all))
    for pt in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        pos = p_all >= pt
        tp = float(np.sum((y_all == 1) & pos))
        fp = float(np.sum((y_all == 0) & pos))
        w_odds = pt / (1.0 - pt)
        nb_model = (tp / N_tot) - (fp / N_tot) * w_odds
        nb_all = prev - (1.0 - prev) * w_odds
        prognostic_dca.append(
            {
                "threshold_prob_pct": int(round(pt * 100)),
                "nb_counterfactual_model_per_100": round(nb_model * 100.0, 3),
                "nb_treat_all_per_100": round(nb_all * 100.0, 3),
                "nb_treat_none_per_100": 0.0,
                "gain_over_treat_all_per_100": round((nb_model - max(nb_all, 0.0)) * 100.0, 3),
            }
        )

    # (B) Causal Treatment-Decision Net Benefit (Vickers, Kramer & Baker 2007 / AIPW Net Avoidable 28-Day Deaths per 100 Patients)
    # AIPW pseudo-outcome for individual 28-day mortality reduction (Midazolam R0 minus Propofol R1):
    # psi_i = [mu_0(X_i) - mu_1(X_i)] + (1 - A_i)/(1 - e(X_i))*(Y_i - mu_0(X_i)) - A_i/e(X_i)*(Y_i - mu_1(X_i))
    aipw_benefit = (
        (p_mid_all - p_prop_all)
        + ((1.0 - arm_all) / (1.0 - ex_all)) * (y_all - p_mid_all)
        - (arm_all / ex_all) * (y_all - p_prop_all)
    )
    ow_global = ex_all * (1.0 - ex_all)
    ow_norm = ow_global / np.sum(ow_global)

    # Also evaluate within the 3 observed-MLR cohorts (n = 3,726) comparing:
    #   (1) Midazolam default (NB = 0),
    #   (2) Universal Propofol-first for all sedated sepsis patients,
    #   (3) Endotype-targeted Propofol prioritization (MLR >= 0.70 OR out-of-fold CATE >= delta_t)
    obs_mlr_mask = ~np.isnan(mlr_all)
    aipw_mlr = aipw_benefit[obs_mlr_mask]
    cate_oof_mlr = (p_mid_all - p_prop_all)[obs_mlr_mask]
    mlr_sub = mlr_all[obs_mlr_mask]
    ow_mlr = ow_global[obs_mlr_mask]
    ow_mlr_norm = ow_mlr / np.sum(ow_mlr)

    causal_dca = []
    for dt in (0.00, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10):
        # Full 4-cohort overlap-weighted universal Propofol net benefit per 100 patients
        nb_univ_all4 = float(np.sum(ow_norm * (aipw_benefit - dt)) * 100.0)
        # Observed-MLR 3-cohort universal Propofol vs CATE/MLR-guided Propofol net benefit per 100 patients
        nb_univ_mlr3 = float(np.sum(ow_mlr_norm * (aipw_mlr - dt)) * 100.0)
        sel_mlr_high = mlr_sub >= 0.70
        nb_mlr070 = float(np.sum(ow_mlr_norm[sel_mlr_high] * (aipw_mlr[sel_mlr_high] - dt)) * 100.0)
        sel_cate = cate_oof_mlr >= dt
        nb_cate_guided = float(np.sum(ow_mlr_norm[sel_cate] * (aipw_mlr[sel_cate] - dt)) * 100.0)
        causal_dca.append(
            {
                "required_ard_threshold_pct": round(dt * 100.0, 1),
                "nb_universal_propofol_all4_per_100": round(nb_univ_all4, 3),
                "nb_universal_propofol_obs_mlr3_per_100": round(nb_univ_mlr3, 3),
                "nb_mlr_ge_070_selective_per_100": round(nb_mlr070, 3),
                "nb_oof_cate_guided_per_100": round(nb_cate_guided, 3),
                "nb_midazolam_default_per_100": 0.0,
                "pct_treated_cate_guided": round(float(np.mean(sel_cate) * 100.0), 1),
            }
        )

    pd.DataFrame(cohort_cal_rows).to_csv(TBL_DIR / "TableS6c_P3_Calibration_Diagnostics.csv", index=False)
    pd.DataFrame(causal_dca).to_csv(TBL_DIR / "TableS6d_P3_Causal_Decision_Curve_Net_Benefit.csv", index=False)

    return {
        "per_cohort_calibration": cohort_cal_rows,
        "pooled_calibration": pooled_calibration,
        "prognostic_vickers_elkin_dca": prognostic_dca,
        "causal_treatment_rule_dca": causal_dca,
    }


def main() -> None:
    sha_before = sha256_file(VAULT_PATH)
    assert sha_before.lower() == EXPECTED_VAULT_SHA256, f"Vault SHA-256 mismatch before run: {sha_before}"

    print("[1/4] Auditing all 4 PBMC calibration models (n = 16 unseen compounds + cluster bootstrap)...", flush=True)
    pbmc_all4 = audit_all4_pbmc_methods()

    print("[2/4] Auditing exact finite two-sided P values across all 11 trials (34 cohort rows)...", flush=True)
    exact_p = audit_exact_p_values()

    print("[3/4] Executing Trial P3 subgroup fairness audit (Sex, Age, Transatlantic Region)...", flush=True)
    fairness = audit_p3_subgroup_fairness()

    print("[4/4] Computing Trial P3 out-of-fold calibration & Vickers-Elkin Decision Curve Analysis...", flush=True)
    cal_dca = audit_p3_calibration_and_dca()

    sha_after = sha256_file(VAULT_PATH)
    assert sha_after.lower() == EXPECTED_VAULT_SHA256, f"Vault SHA-256 changed: {sha_after}"

    out = {
        "vault_sha256_verified": sha_after,
        "pbmc_all4_methods_audit": pbmc_all4,
        "exact_p_values_audit": exact_p,
        "p3_subgroup_fairness_audit": fairness,
        "p3_calibration_and_dca_audit": cal_dca,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== SUMMARY OF PRE-SUBMISSION STATISTICAL AUDIT ===", flush=True)
    print("MLP Finetune 95% cluster CI:", pbmc_all4["compound_cluster_bootstrap_2000_all4"]["mlp_finetune_ci95"])
    p3_rows = [r for r in exact_p["all_34_cohort_exact_p_values"] if r["osf_tier"] == "Tier1_Primary_P3"]
    print("Trial P3 exact cohort P values:", [(r["cohort"], r["exact_p_formatted"]) for r in p3_rows])
    for k_name in ("sex_female", "sex_male", "age_under_65", "age_65_or_older", "region_europe", "region_us"):
        g = fairness[k_name]
        print(f"  {k_name}: n={g['total_n_propofol']}/{g['total_n_midazolam']}, HR={g['pooled_hr']} ({g['ci95_low']}-{g['ci95_high']}), P={g['p_formatted']}")
    print("Interactions (Sex, Age, Region):", fairness["sex_interaction"]["p_interaction"], fairness["age_interaction"]["p_interaction"], fairness["region_interaction"]["p_interaction"])
    print("Pooled 28d calibration:", cal_dca["pooled_calibration"])
    print("Causal DCA (avoidable 28d deaths / 100 patients):", json.dumps(cal_dca["causal_treatment_rule_dca"], indent=2))
    print("Prognostic DCA:", json.dumps(cal_dca["prognostic_vickers_elkin_dca"], indent=2))
    print(f"[DONE] Saved audit JSON -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
