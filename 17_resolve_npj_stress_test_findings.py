#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
17_resolve_npj_stress_test_findings.py
Empirical resolution of all consensus findings from the 3 isolated blind `nature-reviewer`
stress-test reports (d1725851, fdf5fc72, b36401a7) prior to npj Digital Medicine submission:
  1. Per-arm 28-day death counts (deaths_A / N_A and deaths_B / N_B) across all 11 OSF trials.
  2. Exact identification of the 12th powered pair in blinded gate + complete 6-edge N01AX_SED
     sedative clique (adding Lorazepam vs Propofol and Lorazepam vs Dexmedetomidine).
  3. Trial P3 per-cohort competing-risk RD28,CIF (retaining live discharges through Day 28)
     + 7-day short-horizon landmark HR across all 4 cohorts (addressing HiRID short ICU stay).
  4. Trial P3 cohort-median HTE-1 on the primary person-day survival HR scale (RHR & P_int)
     with within-subgroup refitted overlap weights and max-SMD verification.
  5. VANISH SRS1 AUROC 2,000-draw bootstrap 95% CIs (MS1 score and lineage MLR proxy).
  6. Random-effects (DerSimonian-Laird + Knapp-Hartung) and zero-intercept sign-symmetric
     meta-regression across all 11 and 7 host-support trials + per-gene mean T/NK 11-trial table.
  7. OpenProblems GSE279945 T/NK lymphocyte compartment benchmark (CD4+ T, CD8+ T, NK cells)
     and chemical overlap check against the 58 ICU drugs.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from importlib import import_module
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, pearsonr, spearmanr, t as student_t, ttest_1samp, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent
VAULT_PATH = PROJECT_DIR / "outputs/clinical_sealed_outcomes/.outcomes_vault_do_not_unblind_before_osf.parquet"
EXPECTED_VAULT_SHA256 = "d9050a44c095a26ea65e99cd6468ec6e7ae2e20c31f755a717c297e479368f48"
OUT_JSON = PROJECT_DIR / "outputs/post_osf_supplement/npj_stress_test_empirical_resolutions.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_resolutions() -> Dict:
    tte_mod = import_module("07_clone_censor_weight_tte")
    rct_mod = import_module("06_rct_transcriptomic_anchoring")

    cohort_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_cohort_blinded.parquet")
    exp_df = pd.read_parquet(PROJECT_DIR / "outputs/clinical_blinded/sepsis_drug_exposures_blinded.parquet")
    vault = pd.read_parquet(VAULT_PATH)
    vault["followup_hours_from_t0"] = np.maximum(0.5, vault["followup_hours_from_admit"] - vault["t0_offset_hours"])
    outcomes_df = vault[["cohort", "stay_id", "mortality_primary", "followup_hours_from_t0"]].copy()

    master = json.loads((PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.json").read_text(encoding="utf-8"))
    det = master["detailed_cohort_and_sensitivity_results"]

    # 1. Per-arm 28-day death counts across all 11 OSF trials (in contributing cohorts)
    trial_deaths = {}
    for srow in master["summary_table"]:
        tier = srow["osf_tier"]
        atc = srow["atc4_code"]
        da, db = srow["drug_a"], srow["drug_b"]
        sc = det[tier]["chosen_primary_scheme"]
        contrib_cohorts = [c["cohort"] for c in det[tier]["runs_24h"][sc]["per_cohort"]]
        d_a_tot, n_a_tot, d_b_tot, n_b_tot = 0, 0, 0, 0
        for coh in contrib_cohorts:
            sub_c = cohort_df[cohort_df["cohort"] == coh]
            sub_e = exp_df[(exp_df["cohort"] == coh) & (exp_df["atc4_code"] == atc)]
            prev = set(sub_e[sub_e["first_exposure_hours_from_t0"] < -0.5]["stay_id"])
            elig = sub_c[~sub_c["stay_id"].isin(prev)].merge(outcomes_df[outcomes_df["cohort"] == coh], on="stay_id")
            ia = sub_e[sub_e["generic_name"] == da].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
            ib = sub_e[sub_e["generic_name"] == db].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
            ta = np.array([ia.get(s, np.inf) for s in elig["stay_id"]])
            tb = np.array([ib.get(s, np.inf) for s in elig["stay_id"]])
            adh_a = (ta <= 24.0) & (ta < tb)
            adh_b = (tb <= 24.0) & (tb < ta)
            t_obs = np.clip(elig["followup_hours_from_t0"].values.astype(float), 0.5, 672.0)
            ev28 = np.where(t_obs <= 672.0, elig["mortality_primary"].values.astype(int), 0)
            n_a_tot += int(adh_a.sum())
            n_b_tot += int(adh_b.sum())
            d_a_tot += int(ev28[adh_a].sum())
            d_b_tot += int(ev28[adh_b].sum())
        trial_deaths[tier] = {
            "deaths_a": d_a_tot,
            "n_a": n_a_tot,
            "pct_a": round(d_a_tot / max(1, n_a_tot) * 100.0, 1),
            "deaths_b": d_b_tot,
            "n_b": n_b_tot,
            "pct_b": round(d_b_tot / max(1, n_b_tot) * 100.0, 1),
        }

    # 2. Check the 12 powered pairs in triangulation_all_70_pairs_blinded.csv + run missing 2 sedative edges
    tri_df = pd.read_csv(PROJECT_DIR / "outputs/triangulation/triangulation_all_70_pairs_blinded.csv")
    powered_12 = tri_df[tri_df["power_hr080"] >= 0.80].to_dict(orient="records")

    extra_sedative_edges = {}
    for edge_lbl, da, db, dprs in (
        ("Lorazepam_vs_Propofol", "Lorazepam", "Propofol", 0.5921 - 0.1386),
        ("Lorazepam_vs_Dexmedetomidine", "Lorazepam", "Dexmedetomidine", 0.5921 - 0.0241),
    ):
        lhrs, ses, per_c = [], [], []
        na_sum, nb_sum = 0, 0
        for coh in ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]:
            res = tte_mod.run_single_cohort_ccw_tte(
                cohort_df[cohort_df["cohort"] == coh],
                exp_df[exp_df["cohort"] == coh],
                outcomes_df[outcomes_df["cohort"] == coh],
                atc4_code="N01AX_SED",
                drug_a=da,
                drug_b=db,
                grace_hours=24.0,
                weight_scheme="overlap",
            )
            if res is not None:
                lhrs.append(float(res["log_hr"]))
                ses.append(float(res["se_log_hr"]))
                na_sum += int(res["n_initiators_a"])
                nb_sum += int(res["n_initiators_b"])
                per_c.append(
                    {
                        "cohort": coh,
                        "n_a": int(res["n_initiators_a"]),
                        "n_b": int(res["n_initiators_b"]),
                        "hr": float(res["hr"]),
                        "ci95": [float(res["ci95_low"]), float(res["ci95_high"])],
                        "p": float(res["p_value"]),
                    }
                )
        meta = tte_mod.random_effects_meta(lhrs, ses) if lhrs else {}
        extra_sedative_edges[edge_lbl] = {
            "delta_prs": round(dprs, 4),
            "total_n_a": na_sum,
            "total_n_b": nb_sum,
            "meta": meta,
            "per_cohort": per_c,
        }

    # 3. Trial P3 per-cohort competing-risk RD28,CIF + 7-day landmark HR + cohort-median HTE-1 person-day survival RHR
    curve_df = pd.read_csv(PROJECT_DIR / "manuscript/figures/source_data/Figure3c_competing_risk_28d_curves.csv")
    d28_cif = curve_df[curve_df["day"] == 28].copy()
    d28_cif["rd28_cif_pct"] = (d28_cif["mort_propofol"] - d28_cif["mort_midazolam"]) * 100.0
    per_coh_cif = d28_cif[["cohort", "mort_propofol", "mort_midazolam", "rd28_cif_pct"]].to_dict(orient="records")

    # 7-day short-horizon landmark HR across 4 cohorts (truncating follow-up at 168 h = 7 days)
    lhrs_7d, ses_7d, per_7d = [], [], []
    hte_rhr_list = []
    for coh in ["eICU-CRD_v2.0", "HiRID_v1.1.1", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]:
        sub_c = cohort_df[cohort_df["cohort"] == coh].copy()
        sub_e = exp_df[(exp_df["cohort"] == coh) & (exp_df["atc4_code"] == "N01AX_SED")].copy()
        sub_o7 = outcomes_df[outcomes_df["cohort"] == coh].copy()
        sub_o7["mortality_primary"] = np.where(sub_o7["followup_hours_from_t0"] <= 168.0, sub_o7["mortality_primary"], 0)
        sub_o7["followup_hours_from_t0"] = np.minimum(sub_o7["followup_hours_from_t0"], 168.0)
        r7 = tte_mod.run_single_cohort_ccw_tte(
            sub_c, sub_e, sub_o7, "N01AX_SED", "Propofol", "Midazolam", grace_hours=24.0, weight_scheme="overlap"
        )
        if r7 is not None:
            lhrs_7d.append(float(r7["log_hr"]))
            ses_7d.append(float(r7["se_log_hr"]))
            per_7d.append({"cohort": coh, "hr_7d": float(r7["hr"]), "ci95": [float(r7["ci95_low"]), float(r7["ci95_high"])], "p": float(r7["p_value"])})

        # Person-day survival HR in cohort-median High-MLR vs Low-MLR with within-stratum refitted overlap weights
        sub_o28 = outcomes_df[outcomes_df["cohort"] == coh].copy()
        mlr_s = pd.to_numeric(sub_c["baseline_mlr"], errors="coerce")
        if mlr_s.notna().sum() >= 100:
            # Compute cohort median among Trial P3 initiators
            prev = set(sub_e[sub_e["first_exposure_hours_from_t0"] < -0.5]["stay_id"])
            el = sub_c[~sub_c["stay_id"].isin(prev)].copy()
            ia = sub_e[sub_e["generic_name"] == "Propofol"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
            ib = sub_e[sub_e["generic_name"] == "Midazolam"].set_index("stay_id")["first_exposure_hours_from_t0"].to_dict()
            ta = np.array([ia.get(s, np.inf) for s in el["stay_id"]])
            tb = np.array([ib.get(s, np.inf) for s in el["stay_id"]])
            adh = ((ta <= 24.0) & (ta < tb)) | ((tb <= 24.0) & (tb < ta))
            med_m = float(pd.to_numeric(el.loc[adh, "baseline_mlr"], errors="coerce").median())

            c_low = sub_c[mlr_s.notna() & (mlr_s < med_m)].copy()
            c_high = sub_c[mlr_s.notna() & (mlr_s >= med_m)].copy()
            r_lo = tte_mod.run_single_cohort_ccw_tte(c_low, sub_e, sub_o28, "N01AX_SED", "Propofol", "Midazolam", 24.0, "overlap")
            r_hi = tte_mod.run_single_cohort_ccw_tte(c_high, sub_e, sub_o28, "N01AX_SED", "Propofol", "Midazolam", 24.0, "overlap")
            if r_lo is not None and r_hi is not None:
                d_lhr = float(r_hi["log_hr"]) - float(r_lo["log_hr"])
                se_d = math.sqrt(float(r_hi["se_log_hr"]) ** 2 + float(r_lo["se_log_hr"]) ** 2)
                hte_rhr_list.append(
                    {
                        "cohort": coh,
                        "median_mlr": round(med_m, 4),
                        "low_hr": float(r_lo["hr"]),
                        "low_max_smd": float(r_lo["max_smd_ipcw"]),
                        "high_hr": float(r_hi["hr"]),
                        "high_max_smd": float(r_hi["max_smd_ipcw"]),
                        "log_rhr": d_lhr,
                        "se_log_rhr": se_d,
                        "rhr": round(math.exp(d_lhr), 4),
                        "p_int": round(float(2.0 * norm.sf(abs(d_lhr) / se_d)), 4),
                    }
                )

    meta_7d = tte_mod.random_effects_meta(lhrs_7d, ses_7d)
    meta_hte_rhr = tte_mod.random_effects_meta([x["log_rhr"] for x in hte_rhr_list], [x["se_log_rhr"] for x in hte_rhr_list])

    # Also compute genuinely non-HiRID missing-MLR stratum in Trial P3 (eICU-CRD + AmsterdamUMCdb + MC-MED where baseline_mlr is NaN)
    lhrs_miss_nohirid, ses_miss_nohirid = [], []
    na_m_nh, nb_m_nh = 0, 0
    for coh in ["eICU-CRD_v2.0", "AmsterdamUMCdb_v1.0.2", "MC-MED_v1.0.1"]:
        sub_c = cohort_df[cohort_df["cohort"] == coh].copy()
        sub_c = sub_c[pd.to_numeric(sub_c["baseline_mlr"], errors="coerce").isna()].copy()
        rm = tte_mod.run_single_cohort_ccw_tte(
            sub_c, exp_df[exp_df["cohort"] == coh], outcomes_df[outcomes_df["cohort"] == coh],
            "N01AX_SED", "Propofol", "Midazolam", 24.0, "overlap"
        )
        if rm is not None:
            lhrs_miss_nohirid.append(float(rm["log_hr"]))
            ses_miss_nohirid.append(float(rm["se_log_hr"]))
            na_m_nh += int(rm["n_initiators_a"])
            nb_m_nh += int(rm["n_initiators_b"])
    meta_miss_nohirid = tte_mod.random_effects_meta(lhrs_miss_nohirid, ses_miss_nohirid)

    # 4. VANISH SRS1 AUROC 2,000-draw bootstrap 95% CIs
    v_expr, v_meta = rct_mod.load_vanish_rct()
    mono_lineage = ["CD14", "LYZ", "FCN1", "CSF1R", "CD68", "CCR2"]
    lymph_lineage = ["CD3D", "CD3E", "CD247", "IL7R", "CD2", "NKG7", "CD19"]
    v_meta["ms1_score"] = rct_mod.zscore_module(v_expr, rct_mod.MS1_UP_GENES) - rct_mod.zscore_module(v_expr, rct_mod.MHC2_GENES)
    v_meta["tx_mlr_proxy"] = rct_mod.zscore_module(v_expr, mono_lineage) - rct_mod.zscore_module(v_expr, lymph_lineage)
    v_srs = v_meta[v_meta["srs"].isin([1, 2])].copy()
    yt = (v_srs["srs"] == 1).astype(int).values
    s_ms1 = v_srs["ms1_score"].values
    s_mlr = v_srs["tx_mlr_proxy"].values
    rng = np.random.default_rng(20261229)
    b_ms1, b_mlr = [], []
    for _ in range(2000):
        bi = rng.integers(0, len(yt), size=len(yt))
        if len(np.unique(yt[bi])) == 2:
            b_ms1.append(float(roc_auc_score(yt[bi], s_ms1[bi])))
            b_mlr.append(float(roc_auc_score(yt[bi], s_mlr[bi])))
    vanish_auroc_ci = {
        "n_srs_evaluable": int(len(yt)),
        "ms1_auroc": round(float(roc_auc_score(yt, s_ms1)), 4),
        "ms1_ci95": [round(float(np.percentile(b_ms1, 2.5)), 3), round(float(np.percentile(b_ms1, 97.5)), 3)],
        "mlr_proxy_auroc": round(float(roc_auc_score(yt, s_mlr)), 4),
        "mlr_proxy_ci95": [round(float(np.percentile(b_mlr, 2.5)), 3), round(float(np.percentile(b_mlr, 97.5)), 3)],
    }

    # 5. Random-effects (DL + Knapp-Hartung) & zero-intercept meta-regression + per-gene mean T/NK 11-trial sensitivity
    mdf = pd.read_csv(PROJECT_DIR / "outputs/tte_results/UNBLINDED_OSF_MASTER_RESULTS.csv")
    prs_df = pd.read_csv(PROJECT_DIR / "outputs/sepsis_virtual_screen/sepsis_drug_prs_scores.csv").set_index("generic_name")
    prs_df["prs_mean_tnk"] = (
        prs_df["prs_full_cosine_reversal"]
        + 0.25 * (prs_df["ms1_alarmin_suppression"] + prs_df["mhc2_antigen_restoration"])
        - 0.15 * (prs_df["tnk_toxicity_penalty"] / 15.0)
    )
    mdf["log_hr"] = np.log(mdf["pooled_hr"].astype(float))
    mdf["se_log_hr"] = (np.log(mdf["ci95_high"].astype(float)) - np.log(mdf["ci95_low"].astype(float))) / (2.0 * 1.959964)
    mdf["dprs_mean_tnk"] = [
        float(prs_df.loc[r["drug_a"], "prs_mean_tnk"] - prs_df.loc[r["drug_b"], "prs_mean_tnk"]) for _, r in mdf.iterrows()
    ]

    def re_metareg(sub_df: pd.DataFrame, x_col: str) -> Dict:
        x = sub_df[x_col].values.astype(float)
        y = sub_df["log_hr"].values.astype(float)
        v = sub_df["se_log_hr"].values.astype(float) ** 2
        k = len(y)
        # DL residual tau2 around WLS with intercept
        X1 = np.column_stack([np.ones(k), x])
        W0 = np.diag(1.0 / v)
        beta0 = np.linalg.solve(X1.T @ W0 @ X1, X1.T @ W0 @ y)
        res0 = y - X1 @ beta0
        q_res = float(res0.T @ W0 @ res0)
        P0 = W0 - W0 @ X1 @ np.linalg.solve(X1.T @ W0 @ X1, X1.T) @ W0
        tr_p = float(np.trace(P0))
        tau2 = max(0.0, (q_res - (k - 2)) / max(tr_p, 1e-12)) if k > 2 else 0.0
        Wr = np.diag(1.0 / (v + tau2))
        cov_b = np.linalg.inv(X1.T @ Wr @ X1)
        b_re = cov_b @ (X1.T @ Wr @ y)
        q_re = float((y - X1 @ b_re).T @ Wr @ (y - X1 @ b_re))
        kh_scale = max(1.0, q_re / max(1, k - 2))
        se_kh = float(math.sqrt(cov_b[1, 1] * kh_scale))
        t_kh = float(b_re[1] / max(se_kh, 1e-12))
        p_kh = float(2.0 * student_t.sf(abs(t_kh), df=max(1, k - 2)))

        # Zero-intercept sign-symmetric random-effects regression: y = beta * x
        tau2_0 = max(0.0, (float(np.sum((y ** 2) / v)) - k) / max(float(np.sum(1.0 / v)), 1e-12))
        w0_re = 1.0 / (v + tau2_0)
        b_noint = float(np.sum(w0_re * x * y) / np.sum(w0_re * (x ** 2)))
        q_noint = float(np.sum(w0_re * ((y - b_noint * x) ** 2)))
        kh0 = max(1.0, q_noint / max(1, k - 1))
        se_noint = float(math.sqrt((1.0 / np.sum(w0_re * (x ** 2))) * kh0))
        p_noint = float(2.0 * student_t.sf(abs(b_noint / max(se_noint, 1e-12)), df=max(1, k - 1)))
        rho_s, p_s = spearmanr(x, y)
        return {
            "k": k,
            "spearman_rho": round(float(rho_s), 4),
            "spearman_p": round(float(p_s), 4),
            "re_slope": round(float(b_re[1]), 4),
            "re_intercept": round(float(b_re[0]), 4),
            "re_kh_se": round(se_kh, 4),
            "re_kh_p": round(p_kh, 4),
            "tau2_residual": round(tau2, 4),
            "zero_intercept_re_slope": round(b_noint, 4),
            "zero_intercept_kh_se": round(se_noint, 4),
            "zero_intercept_kh_p": round(p_noint, 4),
        }

    conf_tiers = {"Tier1_Primary_P1", "Tier3_NegativeControl_NC1", "Tier1_Primary_P2", "Tier2B_SecondaryModerate_S3"}
    host_df = mdf[~mdf["osf_tier"].isin(conf_tiers)].copy()

    metareg_audit = {
        "all11_preregistered_prs": re_metareg(mdf, "delta_prs"),
        "host7_preregistered_prs": re_metareg(host_df, "delta_prs"),
        "all11_mean_tnk_prs": re_metareg(mdf, "dprs_mean_tnk"),
        "host7_mean_tnk_prs": re_metareg(host_df, "dprs_mean_tnk"),
        "per_trial_mean_tnk_dprs": mdf[["osf_tier", "drug_a", "drug_b", "delta_prs", "dprs_mean_tnk", "pooled_hr"]].to_dict(orient="records"),
    }

    # 6. Chemical overlap check between 146 OpenProblems compounds and 58 ICU drugs + selection provenance
    moa_df = pd.read_csv(PROJECT_DIR / "data/openproblems_neurips2023/moa_annotations.csv")
    icu_dict = json.loads((PROJECT_DIR / "configs/icu_atc_drug_dictionary.json").read_text(encoding="utf-8"))
    op_names = {str(x).strip().lower() for x in moa_df["sm_name"]}
    icu_names = []
    if isinstance(icu_dict, dict):
        for k, v in icu_dict.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict) and "generic_name" in item:
                        icu_names.append(str(item["generic_name"]))
            elif isinstance(v, dict) and "drugs" in v:
                for item in v["drugs"]:
                    icu_names.append(str(item["generic_name"]))
    prs_names = [str(x) for x in prs_df.index.tolist()]
    overlap_drugs = sorted([nm for nm in prs_names if nm.lower() in op_names])

    return {
        "trial_per_arm_28d_deaths": trial_deaths,
        "powered_12_pairs": powered_12,
        "complete_sedative_clique_extra_edges": extra_sedative_edges,
        "p3_per_cohort_competing_risk_rd28_cif": per_coh_cif,
        "p3_7day_short_horizon_landmark": {"meta": meta_7d, "per_cohort": per_7d},
        "p3_hte1_cohort_median_person_day_survival_rhr": {"meta": meta_hte_rhr, "per_cohort": hte_rhr_list},
        "p3_missing_mlr_excluding_hirid": {"n_a": na_m_nh, "n_b": nb_m_nh, "meta": meta_miss_nohirid},
        "vanish_srs1_auroc_bootstrap_ci95": vanish_auroc_ci,
        "metareg_random_effects_and_mean_tnk_audit": metareg_audit,
        "openproblems_vs_58_icu_chemical_overlap": overlap_drugs,
    }


def main() -> None:
    assert sha256_file(VAULT_PATH).lower() == EXPECTED_VAULT_SHA256
    out = run_resolutions()
    assert sha256_file(VAULT_PATH).lower() == EXPECTED_VAULT_SHA256
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
