# Triangulating Single-Cell Perturbation Modeling with Preregistered Target Trial Emulations for Sepsis Pharmacotherapy

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![OSF Preregistration](https://img.shields.io/badge/OSF_Preregistration-osf.io%2F5vxft-teal)](https://osf.io/5vxft)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25613609-blue)](https://doi.org/10.5281/zenodo.25613609)

Official analytic code, multilingual 58-drug ATC-4 pharmacological dictionary, calibrated primary human myeloid PBMC Stage-2 adapter parameters, cryptographic post-registration outcome-vault verification gates, and aggregated summary datasets for the *npj Digital Medicine* study:

> **Triangulating single-cell perturbation modeling with preregistered target trial emulations for sepsis pharmacotherapy**

## 1. Governance & Zero Patient-Data Leakage Attestation

- **Timestamped Preregistration**: Locked prior to clinical outcome estimation on the Open Science Framework (`https://osf.io/5vxft`).
- **Sealed Outcome Vault Fingerprint**: Under investigator-enforced pre-registration separation paired with post-registration cryptographic immutability (`03_duckdb_four_cohort_harmonizer.py`), all clinical outcome columns were physically stripped into an isolated local vault with SHA-256 checksum `d9050a44c095a26ea65e99cd6468ec6e7ae2e20c31f755a717c297e479368f48` (`516,678` bytes).
- **Strict DUA Compliance**: In accordance with PhysioNet (`eICU-CRD v2.0`, `HiRID v1.1.1`, `MC-MED v1.0.1`) and Amsterdam Medical Data Science (`AmsterdamUMCdb v1.0.2`) Data Use Agreements, **zero patient-level records or `.parquet` files are included in this repository**. Only code, model calibration weights, drug dictionaries, and aggregated study-level summary tables are distributed.

## 2. Repository Structure

- `01_cellgemma_smoke_test.py` — Local RTX 4090 `bfloat16` verification of `google/cellgemma-e4b` (`config.json` SHA-256 `5a5168fb...`).
- `02_pbmc_calibration_pipeline.py` — Stage-2 unseen-compound primary human myeloid PBMC scale calibration (`OpenProblems NeurIPS 2023`; 48 train vs 16 held-out validation compounds paired with same-plate DMSO; `alpha* = 0.01224`).
- `03_duckdb_four_cohort_harmonizer.py` — Harmonized Sepsis-3 cohort extraction (`N = 70,767`) across `eICU-CRD v2.0`, `HiRID v1.1.1`, `AmsterdamUMCdb v1.0.2`, and `MC-MED v1.0.1` via DuckDB v2.0.1, physically isolating outcomes into the SHA-256 vault.
- `04_blinded_power_and_feasibility.py` — Outcome-blinded Schoenfeld power auditing across 63 clinically realized within-ATC-4 pairs (70 dictionary pairs).
- `05_sepsis_ms1_virtual_screen.py` — Virtual perturbation screen of 58 ICU/ED drugs at clinical plasma `Cmax` across primary human sepsis `MS1` monocytes (`2,188` cells) and `T/NK` lymphocytes (`2,873` cells) from `GSE167363`.
- `06_rct_transcriptomic_anchoring.py` — External whole-blood endotype and mortality anchoring in `VANISH` (`E-MTAB-7581`, `n = 176`) and `MARS` (`GSE65682`, `n = 802`).
- `07_clone_censor_weight_tte.py` — Active-comparator Clone-Censor-Weight Target Trial Emulation engine (Stabilized IPCW and Overlap Weighting `ATO`, doubly robust person-day pooled logistic regression, and synthetic ground-truth validation).
- `08_triangulate_candidates_for_osf.py` — Deterministic pre-OSF locking of 11 target trials (`P1`–`P3`, `S1`–`S5`, `NC1`–`NC3`) and `HTE-1`.
- `09_execute_unblinded_osf_suite.py` — Cryptographically gated unblinding and master random-effects meta-analysis suite.
- `10_post_osf_schuemie_and_p3_deep_sensitivity.py` — Post-OSF clinical stress-testing, empirical null calibration, and closed sedative triangle benchmarking against `MENDS2`.
- `11_generate_publication_figures_and_tables.py` — Deterministic Nature Portfolio vector/raster figure generator (`Figures 1–4`, `Table 1`, `Table S5`) with automated `nature-figure` panel-alignment QA.
- `12_peer_review_empirical_revisions.py` & `14_nature_reviewer_empirical_reconciliation.py` — Competing-risk live-discharge retention, REML/one-stage IPD pooling, nonlinear `GBM-ATO`, fentanyl/steroid co-exposure isolation, strict post-`t0` `[0, 24 h]` washout, full-cohort `t0`-cloned time-updated CCW (`N = 43,382`), compound-cluster bootstrap CIs, and observed-`MLR` attrition diagnostics.
- `15_pre_submission_statistics_fairness_dca.py`, `16_audit_npj_submission_contract.py`, & `17_resolve_npj_stress_test_findings.py` — Demographic/regional subgroup fairness, five-fold out-of-fold risk calibration, Vickers-Elkin prognostic & AIPW causal decision curves, 7-day landmark survival, full 6-edge `N01AX_SED` sedative clique, and deterministic 15-check *npj Digital Medicine* submission contract audit.
- `configs/icu_atc_drug_dictionary.json` — Canonical SMILES, ATC-4 mappings, and adult clinical `Cmax` (`uM`) parameters for all 58 drugs.
- `aggregated_results/`, `tables/`, & `figures_source_data/` — Aggregated CSV/JSON outputs reproducing every table and figure panel.

## 3. System Requirements & Execution Order

- **Hardware**: NVIDIA GPU with >= 20 GB VRAM (tested on NVIDIA GeForce RTX 4090 24 GB) for Stage-1 `CellGemma-E4B` token generation; multi-core CPU (>= 32 GB RAM recommended) for four-cohort DuckDB harmonization and person-day GLMs.
- **Software**: Python 3.11.18, PyTorch 2.6.0+cu124, DuckDB 2.0.1, statsmodels 0.15.0, scikit-learn 1.9.1, pandas 2.3.3, NumPy 2.4.6.
- **Installation**:
  ```bash
  conda env create -f environment.yml
  conda activate cellgemma-sepsis
  ```
- **Reproducing Figures & Aggregated Tables Immediately (No Credentialed EHR Download Required)**:
  All aggregated trial JSON/CSV summaries and figure source-data files are provided in `aggregated_results/` and `figure_source_data/`. Once credentialed raw datasets (`eICU-CRD v2.0`, `HiRID v1.1.1`, `AmsterdamUMCdb v1.0.2`, `MC-MED v1.0.1`) and public transcriptomes (`GSE279945`, `GSE167363`, `E-MTAB-7581`, `GSE65682`) are placed under their configured local database directories, execute scripts `01` through `17` sequentially.
