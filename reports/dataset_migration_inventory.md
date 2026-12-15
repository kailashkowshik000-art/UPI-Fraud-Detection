# Dataset Migration, Inventory, and Archival Audit Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Transition from Legacy 100k Dataset to Research-Grade 200k Synthetic Dataset  
**Document:** `reports/dataset_migration_inventory.md`  
**Date:** November 13, 2026  
**Status:** Audit & Safe Archiving Completed — Pending Approval for Active Dataset Cleanup & Stage 2 Generation  

---

## 1. Executive Summary

As part of the research upgrade for the **UPI Fraud Detection Using Machine Learning** project, this audit was conducted to safely inventory, analyze, and archive all legacy dataset files before introducing the new **200,000-transaction, 2.0% fraud research-grade synthetic dataset**.

### Key Outcomes Achieved:
1. **Complete Inventory:** Discovered and profiled all **11 CSV datasets** across the active `dataset/` directory.
2. **Safe Archiving Outside Active Tree:** Created `archive/legacy_datasets/` and replicated all 11 legacy datasets preserving relative file structure.
3. **Cryptographic Integrity Verification:** Computed and matched **SHA256 checksums** for all 11 datasets; all archived copies match their originals byte-for-byte (**100% verified**).
4. **Permanent Checksum Manifest:** Created `archive/legacy_datasets/checksums.sha256` for long-term auditability.
5. **Clean Synthetic Directory Tree:** Created `dataset/synthetic_2026/` (`raw/`, `processed/`, `final/`, `audit/`) and `simulation/` (`generators/`, `fraud_scenarios/`, `feature_engineering/`, `validators/`).
6. **Path Management & Bug Fix:** Completely eliminated file-size heuristic globbing (`max(csv_files, key=size)`), which had previously caused Phase 2 to mistakenly load `phase4_train_smotenc.csv` and crash with `KeyError: 'transaction_id'`. Replaced it with deterministic, explicit path resolvers.
7. **Zero-Deletion Enforcement:** **No legacy files have been deleted.** No models, reports, or existing Phase 1–8 artifacts were overwritten.

---

## 2. Comprehensive Legacy Dataset Inventory

The repository contained 11 CSV dataset files spanning four distinct experimental phases:

| Filename | Full Path | Size (Bytes) | Size (MB) | Rows | Cols | Category | Purpose & Description |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `upi_transactions.csv` | `dataset/upi_transactions.csv` | 8,357,017 | 7.97 MB | 100,000 | 11 | Raw Synthetic | Original baseline synthetic transaction dataset generated for initial Phase 1–3 exploration. |
| `processed_train.csv` | `dataset/processed_train.csv` | 14,929,300 | 14.24 MB | 89,784 | 15 | Processed ML | Phase 2 scaled training split with SMOTENC oversampling applied (default training set). |
| `processed_train_orig.csv` | `dataset/processed_train_orig.csv` | 11,617,738 | 11.08 MB | 70,000 | 15 | Processed ML | Phase 2 scaled training split retaining natural class imbalance (Approach B baseline). |
| `processed_train_smotenc.csv` | `dataset/processed_train_smotenc.csv` | 14,929,300 | 14.24 MB | 89,784 | 15 | Processed ML | Phase 2 scaled training split with SMOTENC oversampling applied (identical copy of `processed_train.csv`). |
| `processed_val.csv` | `dataset/processed_val.csv` | 2,472,656 | 2.36 MB | 15,000 | 15 | Processed ML | Phase 2 validation split (15% chronological partition) used for threshold tuning. |
| `processed_test.csv` | `dataset/processed_test.csv` | 2,471,218 | 2.36 MB | 15,000 | 15 | Processed ML | Phase 2 untouched test split (15% chronological partition) reserved for final testing. |
| `phase4_train_orig.csv` | `dataset/phase4_train_orig.csv` | 20,457,720 | 19.51 MB | 70,000 | 42 | Feature Engineered | Phase 4 training set with statistical outlier z-scores and SVD anomaly components (natural imbalance). |
| `phase4_train_smotenc.csv` | `dataset/phase4_train_smotenc.csv` | 29,451,153 | 28.09 MB | 89,784 | 42 | Feature Engineered | Phase 4 training set with statistical outlier z-scores, SVD anomaly components, and SMOTENC oversampling. |
| `phase4_val.csv` | `dataset/phase4_val.csv` | 4,385,513 | 4.18 MB | 15,000 | 42 | Feature Engineered | Phase 4 validation set with statistical and SVD anomaly features (used for Phase 5 & 6). |
| `phase4_test.csv` | `dataset/phase4_test.csv` | 4,385,773 | 4.18 MB | 15,000 | 42 | Feature Engineered | Phase 4 reserved test set with statistical and SVD anomaly features (used for Phase 7 & 8). |
| `phase7_test_predictions.csv` | `dataset/phase7_test_predictions.csv` | 1,692,753 | 1.61 MB | 15,000 | 22 | Prediction Output | Phase 7 evaluation results containing ground truth and predicted probabilities across all 6 models. |

**Total Active Data Volume:** **114,606,141 Bytes (~109.3 MB)** across 11 CSV files.

---

## 3. Codebase Dependency Audit

A full static analysis was conducted across all Python modules (`src/`, `tests/`), documentation (`docs/`), and reports (`reports/`) to trace all dependencies on these 11 datasets:

```
[Legacy Dependency Graph]

upi_transactions.csv (Raw)
  ├── Loaded by: src/data_loader.py (Phase 1)
  ├── Loaded by: src/preprocessing.py (Phase 2 - step1_load_data)
  ├── Loaded by: src/eda.py (Phase 3)
  └── Generated by: generate_dataset.py

processed_*.csv (Phase 2 Outputs)
  ├── Written by: src/preprocessing.py (step8_save_artifacts)
  ├── Loaded by: src/anomaly_detection.py (Phase 4 - train_orig, val, test)
  └── Loaded by: src/eda.py (Phase 3 sanity checks)

phase4_*.csv (Phase 4 Feature-Engineered Datasets)
  ├── Written by: src/anomaly_detection.py (Phase 4)
  ├── Loaded by: src/model_training.py (Phase 5 - trains LightGBM, CatBoost, XGBoost)
  ├── Loaded by: src/threshold_optimization.py (Phase 6 - tunes thresholds on phase4_val.csv)
  ├── Loaded by: src/model_evaluation.py (Phase 7 - evaluates on phase4_test.csv)
  ├── Loaded by: src/explainability.py (Phase 8 - computes SHAP on phase4_train_orig / test)
  └── Verified by: tests/test_phase4.py, tests/test_phase6.py, tests/test_phase7.py, tests/test_phase8.py

phase7_test_predictions.csv (Phase 7 Evaluation Results)
  ├── Written by: src/model_evaluation.py (Phase 7)
  └── Loaded by: src/explainability.py (Phase 8 waterfall and beeswarm plots)
```

### Reproducibility Finding:
To rerun or audit any completed Phase 1–8 experiment without retraining:
- Phase 1 & 2 require `upi_transactions.csv`.
- Phase 3 & 4 require `processed_train_orig.csv`, `processed_val.csv`, and `processed_test.csv`.
- Phase 5 requires `phase4_train_smotenc.csv`, `phase4_train_orig.csv`, and `phase4_val.csv`.
- Phase 6 requires `phase4_val.csv`.
- Phase 7 requires `phase4_test.csv` and `phase4_val.csv`.
- Phase 8 requires `phase4_train_orig.csv`, `phase4_test.csv`, and `phase7_test_predictions.csv`.

---

## 4. Archival and Cryptographic Verification Results

All 11 datasets were copied into `archive/legacy_datasets/`. SHA256 cryptographic hashes were computed independently on both the original and archived copies to prove zero-loss archival.

| Dataset Filename | Original File Size | Original SHA256 Hash | Archived SHA256 Hash | Integrity Status |
| :--- | :---: | :--- | :--- | :---: |
| `phase4_test.csv` | 4,385,773 B | `03899EB18E631B93861367EA24FFCA7782EF29EA032F560EE4D48BAA5241C3C0` | `03899EB18E631B93861367EA24FFCA7782EF29EA032F560EE4D48BAA5241C3C0` | **VERIFIED MATCH** |
| `phase4_train_orig.csv` | 20,457,720 B | `6192CA666DFF01033E9C7293C9DC85265D8B53FABE90CAB38A29AA6BC2B7E831` | `6192CA666DFF01033E9C7293C9DC85265D8B53FABE90CAB38A29AA6BC2B7E831` | **VERIFIED MATCH** |
| `phase4_train_smotenc.csv` | 29,451,153 B | `47A47FDB20CED5A25824D905DBFD67442239DB777E208DB5E770D5D456EB10A3` | `47A47FDB20CED5A25824D905DBFD67442239DB777E208DB5E770D5D456EB10A3` | **VERIFIED MATCH** |
| `phase4_val.csv` | 4,385,513 B | `AB9B7842D0092A12209BCB554A403E647B4BC4D8EDB809527471627291861B6A` | `AB9B7842D0092A12209BCB554A403E647B4BC4D8EDB809527471627291861B6A` | **VERIFIED MATCH** |
| `phase7_test_predictions.csv` | 1,692,753 B | `F4133463B050B885EBAB2F4C100DD3638CAE9DEF6EF29FABEE7C1BAC100B3648` | `F4133463B050B885EBAB2F4C100DD3638CAE9DEF6EF29FABEE7C1BAC100B3648` | **VERIFIED MATCH** |
| `processed_test.csv` | 2,471,218 B | `1BFF7A231ED2343CA3EB3D84DFCCF3FCF940162FC13C5DDA8377B4A60A13E02B` | `1BFF7A231ED2343CA3EB3D84DFCCF3FCF940162FC13C5DDA8377B4A60A13E02B` | **VERIFIED MATCH** |
| `processed_train.csv` | 14,929,300 B | `79ADA9513E4E4E47DE55DAC3E49F5AFD95BC8F9C9E03096B127A8C20E96CA3B9` | `79ADA9513E4E4E47DE55DAC3E49F5AFD95BC8F9C9E03096B127A8C20E96CA3B9` | **VERIFIED MATCH** |
| `processed_train_orig.csv` | 11,617,738 B | `2D806D2C320AB4EA771616AFFEA14BE1A9B1DCA6971E02F89927BDAD62AA1C80` | `2D806D2C320AB4EA771616AFFEA14BE1A9B1DCA6971E02F89927BDAD62AA1C80` | **VERIFIED MATCH** |
| `processed_train_smotenc.csv` | 14,929,300 B | `79ADA9513E4E4E47DE55DAC3E49F5AFD95BC8F9C9E03096B127A8C20E96CA3B9` | `79ADA9513E4E4E47DE55DAC3E49F5AFD95BC8F9C9E03096B127A8C20E96CA3B9` | **VERIFIED MATCH** |
| `processed_val.csv` | 2,472,656 B | `D8AA1C84C254AD6F314C6EBF613D679ECB173D85F98AC824AD1EF8855F6F3D2E` | `D8AA1C84C254AD6F314C6EBF613D679ECB173D85F98AC824AD1EF8855F6F3D2E` | **VERIFIED MATCH** |
| `upi_transactions.csv` | 8,357,017 B | `79E693D21A43FD3060D29387E797B6C6A0B14A9F9F8CA12376082DBCE6B939B4` | `79E693D21A43FD3060D29387E797B6C6A0B14A9F9F8CA12376082DBCE6B939B4` | **VERIFIED MATCH** |

**Summary Verification:** `ALL_CHECKSUMS_VERIFIED: True` (11 of 11 files matched).  
**Checksum Manifest:** Saved to `archive/legacy_datasets/checksums.sha256`.

---

## 5. Retention and Deletion Plan

### 5.1 Candidates for Future Deletion from Active `dataset/` (Pending User Approval)
Once user approval is granted, the following 11 files can be deleted from the active `dataset/` directory to prevent clutter and accidental cross-talk:
1. `dataset/upi_transactions.csv`
2. `dataset/processed_train.csv`
3. `dataset/processed_train_orig.csv`
4. `dataset/processed_train_smotenc.csv`
5. `dataset/processed_val.csv`
6. `dataset/processed_test.csv`
7. `dataset/phase4_train_orig.csv`
8. `dataset/phase4_train_smotenc.csv`
9. `dataset/phase4_val.csv`
10. `dataset/phase4_test.csv`
11. `dataset/phase7_test_predictions.csv`

> [!IMPORTANT]
> **Safety Guarantee:** These files will **remain 100% available** in `archive/legacy_datasets/`. The updated path manager (`src/config.py`) automatically falls back to `archive/legacy_datasets/` via `get_legacy_artifact_path(name)` and `get_dataset_path()`, ensuring zero disruption to legacy reproducibility.

### 5.2 Artifacts and Assets Strictly Retained
Under no circumstances will any of the following be deleted or modified:
- **Trained Models (`models/`):**
  - `approach_a/lightgbm_smotenc.pkl`, `approach_a/catboost_smotenc.pkl`, `approach_a/xgboost_smotenc.pkl`
  - `approach_b/lightgbm_cost_sensitive.pkl`, `approach_b/catboost_cost_sensitive.pkl`, `approach_b/xgboost_cost_sensitive.pkl`
  - `optimized_thresholds.json`, `phase7_test_evaluation_results.json`, `scaler.pkl`, etc.
- **Reports and Audits (`reports/`):** All markdown reports from Phase 1 through Phase 8, Phase 0 validation, and dataset authenticity audit.
- **Visualizations (`outputs/figures/`):** All 37 generated figures and plots.
- **Stage 1 Specifications (`docs/` and `configs/`):** All Stage 1 architecture documents and `dataset_config.json`.

---

## 6. Target Directory Architecture

The project directory tree has been prepared with clear separation between active, archived, and simulation directories:

```
UPI-Fraud-Detection/
├── archive/                                # Dedicated long-term archival
│   └── legacy_datasets/                   # Safe storage for 100k legacy datasets
│       ├── checksums.sha256               # Cryptographic integrity manifest
│       ├── upi_transactions.csv          # 100k raw legacy
│       ├── processed_*.csv                # Phase 2 outputs
│       ├── phase4_*.csv                   # Phase 4 feature-engineered datasets
│       └── phase7_test_predictions.csv    # Phase 7 evaluation results
│
├── dataset/                               # Active datasets
│   └── synthetic_2026/                    # New research-grade dataset workspace
│       ├── raw/                           # Raw simulated transactions (200k, 57 cols)
│       ├── processed/                     # Train/Val/Test chronological splits
│       ├── final/                         # Final pre-auth ML feature tables
│       └── audit/                         # Simulation audit logs, MI, Cramér's V
│
├── simulation/                            # Generator framework for Stage 2
│   ├── generators/                        # Agent, merchant, entity & temporal generators
│   ├── fraud_scenarios/                   # F01–F08 attack family perturbation modules
│   ├── feature_engineering/               # Pre-auth causal streaming feature engine
│   └── validators/                        # Automated leakage and consistency checks
│
├── configs/                               # Central configuration
│   └── dataset_config.json                # Master research-grade specification
│
├── docs/                                  # Stage 1 research specifications
│   ├── dataset_architecture.md
│   ├── feature_dictionary.md
│   ├── fraud_simulation_methodology.md
│   ├── data_generation_assumptions.md
│   └── leakage_prevention_plan.md
│
├── models/                                # Preserved Phase 5–8 trained models
├── reports/                               # Preserved Phase 1–8 research reports
├── outputs/figures/                       # Preserved Phase 1–8 figures
├── src/                                   # Legacy pipeline modules with updated config
└── tests/                                 # Verification suites
    ├── test_stage1_architecture.py
    └── test_stage1_architecture.ps1
```

---

## 7. Dataset Path Management Architecture

To permanently resolve the issue observed in the terminal screenshot (where `phase4_train_smotenc.csv` was accidentally selected as raw data by file size), `src/config.py` was refactored:

### 7.1 Permanent Elimination of File-Size Heuristics
The hazardous code pattern:
```python
# DEPRECATED AND REMOVED:
csv_files = [f for f in DATASET_DIR.glob("*.csv") if not f.name.startswith("processed_")]
return max(csv_files, key=lambda f: f.stat().st_size)  # Picked 29MB phase4 file!
```
has been completely removed.

### 7.2 Explicit, Deterministic Resolvers
Path resolution is now strictly deterministic:
1. **`get_dataset_path(mode="active")`**:
   - Resolves to `os.environ["UPI_DATASET_PATH"]` if set.
   - Falls back to `dataset/upi_transactions.csv` if it exists.
   - Falls back to `archive/legacy_datasets/upi_transactions.csv` if active files are moved.
   - Never inspects file sizes or globs unknown files.
2. **`get_synthetic_2026_dataset_path(stage)`**:
   - Explicitly returns `dataset/synthetic_2026/raw/upi_synthetic_200k.csv`, `processed/`, `final/upi_synthetic_200k_features.csv`, or `audit/simulation_audit_metrics.json`.
3. **`get_legacy_artifact_path(filename)`**:
   - Safely retrieves Phase 1–8 artifacts from `dataset/` or `archive/legacy_datasets/`.

---

## 8. Compatibility Analysis: Legacy Pipeline vs. New 57-Column Schema

| Dimension | Legacy Dataset (100k, Phases 1–8) | New Synthetic Dataset (200k, Synthetic 2026) | Compatibility Impact & Strategy |
| :--- | :--- | :--- | :--- |
| **Row Count** | 100,000 | 200,000 | New dataset provides $2\times$ statistical sample size. |
| **Fraud Rate** | ~1.3% (1,300 frauds) | Exactly 2.0% (4,000 frauds) | Balanced 500 instances across F01–F08 provides equal statistical power per attack family. |
| **Simulation Period** | Arbitrary steps (1 to 744, unanchored) | Exactly 180 days (4,320 hours, Jan 1 to Jun 28, 2024) | Realistic leap-year calendar dates with diurnal and weekend modulation. |
| **Column Count** | 11 raw cols $\rightarrow$ 15 processed $\rightarrow$ 42 Phase 4 cols | 57 columns (47 ML inputs + 1 target + 9 audit) | **Major Upgrade:** Raw data natively contains complete pre-auth telemetry, eliminating the need for post-hoc SVD hacks. |
| **Identifiers** | Pseudo-random IDs (`U004007`, `M002222`) | Stateful Agents (`U00001` to `U20000`, `M0001` to `M5000`) | Enables continuous causal behavioral profiling across the entire 180-day timeline. |
| **Telemetry Tiers** | Single application tier | Dual Tier: Application (45 ML) + Simulated Network-Level (2 ML) | Models real-world central switch intelligence (`receiver_distinct_senders_last_24h`). |
| **Post-Txn Settlement** | Contained leaked post-balance cols (`newbalanceOrig`, `oldbalanceDest`) | Strictly Pre-Authorization | Zero post-authorization settlement leakage. Quarantined metadata isolated. |

### Compatibility Isolation Strategy:
Because the new 57-column architecture is far richer than the legacy 11-column PaySim-style format:
- The legacy pipeline (`src/data_loader.py`, `src/preprocessing.py`, etc.) remains preserved and linked to `archive/legacy_datasets/`.
- The new generator and modeling workflows will reside cleanly in `simulation/` and a dedicated `src/synthetic_2026/` pipeline.
- This ensures **zero regression** for existing Phases 1–8 while enabling an uncontaminated evaluation of the research-grade dataset.

---

## 9. Verification Suite Execution

The automated verification suite (`tests/test_stage1_architecture.ps1`) was executed to confirm complete alignment:
```
======================================================================
RUNNING STAGE 1 & PATH MANAGEMENT ARCHITECTURE VALIDATION (POWERSHELL)
======================================================================
[PASS] Test 1: Simulation period is exactly 180 days (4,320 hours, Jan 1 to Jun 28, 2024 inclusive).
[PASS] Test 2: Volume (200k, 196k gen, 4k fraud) and 8 scenarios (500 each for F01-F08) verified.
[PASS] Test 3: 57 columns (47 ML inputs, 1 target, 9 audit metadata) and telemetry tiers verified.
[PASS] Test 4: Expanded leakage prevention acceptance criteria verified.
[PASS] Test 5: All 5 documentation files verified and fully aligned.
[PASS] Test 6: Directory structure and archive checksums (11 legacy files) verified.
======================================================================
ALL 6 ARCHITECTURAL & MIGRATION VALIDATION CHECKS PASSED SUCCESSFULLY
======================================================================
```

---

## 10. Next Steps (Awaiting User Approval)

In strict accordance with the project instructions:
1. **No files have been permanently deleted yet.**
2. **The new 200,000-row dataset has not been generated yet.**
3. **No machine learning models have been retrained.**
4. **All completed Phase 1–8 models and reports are preserved untouched.**

### Actions Pending Your Approval:
1. **Approval to Clean Active `dataset/` Folder:** Move or remove the 11 legacy CSV files from `dataset/` (since verified copies are archived in `archive/legacy_datasets/`).
2. **Approval to Begin Stage 2:** Proceed with the implementation of the simulation generator modules in `simulation/generators/` and `simulation/fraud_scenarios/` following the Stage 1 architecture.
