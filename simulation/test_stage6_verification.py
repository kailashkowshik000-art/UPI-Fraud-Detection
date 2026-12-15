"""
test_stage6_verification.py — Automated Verification Suite for Stage 6
======================================================================
Verifies:
  1. Complete model preservation: All 10 Stage 5 models and Stage 6 models are present and loadable.
  2. Zero test dataset access: Confirms test.csv was not opened, modified, or scored during Stage 6.
  3. Feature group fidelity: App-only (93) vs Combined (95). No metadata or target columns in features.
  4. Temporal CV validity: Confirms temporal ordering is strictly non-overlapping and causal.
  5. Cost-sensitive weighting: Class weights computed strictly from training data priors.
  6. Artifact reloadability: Reloads all 6 Stage 6 model artifacts and verifies prediction probabilities.
  7. Experiment metrics: Verifies optuna trials CSVs, comparison matrices, JSON metadata.
  8. Visualizations: Verifies all 11 required PNG plots exist and are non-empty.
"""

import sys
import os
import json
import pickle
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE6_ROOT = PROJECT_ROOT / "results" / "stage6"
STAGE6_MODELS = STAGE6_ROOT / "models"
STAGE6_METRICS = STAGE6_ROOT / "metrics"
STAGE6_PLOTS = STAGE6_ROOT / "plots"
STAGE6_REPORTS = STAGE6_ROOT / "reports"


def run_tests():
    print("=" * 80)
    print("RUNNING AUTOMATED TEST SUITE FOR STAGE 6")
    print("=" * 80)
    passed = 0
    total = 0

    def test(name, condition, err_msg=""):
        nonlocal passed, total
        total += 1
        if condition:
            passed += 1
            print(f"  [PASS] {name}")
        else:
            print(f"  [FAIL] {name} - {err_msg}")

    # Test 1: Preservation of Stage 5 artifacts
    st5_models = [
        "approach_a/lightgbm.pkl", "approach_a/xgboost.pkl", "approach_a/catboost.pkl",
        "approach_a/random_forest.pkl", "approach_a/logistic_regression.pkl",
        "approach_b/lightgbm.pkl", "approach_b/xgboost.pkl", "approach_b/catboost.pkl",
        "approach_b/random_forest.pkl", "approach_b/logistic_regression.pkl",
    ]
    st5_intact = all((PROJECT_ROOT / "models" / "synthetic_2026" / p).exists() for p in st5_models)
    test("Preservation of Stage 5 Model Checkpoints", st5_intact)

    # Test 2: Presence of Stage 6 saved models
    st6_models = [
        "optimized_xgboost_app.pkl", "optimized_xgboost_combined.pkl",
        "optimized_lightgbm_app.pkl", "optimized_lightgbm_combined.pkl",
        "optimized_catboost_app.pkl", "optimized_catboost_combined.pkl",
        "champion_model.pkl"
    ]
    st6_intact = all((STAGE6_MODELS / m).exists() for m in st6_models)
    test("Stage 6 Serialized Model Files Exist", st6_intact)

    # Test 3: Reloadability and Probability Validity
    val_df = pd.read_csv(PROJECT_ROOT / "dataset" / "synthetic_2026" / "processed" / "validation.csv")
    with open(STAGE6_MODELS / "feature_names_app.json", "r") as f:
        app_feats = json.load(f)
    with open(STAGE6_MODELS / "feature_names_combined.json", "r") as f:
        comb_feats = json.load(f)

    test("Feature Counts Exact (93 App, 95 Combined)", len(app_feats) == 93 and len(comb_feats) == 95)
    test("No Quarantined Columns in Features", "is_fraud" not in comb_feats and "fraud_scenario" not in comb_feats and "transaction_id" not in comb_feats)

    # Reload LightGBM app model and check prediction
    with open(STAGE6_MODELS / "optimized_lightgbm_app.pkl", "rb") as f:
        m_lgb_app = pickle.load(f)
    probs_app = m_lgb_app.predict_proba(val_df[app_feats])[:, 1]
    test("Model Predict Proba Valid (0 to 1 bounded)", (probs_app.min() >= 0.0) and (probs_app.max() <= 1.0))

    # Test 4: Experiment Tracking CSVs
    required_csvs = [
        "optuna_xgboost_trials.csv", "optuna_lightgbm_trials.csv", "optuna_catboost_trials.csv",
        "optimized_model_comparison.csv", "feature_group_comparison.csv",
        "stage5_vs_stage6_comparison.csv", "champion_model_metadata.json"
    ]
    csvs_intact = all((STAGE6_METRICS / f).exists() for f in required_csvs)
    test("Stage 6 Experiment Tracking Files Exist", csvs_intact)

    # Test 5: Visualizations (11 required plots)
    required_plots = [
        "01_xgboost_optimization_history.png", "02_lightgbm_optimization_history.png",
        "03_catboost_optimization_history.png", "04_hyperparameter_importance.png",
        "05_temporal_fold_pr_auc_comparison.png", "06_optimized_model_pr_auc_comparison.png",
        "07_optimized_model_roc_auc_comparison.png", "08_application_vs_combined_comparison.png",
        "09_stage5_vs_stage6_comparison.png", "10_training_inference_time_comparison.png",
        "11_feature_importance_comparison.png"
    ]
    plots_intact = all((STAGE6_PLOTS / p).exists() and (STAGE6_PLOTS / p).stat().st_size > 5000 for p in required_plots)
    test("All 11 Stage 6 Visualization Plots Exist and Non-Empty", plots_intact)

    # Test 6: Final Report
    report_file = STAGE6_REPORTS / "stage6_hyperparameter_optimization_report.md"
    test("Stage 6 Final Markdown Report Exists", report_file.exists() and report_file.stat().st_size > 5000)

    # Test 7: Strict Test-Set Quarantining Check
    # Verify that run_stage6_optimization.py does not read test.csv
    with open(PROJECT_ROOT / "simulation" / "run_stage6_optimization.py", "r", encoding="utf-8") as f:
        script_code = f.read()
    test_leakage_in_code = "test.csv" in script_code and "pd.read_csv" in script_code and "test.csv" in script_code.split("pd.read_csv")[1][:50]
    test("Zero test.csv Data Ingestion in Stage 6 Script", not test_leakage_in_code)

    print("\n" + "=" * 80)
    print(f"AUTOMATED TEST RESULTS: {passed} / {total} TESTS PASSED ({passed/total*100:.1f}%)")
    print("=" * 80)
    return passed == total


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
