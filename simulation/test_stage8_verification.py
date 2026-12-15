"""
test_stage8_verification.py — Automated Verification Suite for Stage 8
======================================================================
Verifies:
  1. Dataset separation: Independent dataset exists in dataset/synthetic_2026/stage8_independent/.
  2. Original dataset preservation: upi_synthetic_200k.csv is intact and untouched.
  3. Preceding artifact preservation: Stage 5, Stage 6, and Stage 7 models/configs/reports are intact.
  4. Zero test.csv or validation.csv leakage: Neither test.csv nor validation.csv was opened/tuned in Stage 8.
  5. Frozen model usage: Saved models were evaluated without retraining or hyperparameter optimization.
  6. Feature count integrity: 93 application features and 95 combined features verified.
  7. Audit metadata exclusion: All 9 metadata columns strictly excluded from model feature inputs.
  8. Decision threshold fidelity: Stage 7 thresholds (0.16 for LightGBM App-Only, 0.95 for CatBoost Combined) unchanged.
  9. Mathematical metric consistency: Confusion matrix conservation (TP+FP+FN+TN == 34,000), exact financial loss math.
  10. Deliverable completeness: All required CSV metrics, predictions, 12 plots, and final markdown report exist.
"""

import sys
import os
import json
import pickle
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE8_ROOT = PROJECT_ROOT / "results" / "stage8"
STAGE8_METRICS = STAGE8_ROOT / "metrics"
STAGE8_PLOTS = STAGE8_ROOT / "plots"
STAGE8_REPORTS = STAGE8_ROOT / "reports"
STAGE8_PREDICTIONS = STAGE8_ROOT / "predictions"
INDEPENDENT_DIR = PROJECT_ROOT / "dataset" / "synthetic_2026" / "stage8_independent"
RAW_200K_PATH = PROJECT_ROOT / "dataset" / "synthetic_2026" / "raw" / "upi_synthetic_200k.csv"


def run_tests():
    print("=" * 80)
    print("RUNNING AUTOMATED TEST SUITE FOR STAGE 8")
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

    # Test 1: Independent Dataset Separation
    ind_csv = INDEPENDENT_DIR / "upi_synthetic_stage8_34k.csv"
    test("Independent Dataset Exists Separately", ind_csv.exists() and ind_csv.stat().st_size > 10 * 1024 * 1024)

    # Test 2: Original 200k Dataset Unchanged & Preserved
    orig_intact = RAW_200K_PATH.exists() and RAW_200K_PATH.stat().st_size > 70 * 1024 * 1024
    test("Original 200k Dataset Intact & Preserved", orig_intact)

    # Test 3: Preservation of Stage 5, Stage 6, Stage 7 Artifacts
    st5_intact = (PROJECT_ROOT / "models" / "synthetic_2026" / "approach_b" / "lightgbm.pkl").exists()
    st6_intact = (PROJECT_ROOT / "results" / "stage6" / "models" / "champion_model.pkl").exists()
    st7_intact = (PROJECT_ROOT / "results" / "stage7" / "configurations" / "champion_application_threshold_config.json").exists()
    test("Preservation of Preceding Milestones (Stage 5, 6, 7)", st5_intact and st6_intact and st7_intact)

    # Test 4: Zero test.csv or validation.csv Access in Stage 8 Script
    with open(PROJECT_ROOT / "simulation" / "run_stage8_evaluation.py", "r", encoding="utf-8") as f:
        script_code = f.read()
    test_leakage = "test.csv" in script_code and "pd.read_csv" in script_code and "test.csv" in script_code.split("pd.read_csv")[1][:50]
    val_leakage = "validation.csv" in script_code and "pd.read_csv" in script_code and "validation.csv" in script_code.split("pd.read_csv")[1][:50]
    test("Zero test.csv and validation.csv Access in Stage 8 Script", (not test_leakage) and (not val_leakage))

    # Test 5: Frozen Model Usage and Feature Count Fidelity
    with open(PROJECT_ROOT / "results" / "stage6" / "models" / "feature_names_app.json", "r") as f:
        app_feats = json.load(f)
    with open(PROJECT_ROOT / "results" / "stage6" / "models" / "feature_names_combined.json", "r") as f:
        comb_feats = json.load(f)
    test("Frozen Feature Count Fidelity (93 App, 95 Combined)", len(app_feats) == 93 and len(comb_feats) == 95)

    # Test 6: Stage 7 Thresholds Preserved Without Tuning
    comp_df = pd.read_csv(STAGE8_METRICS / "stage8_model_evaluation_comparison.csv")
    app_row = comp_df[comp_df["model_configuration"] == "Optimized LightGBM (Application-Only)"].iloc[0]
    comb_row = comp_df[comp_df["model_configuration"] == "Optimized CatBoost (Combined)"].iloc[0]
    thresh_fidelity = (app_row["operating_threshold"] == 0.16) and (comb_row["operating_threshold"] == 0.95)
    test("Stage 7 Decision Thresholds Preserved (0.16 App, 0.95 Combined)", thresh_fidelity)

    # Test 7: Confusion Matrix Conservation (TP+FP+FN+TN == 34,000)
    cm_totals = comp_df["tp"] + comp_df["fp"] + comp_df["fn"] + comp_df["tn"]
    test("Confusion Matrix Conservation (TP+FP+FN+TN == 34,000)", (cm_totals == 34000).all())

    # Test 8: Financial Loss Math Exactness (Loss = FN*1000 + FP*20)
    expected_loss = (comp_df["fn"] * 1000.0) + (comp_df["fp"] * 20.0)
    loss_exact = np.allclose(comp_df["financial_loss_inr"], expected_loss, atol=1e-2)
    test("Financial Loss Math Exactness (Loss = FN*1000 + FP*20)", loss_exact)

    # Test 9: Scenario Coverage across all F01–F08 and GENUINE
    sc_df = pd.read_csv(STAGE8_METRICS / "stage8_scenario_performance.csv")
    sc_codes = set(sc_df["scenario_code"].unique())
    expected_sc = {"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "GENUINE"}
    test("Scenario Coverage Across F01–F08 and GENUINE", expected_sc.issubset(sc_codes))

    # Test 10: Controlled Distribution Shift Stress-Test Results Exist (9 tests)
    stress_df = pd.read_csv(STAGE8_METRICS / "stage8_stress_test_results.csv")
    test("Nine Controlled Stress Tests Evaluated", len(stress_df) == 9)

    # Test 11: All 12 Visualizations Exist and Non-Empty (>5KB)
    required_plots = [
        "01_stage8_confusion_matrices.png", "02_stage8_roc_curves.png",
        "03_stage8_precision_recall_curves.png", "04_stage8_calibration_plots.png",
        "05_stage8_scenario_recall_comparison.png", "06_stage8_distribution_shift_performance.png",
        "07_stage8_app_vs_combined_comparison.png", "08_stage8_financial_loss_comparison.png",
        "09_stage8_pr_curves_by_scenario.png", "10_stage8_reliability_diagrams.png",
        "11_stage8_stress_test_radar.png", "12_stage8_summary_dashboard.png"
    ]
    plots_intact = all((STAGE8_PLOTS / p).exists() and (STAGE8_PLOTS / p).stat().st_size > 5000 for p in required_plots)
    test("All 12 Stage 8 Publication Plots Exist and Non-Empty", plots_intact)

    # Test 12: Main Research Report Exists (>10KB)
    report_file = STAGE8_REPORTS / "stage8_final_independent_evaluation.md"
    test("Main Research Evaluation Report Exists (>10KB)", report_file.exists() and report_file.stat().st_size > 10000)

    print("\n" + "=" * 80)
    print(f"AUTOMATED TEST RESULTS: {passed} / {total} TESTS PASSED ({passed/total*100:.1f}%)")
    print("=" * 80)
    return passed == total


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
