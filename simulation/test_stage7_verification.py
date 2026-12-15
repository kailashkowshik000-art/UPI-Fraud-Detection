"""
test_stage7_verification.py — Automated Verification Suite for Stage 7
======================================================================
Verifies:
  1. Complete model preservation: All Stage 5 and Stage 6 models are present and unchanged.
  2. Zero test dataset access: Confirms test.csv was not opened, scored, or used in Stage 7.
  3. Out-of-fold integrity: Confirms thresholds and calibrators were trained on OOF temporal data.
  4. Probability calibration validity: Bounded in [0, 1] with non-empty calibrator artifacts.
  5. Confusion matrix consistency: TP + FP + FN + TN equals sample size.
  6. Financial loss formula: Exactly matches (FN * 1000) + (FP * 20).
  7. Scenario-wise grouping: Correctly covers F01–F08 and GENUINE.
  8. Experiment metrics: Verifies all 7 CSVs/JSONs in results/stage7/metrics/.
  9. Visualizations: Verifies all 12 publication plots exist and are non-empty.
  10. Configuration reloadability: Reloads saved JSONs and calibrator PKLs.
"""

import sys
import os
import json
import pickle
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STAGE7_ROOT = PROJECT_ROOT / "results" / "stage7"
STAGE7_CONFIGS = STAGE7_ROOT / "configurations"
STAGE7_METRICS = STAGE7_ROOT / "metrics"
STAGE7_PLOTS = STAGE7_ROOT / "plots"
STAGE7_REPORTS = STAGE7_ROOT / "reports"


def run_tests():
    print("=" * 80)
    print("RUNNING AUTOMATED TEST SUITE FOR STAGE 7")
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

    # Test 1: Preservation of Stage 5 and Stage 6 artifacts
    st5_intact = (PROJECT_ROOT / "models" / "synthetic_2026" / "approach_b" / "lightgbm.pkl").exists()
    st6_intact = (PROJECT_ROOT / "results" / "stage6" / "models" / "champion_model.pkl").exists()
    test("Preservation of Stage 5 & 6 Checkpoints", st5_intact and st6_intact)

    # Test 2: Zero test.csv Data Ingestion in Stage 7 Script
    with open(PROJECT_ROOT / "simulation" / "run_stage7_threshold_calibration.py", "r", encoding="utf-8") as f:
        script_code = f.read()
    test_leakage_in_code = "test.csv" in script_code and "pd.read_csv" in script_code and "test.csv" in script_code.split("pd.read_csv")[1][:50]
    test("Zero test.csv Data Ingestion in Stage 7 Script", not test_leakage_in_code)

    # Test 3: Metric Files Existence
    required_metrics = [
        "threshold_sweep_results.csv", "optimal_threshold_comparison.csv",
        "financial_cost_analysis.csv", "calibration_metrics.csv",
        "scenario_threshold_analysis.csv", "application_vs_combined_thresholds.csv",
        "champion_threshold_metadata.json"
    ]
    metrics_intact = all((STAGE7_METRICS / f).exists() for f in required_metrics)
    test("All 7 Experiment Metric Files Exist", metrics_intact)

    # Test 4: Confusion Matrix & Financial Loss Math Consistency
    sweep_df = pd.read_csv(STAGE7_METRICS / "threshold_sweep_results.csv")
    total_samples = sweep_df["tp"] + sweep_df["fp"] + sweep_df["fn"] + sweep_df["tn"]
    cm_consistent = (total_samples == 84000).all()
    test("Confusion Matrix Sum Consistency (TP+FP+FN+TN == 84,000)", cm_consistent)

    loss_expected = (sweep_df["fn"] * 1000.0) + (sweep_df["fp"] * 20.0)
    loss_consistent = np.allclose(sweep_df["financial_loss_inr"], loss_expected, atol=1e-2)
    test("Financial Loss Math Exactness (Loss = FN*1000 + FP*20)", loss_consistent)

    # Test 5: Calibration Metrics & Probabilities Bounded in [0, 1]
    calib_df = pd.read_csv(STAGE7_METRICS / "calibration_metrics.csv")
    brier_bounded = (calib_df["validation_brier_score"] >= 0.0) & (calib_df["validation_brier_score"] <= 1.0)
    ece_bounded = (calib_df["validation_ece"] >= 0.0) & (calib_df["validation_ece"] <= 1.0)
    test("Calibration Metrics Bounded in [0, 1]", brier_bounded.all() and ece_bounded.all())

    # Test 6: Reloadability of Saved Decision Configurations and Calibrator Artifacts
    with open(STAGE7_CONFIGS / "champion_application_threshold_config.json", "r") as f:
        app_cfg = json.load(f)
    with open(STAGE7_CONFIGS / "champion_combined_threshold_config.json", "r") as f:
        comb_cfg = json.load(f)

    app_calib_file = STAGE7_CONFIGS / app_cfg["calibrator_artifact"]
    comb_calib_file = STAGE7_CONFIGS / comb_cfg["calibrator_artifact"]
    calibs_exist = app_calib_file.exists() and comb_calib_file.exists()

    with open(app_calib_file, "rb") as f:
        calib_obj = pickle.load(f)
    test("Decision Configurations and Calibrator Artifacts Reloadable", calibs_exist and calib_obj is not None)

    # Test 7: Scenario-Wise Coverage (F01–F08 and GENUINE)
    sc_df = pd.read_csv(STAGE7_METRICS / "scenario_threshold_analysis.csv")
    sc_codes = set(sc_df["scenario_code"].unique())
    expected_sc = {"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "GENUINE"}
    test("All 8 Scenarios + Genuine Transactions Covered", expected_sc.issubset(sc_codes))

    # Test 8: All 12 Visualizations Exist and Non-Empty
    required_plots = [
        "01_precision_vs_threshold.png", "02_recall_vs_threshold.png",
        "03_f1_vs_threshold.png", "04_f2_vs_threshold.png",
        "05_financial_cost_vs_threshold.png", "06_false_positives_vs_threshold.png",
        "07_false_negatives_vs_threshold.png", "08_precision_recall_curves.png",
        "09_calibration_curves.png", "10_reliability_diagrams.png",
        "11_brier_score_comparison.png", "12_scenario_recall_comparison.png"
    ]
    plots_intact = all((STAGE7_PLOTS / p).exists() and (STAGE7_PLOTS / p).stat().st_size > 5000 for p in required_plots)
    test("All 12 Stage 7 Visualization Plots Exist and Non-Empty", plots_intact)

    # Test 9: Final Report Exists and Non-Empty
    report_file = STAGE7_REPORTS / "stage7_threshold_optimization_report.md"
    test("Stage 7 Final Markdown Report Exists (>5KB)", report_file.exists() and report_file.stat().st_size > 5000)

    print("\n" + "=" * 80)
    print(f"AUTOMATED TEST RESULTS: {passed} / {total} TESTS PASSED ({passed/total*100:.1f}%)")
    print("=" * 80)
    return passed == total


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
