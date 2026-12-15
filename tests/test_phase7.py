"""
tests/test_phase7.py — Phase 7 Unit and Integration Tests
===========================================================
Validates:
  1. Test evaluation results artifact (JSON and PKL).
  2. Test predictions CSV file integrity (15,000 rows, 22 columns, safe identifiers).
  3. Generation and existence of Figures 26-31.
  4. Test dataset protection and reproducibility.
  5. Generalization performance of champion models.
"""

import json
import os
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from conftest import legacy_fixture_path
from src.config import MODELS_DIR, REPORTS_DIR


class TestPhase7ModelEvaluation(unittest.TestCase):

    def setUp(self):
        self.json_path = MODELS_DIR / "phase7_test_evaluation_results.json"
        self.pkl_path = MODELS_DIR / "phase7_test_evaluation_meta.pkl"
        self.pred_path = legacy_fixture_path("phase7_test_predictions.csv")
        self.figures_dir = REPORTS_DIR / "figures"
        self.test_data_path = legacy_fixture_path("phase4_test.csv")

        self.expected_models = [
            "XGBoost (SMOTENC)",
            "LightGBM (SMOTENC)",
            "CatBoost (SMOTENC)",
            "XGBoost (Cost-Sensitive)",
            "LightGBM (Cost-Sensitive)",
            "CatBoost (Cost-Sensitive)",
        ]

    def test_01_artifacts_exist_and_valid(self):
        """Verify evaluation results exist and contain all 6 models with valid metrics."""
        self.assertTrue(self.json_path.exists(), "phase7_test_evaluation_results.json missing")
        self.assertTrue(self.pkl_path.exists(), "phase7_test_evaluation_meta.pkl missing")

        with open(self.json_path, "r") as f:
            data = json.load(f)

        for m in self.expected_models:
            self.assertIn(m, data)
            entry = data[m]
            self.assertTrue(0.90 <= entry["pr_auc"] <= 1.0)
            self.assertTrue(0.95 <= entry["roc_auc"] <= 1.0)
            self.assertIn("at_opt_f1", entry)
            self.assertIn("at_opt_f2", entry)
            self.assertIn("at_opt_cost", entry)

            m_f1 = entry["at_opt_f1"]
            self.assertTrue(0.80 <= m_f1["f1"] <= 1.0)
            self.assertTrue(0.75 <= m_f1["recall"] <= 1.0)
            self.assertTrue(0.80 <= m_f1["precision"] <= 1.0)

    def test_02_test_predictions_csv_integrity(self):
        """Verify phase7_test_predictions.csv format and lack of PII."""
        self.assertTrue(self.pred_path.exists(), "phase7_test_predictions.csv missing")
        df_preds = pd.read_csv(self.pred_path)

        self.assertEqual(len(df_preds), 15000)
        self.assertEqual(df_preds.shape[1], 22)
        self.assertEqual(df_preds.isnull().sum().sum(), 0)

        # Check required columns
        self.assertIn("transaction_id", df_preds.columns)
        self.assertIn("step", df_preds.columns)
        self.assertIn("amount", df_preds.columns)
        self.assertIn("isFraud_true", df_preds.columns)

        # Confirm ID format: TXN_TEST_XXXXX
        self.assertTrue(df_preds["transaction_id"].str.startswith("TXN_TEST_").all())

        # Check probability bounds
        prob_cols = [c for c in df_preds.columns if c.startswith("prob_")]
        self.assertEqual(len(prob_cols), 6)
        for c in prob_cols:
            self.assertTrue((df_preds[c] >= 0.0).all() and (df_preds[c] <= 1.0).all())

    def test_03_figures_26_to_31_exist(self):
        """Verify Figures 26 through 31 are non-empty."""
        expected_figs = [
            "26_test_roc_curves.png",
            "27_test_precision_recall_curves.png",
            "28_test_confusion_matrices.png",
            "29_val_vs_test_comparison.png",
            "30_test_model_comparison_profile.png",
            "31_financial_cost_comparison.png",
        ]
        for fig_name in expected_figs:
            fig_path = self.figures_dir / fig_name
            self.assertTrue(fig_path.exists(), f"Figure {fig_name} missing")
            self.assertGreater(os.path.getsize(fig_path), 10000, f"Figure {fig_name} empty")

    def test_04_champion_generalization(self):
        """Verify primary champion LightGBM (Cost-Sensitive) generalizes cleanly."""
        with open(self.json_path, "r") as f:
            data = json.load(f)

        lgb = data["LightGBM (Cost-Sensitive)"]
        self.assertGreater(lgb["pr_auc"], 0.95, "Champion PR-AUC dropped below 0.95 on test!")
        self.assertGreater(lgb["at_opt_f1"]["f1"], 0.88, "Champion F1 dropped below 0.88 on test!")
        self.assertGreater(lgb["at_opt_f1"]["precision"], 0.90, "Champion Precision dropped below 0.90!")
        self.assertGreater(lgb["at_opt_f2"]["recall"], 0.90, "Champion F2 recall dropped below 0.90!")

    def test_05_test_data_leakage_absence(self):
        """Confirm phase4_test.csv shape and target balance remained untouched."""
        test_df = pd.read_csv(self.test_data_path)
        self.assertEqual(len(test_df), 15000)
        self.assertEqual(test_df["isFraud"].sum(), 177)
        self.assertEqual(test_df.shape[1], 42)


if __name__ == "__main__":
    unittest.main()
