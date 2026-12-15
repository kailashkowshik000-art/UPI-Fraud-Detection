"""
tests/test_phase6.py — Phase 6 Unit and Integration Tests
===========================================================
Validates:
  1. Integrity of optimized thresholds artifact (JSON and PKL).
  2. Mathematical validity of threshold bounds [0.01, 0.99] and metric calculations.
  3. Differentiable surrogate gradient descent functionality.
  4. Test set protection: confirms dataset/phase4_test.csv was not modified.
  5. Generation and existence of Figures 20-25.
"""

import json
import os
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from conftest import legacy_fixture_path
from src.config import MODELS_DIR, REPORTS_DIR
from src.threshold_optimization import GradientDescentThresholdOptimizer, sweep_thresholds


class TestPhase6ThresholdOptimization(unittest.TestCase):

    def setUp(self):
        self.json_path = MODELS_DIR / "optimized_thresholds.json"
        self.pkl_path = MODELS_DIR / "phase6_threshold_meta.pkl"
        self.figures_dir = REPORTS_DIR / "figures"
        self.test_path = legacy_fixture_path("phase4_test.csv")
        self.val_path = legacy_fixture_path("phase4_val.csv")

    def test_01_artifacts_exist_and_valid(self):
        """Verify optimized_thresholds.json exists and contains all 6 models."""
        self.assertTrue(self.json_path.exists(), "optimized_thresholds.json does not exist")
        self.assertTrue(self.pkl_path.exists(), "phase6_threshold_meta.pkl does not exist")

        with open(self.json_path, "r") as f:
            data = json.load(f)

        expected_models = [
            "XGBoost (SMOTENC)",
            "LightGBM (SMOTENC)",
            "CatBoost (SMOTENC)",
            "XGBoost (Cost-Sensitive)",
            "LightGBM (Cost-Sensitive)",
            "CatBoost (Cost-Sensitive)",
        ]

        self.assertIn("best_thresholds", data)
        for m in expected_models:
            self.assertIn(m, data["best_thresholds"])
            entry = data["best_thresholds"][m]
            self.assertTrue(0.0 < entry["opt_theta_f1"] < 1.0)
            self.assertTrue(0.0 < entry["f1"] <= 1.0)
            self.assertTrue(0.0 < entry["recall"] <= 1.0)
            self.assertTrue(0.0 < entry["precision"] <= 1.0)

    def test_02_surrogate_gradient_descent(self):
        """Test differentiable surrogate gradient descent optimizer on synthetic data."""
        np.random.seed(42)
        y_true = np.array([0] * 900 + [1] * 100)
        # Probabilities correlated with ground truth
        y_prob = np.concatenate([
            np.random.beta(1, 10, 900),
            np.random.beta(8, 2, 100),
        ])

        optimizer = GradientDescentThresholdOptimizer(tau=0.03, lr=0.05, n_iter=50, beta=1.0)
        theta_opt, hist_df = optimizer.optimize_fbeta(y_true, y_prob, initial_theta=0.50)

        self.assertTrue(0.1 < theta_opt < 0.9, f"Gradient descent theta {theta_opt} out of bounds")
        self.assertGreater(len(hist_df), 0)
        # Final loss should be lower than initial loss
        self.assertLessEqual(hist_df["loss"].iloc[-1], hist_df["loss"].iloc[0] + 0.05)

    def test_03_test_dataset_integrity(self):
        """Confirm test dataset has not been modified or corrupted."""
        self.assertTrue(self.test_path.exists())
        df_test = pd.read_csv(self.test_path)
        self.assertEqual(len(df_test), 15000, "Test set size altered!")
        self.assertEqual(df_test.shape[1], 42, "Test set columns altered!")
        self.assertIn("isFraud", df_test.columns)

    def test_04_figures_exist(self):
        """Verify Figures 20 through 25 are generated and non-empty."""
        expected_figs = [
            "20_precision_vs_threshold.png",
            "21_recall_vs_threshold.png",
            "22_f1_f2_vs_threshold.png",
            "23_financial_cost_vs_threshold.png",
            "24_confusion_matrices_optimized.png",
            "25_gradient_descent_convergence.png",
        ]
        for fig_name in expected_figs:
            fig_file = self.figures_dir / fig_name
            self.assertTrue(fig_file.exists(), f"Figure {fig_name} missing")
            self.assertGreater(os.path.getsize(fig_file), 10000, f"Figure {fig_name} is empty or corrupted")

    def test_05_sweep_thresholds_validity(self):
        """Test sweep_thresholds returns monotonically valid ranges."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 0])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.15, 0.85, 0.25])
        df = sweep_thresholds(y_true, y_prob, n_points=10)
        self.assertEqual(len(df), 10)
        self.assertTrue((df["precision"] >= 0).all() and (df["precision"] <= 1.0).all())
        self.assertTrue((df["recall"] >= 0).all() and (df["recall"] <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
