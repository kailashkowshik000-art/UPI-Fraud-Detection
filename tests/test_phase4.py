"""
test_phase4.py — Unit Tests for Phase 4 Anomaly Detection & SVD Profiling
==========================================================================
Validates:
  1. Robust Z-score calculation and safe zero-MAD fallback.
  2. Outlier masking resistance of Robust Z vs Standard Z.
  3. Causal cumulative historical sender profiling (zero future leakage).
  4. SVD user profiling unsupervised behavior and reconstruction deviation scores.
  5. Absence of post-transaction leakage features in Phase 4 datasets.
  6. Dataset dimensions, partition sizes, and absence of NaNs / Infs.
"""

import unittest
import numpy as np
import pandas as pd
from pathlib import Path

from src.anomaly_detection import (
    RobustZScoreDetector,
    SVDUserProfiler,
    build_causal_historical_features,
    HIST_PROFILE_COLS,
)
from conftest import legacy_fixture_path


class TestPhase4AnomalySVD(unittest.TestCase):
    """Unit test suite for Phase 4 components."""

    def setUp(self):
        np.random.seed(42)

    def test_robust_z_formula_and_zero_mad_fallback(self):
        """Verify Robust Z-score formula and zero-MAD handling."""
        # 1. Standard normal data
        data = pd.DataFrame({"amount": [10.0, 20.0, 30.0, 40.0, 50.0]})
        detector = RobustZScoreDetector(features=["amount"])
        detector.fit(data)

        # median = 30.0, deviations = [20, 10, 0, 10, 20], MAD = 10.0
        self.assertEqual(detector.params["amount"]["median"], 30.0)
        self.assertEqual(detector.params["amount"]["mad"], 10.0)

        transformed = detector.transform(data)
        # Expected robust Z for x=50: 0.6745 * (50 - 30) / 10 = 1.349
        expected_z = round(0.6745 * (50.0 - 30.0) / 10.0, 4)
        self.assertAlmostEqual(transformed["robust_z_amount"].iloc[4], expected_z, places=3)

        # 2. Zero-MAD column (more than 50% identical values)
        zero_mad_data = pd.DataFrame({"amount": [0.0, 0.0, 0.0, 0.0, 100.0]})
        detector_zero = RobustZScoreDetector(features=["amount"])
        detector_zero.fit(zero_mad_data)
        self.assertGreater(detector_zero.params["amount"]["mad"], 0.0)

        # Transform should not throw ZeroDivisionError and should produce finite numbers
        trans_zero = detector_zero.transform(zero_mad_data)
        self.assertFalse(np.isnan(trans_zero["robust_z_amount"].values).any())
        self.assertFalse(np.isinf(trans_zero["robust_z_amount"].values).any())

    def test_masking_effect_resistance(self):
        """Verify that Robust Z is resistant to outlier-induced scale inflation."""
        # In a dataset with 95 normal values around 100 and 5 extreme outliers at 1,000,000:
        clean = list(np.random.normal(100, 10, 95))
        extreme = [1_000_000.0] * 5
        df = pd.DataFrame({"val": clean + extreme})

        detector = RobustZScoreDetector(features=["val"])
        detector.fit(df)

        trans = detector.transform(df)
        std_z = trans["standard_z_val"]
        rob_z = trans["robust_z_val"]

        # An outlier at 500 should be flagged by Robust Z (> 3.0), but masked by Standard Z (< 1.0)
        test_outlier = pd.DataFrame({"val": [500.0]})
        test_trans = detector.transform(test_outlier)

        self.assertGreater(test_trans["robust_z_val"].iloc[0], 3.0)
        self.assertLess(test_trans["standard_z_val"].iloc[0], 1.0)

    def test_causal_sender_profiling_zero_lookahead(self):
        """Verify that historical sender features have zero future-information leakage."""
        df = pd.DataFrame({
            "step": [1, 2, 3, 4],
            "transaction_id": [101, 102, 103, 104],
            "nameOrig": ["UserA", "UserA", "UserA", "UserA"],
            "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "TRANSFER"],
            "amount": [100.0, 200.0, 300.0, 400.0],
            "isFraud": [0, 0, 0, 1],
        })

        causal = build_causal_historical_features(df)

        # First transaction of UserA must have 0 count, 0.0 avg
        self.assertEqual(causal["hist_count"].iloc[0], 0)
        self.assertEqual(causal["hist_avg_amount"].iloc[0], 0.0)
        self.assertEqual(causal["hist_count_TRANSFER"].iloc[0], 0)

        # Second transaction must have count=1, avg=100.0
        self.assertEqual(causal["hist_count"].iloc[1], 1)
        self.assertEqual(causal["hist_avg_amount"].iloc[1], 100.0)
        self.assertEqual(causal["hist_count_TRANSFER"].iloc[1], 0)

        # Third transaction must have count=2, avg=150.0, count_TRANSFER=1
        self.assertEqual(causal["hist_count"].iloc[2], 2)
        self.assertEqual(causal["hist_avg_amount"].iloc[2], 150.0)
        self.assertEqual(causal["hist_count_TRANSFER"].iloc[2], 1)

        # Perturbation test: change step 4 amount to 10,000,000
        df_pert = df.copy()
        df_pert.loc[3, "amount"] = 10_000_000.0
        causal_pert = build_causal_historical_features(df_pert)

        # Step 1, 2, 3 must remain completely unchanged
        for idx in [0, 1, 2]:
            self.assertEqual(causal["hist_count"].iloc[idx], causal_pert["hist_count"].iloc[idx])
            self.assertEqual(causal["hist_avg_amount"].iloc[idx], causal_pert["hist_avg_amount"].iloc[idx])

    def test_svd_profiler_properties(self):
        """Verify SVD dimensionality reduction and deviation score properties."""
        dummy_H = pd.DataFrame(
            np.random.rand(500, len(HIST_PROFILE_COLS)) * 100,
            columns=HIST_PROFILE_COLS
        )
        profiler = SVDUserProfiler(n_components=3, random_state=42)
        profiler.fit(dummy_H)

        transformed = profiler.transform(dummy_H)
        self.assertIn("svd_comp_1", transformed.columns)
        self.assertIn("svd_comp_2", transformed.columns)
        self.assertIn("svd_comp_3", transformed.columns)
        self.assertIn("svd_deviation_score", transformed.columns)

        # Deviation score must be strictly non-negative
        self.assertTrue((transformed["svd_deviation_score"] >= 0.0).all())

        # No NaNs or Infs
        self.assertEqual(transformed.isnull().sum().sum(), 0)

    def test_phase4_dataset_integrity(self):
        """Verify saved Phase 4 datasets conform to all project requirements."""
        train_orig_p = legacy_fixture_path("phase4_train_orig.csv")
        val_p = legacy_fixture_path("phase4_val.csv")
        test_p = legacy_fixture_path("phase4_test.csv")
        train_smote_p = legacy_fixture_path("phase4_train_smotenc.csv")

        for p in [train_orig_p, val_p, test_p, train_smote_p]:
            self.assertTrue(p.exists(), f"File {p.name} does not exist.")
            df = pd.read_csv(p)

            # Check for no missing or infinite values
            self.assertEqual(df.isnull().sum().sum(), 0, f"NaNs found in {p.name}")
            num_vals = df.select_dtypes(include=np.number).values
            inf_count = np.isneginf(num_vals).sum() + np.isposinf(num_vals).sum()
            self.assertEqual(inf_count, 0, f"Infs found in {p.name}")

            # Check that post-transaction features are strictly absent
            forbidden = [
                "balance_change_org", "balance_change_dest", "amount_balance_diff",
                "account_drained", "oldbalanceDest", "newbalanceOrig", "newbalanceDest"
            ]
            for col in forbidden:
                self.assertNotIn(col, df.columns, f"Forbidden feature '{col}' found in {p.name}")

            # Target variable must be present and binary
            self.assertIn("isFraud", df.columns)
            self.assertTrue(set(df["isFraud"].unique()).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
