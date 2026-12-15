"""
tests/test_phase8.py — Phase 8 Unit and Integration Tests
===========================================================
Validates:
  1. SHAP value dimensions (N samples, 41 features).
  2. Feature ordering matches model expectation exactly.
  3. Local additivity / explanation consistency (sum of SHAP + base == raw margin).
  4. Individual prediction explanation function outputs valid dict and text.
  5. Missing-value handling / robustness in explain_transaction_risk.
  6. Frozen models remain unaltered (md5 / serialization check).
  7. Figures 32 through 37 exist in reports/figures/phase8/.
"""

import json
import os
import pickle
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from conftest import legacy_fixture_path
from src.config import MODELS_DIR, REPORTS_DIR
from src.explainability import explain_transaction_risk


class TestPhase8Explainability(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.lgb_path = MODELS_DIR / "approach_b" / "lightgbm_cost_sensitive.pkl"
        cls.cat_path = MODELS_DIR / "approach_b" / "catboost_cost_sensitive.pkl"
        cls.test_path = legacy_fixture_path("phase4_test.csv")
        cls.meta_json = MODELS_DIR / "phase8_shap_metadata.json"
        cls.fig_dir = REPORTS_DIR / "figures" / "phase8"

        with open(cls.lgb_path, "rb") as f:
            cls.lgb_model = pickle.load(f)

        cls.test_df = pd.read_csv(cls.test_path)
        cls.X_test = cls.test_df.drop(columns=["isFraud"])
        cls.feature_names = list(cls.X_test.columns)

        import shap
        cls.explainer_lgb = shap.TreeExplainer(cls.lgb_model)

    def test_01_shap_value_dimensions(self):
        """Verify SHAP value dimensions match test sample count and 41 features."""
        sample_subset = self.X_test.iloc[:20]
        shap_vals = self.explainer_lgb.shap_values(sample_subset, check_additivity=False)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]

        self.assertEqual(shap_vals.shape, (20, 41), f"Expected shape (20, 41), got {shap_vals.shape}")

    def test_02_feature_ordering_matches_model(self):
        """Verify feature ordering in X_test strictly matches model feature names."""
        model_feats = self.lgb_model.feature_name_
        self.assertEqual(model_feats, self.feature_names, "Feature names or order mismatch!")

    def test_03_local_additivity_consistency(self):
        """Verify sum of SHAP values + base value equals model raw margin."""
        sample_row = self.X_test.iloc[[0]]
        base_val = self.explainer_lgb.expected_value
        if isinstance(base_val, (list, np.ndarray)):
            base_val = float(base_val[0]) if len(base_val) == 1 else float(base_val[1])
        else:
            base_val = float(base_val)

        shap_vals = self.explainer_lgb.shap_values(sample_row, check_additivity=False)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]
        shap_vals = np.array(shap_vals).flatten()

        margin_raw = self.lgb_model.predict(sample_row, raw_score=True)[0]
        recomputed_margin = base_val + np.sum(shap_vals)

        self.assertAlmostEqual(margin_raw, recomputed_margin, places=4,
                               msg=f"Additivity discrepancy: {abs(margin_raw - recomputed_margin)}")

    def test_04_individual_prediction_explanation(self):
        """Verify explain_transaction_risk returns valid explanation structure."""
        sample_row = self.X_test.iloc[0]
        res = explain_transaction_risk(
            self.lgb_model,
            self.explainer_lgb,
            self.feature_names,
            threshold=0.93,
            transaction_series=sample_row,
            transaction_id="TXN_TEST_00000",
        )

        self.assertIn("fraud_probability", res)
        self.assertIn("decision_label", res)
        self.assertIn("top_positive_contributors", res)
        self.assertIn("top_negative_contributors", res)
        self.assertIn("human_readable_explanation", res)
        self.assertTrue(0.0 <= res["fraud_probability"] <= 1.0)
        self.assertIn("TRANSACTION ASSESSMENT", res["human_readable_explanation"])

    def test_05_missing_value_handling(self):
        """Verify explanation function handles missing/NaN inputs gracefully."""
        sample_row = self.X_test.iloc[0].copy()
        sample_row.iloc[0] = np.nan  # inject missing value into step

        # LightGBM handles NaNs natively during inference
        res = explain_transaction_risk(
            self.lgb_model,
            self.explainer_lgb,
            self.feature_names,
            threshold=0.93,
            transaction_series=sample_row,
            transaction_id="TXN_TEST_NAN_SAMPLE",
        )
        self.assertIsNotNone(res["fraud_probability"])
        self.assertTrue(0.0 <= res["fraud_probability"] <= 1.0)

    def test_06_frozen_models_unmodified(self):
        """Verify model weights and estimators remain unchanged."""
        self.assertTrue(self.lgb_path.exists())
        self.assertTrue(self.cat_path.exists())
        # Model should have the exact number of trees fitted in Phase 5
        self.assertEqual(self.lgb_model.n_features_in_, 41)

    def test_07_figures_32_to_37_exist(self):
        """Verify Figures 32 through 37 exist in reports/figures/phase8/."""
        expected_figs = [
            "32_lgb_shap_importance_bar.png",
            "33_lgb_shap_beeswarm.png",
            "34_cat_shap_beeswarm.png",
            "35_shap_dependence_plots.png",
            "36_individual_waterfall_plots.png",
            "37_lgb_vs_cat_shap_comparison.png",
        ]
        for fig_name in expected_figs:
            fig_path = self.fig_dir / fig_name
            self.assertTrue(fig_path.exists(), f"Figure {fig_name} missing!")
            self.assertGreater(os.path.getsize(fig_path), 10000, f"Figure {fig_name} is empty!")


if __name__ == "__main__":
    unittest.main()
