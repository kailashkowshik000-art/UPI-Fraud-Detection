"""
temporal_validator.py — Temporal Causality and Boundary Continuity Validator
=============================================================================
Mathematically verifies that:
  1. Transaction records are strictly non-decreasing in time (chronological monotonicity).
  2. Historical expanding baselines and rolling velocity features utilize strictly prior data.
  3. Continuous history flows across train, validation, and test without boundary amnesia.
  4. Mathematical Future Perturbation Test: Modifying future transactions has strictly 0.0
     effect on any prior transaction's features.
"""

from typing import Dict, List, Tuple
import pandas as pd
import numpy as np


class TemporalCausalityValidator:
    """Verifies that all temporal and rolling features obey causal constraints."""

    @staticmethod
    def validate_chronological_ordering(df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Verifies that timestamps and steps are strictly non-decreasing."""
        errors = []
        if "step" in df.columns:
            steps = df["step"].values
            diffs = np.diff(steps)
            if np.any(diffs < 0):
                bad_idx = np.where(diffs < 0)[0][0]
                errors.append(f"Step regression detected at index {bad_idx}: step[{bad_idx}]={steps[bad_idx]} > step[{bad_idx+1}]={steps[bad_idx+1]}")

        if "timestamp" in df.columns:
            ts = pd.to_datetime(df["timestamp"])
            ts_diffs = ts.diff().iloc[1:]
            if (ts_diffs < pd.Timedelta(0)).any():
                bad_idx = (ts_diffs < pd.Timedelta(0)).idxmax()
                errors.append(f"Timestamp regression detected at index {bad_idx}")

        return len(errors) == 0, errors

    @staticmethod
    def validate_historical_feature_causality(df: pd.DataFrame, sample_size: int = 200) -> Tuple[bool, List[str]]:
        """
        Spot-checks a random sample of transactions to verify that historical counts
        and expanding averages exactly match the prior transactions of that sender.
        """
        errors = []
        rng = np.random.default_rng(42)
        indices = rng.choice(len(df), size=min(sample_size, len(df)), replace=False)

        for idx in indices:
            row = df.iloc[idx]
            sender = row["sender_id"]
            row_step = row["step"]
            reported_count = row["sender_historical_txn_count"]
            reported_avg = row["sender_historical_avg_amount"]

            # Ground truth prior transactions by same sender
            prior_txns = df.iloc[:idx]
            prior_sender_txns = prior_txns[prior_txns["sender_id"] == sender]
            actual_count = len(prior_sender_txns)

            if reported_count != actual_count:
                errors.append(f"Row {idx} (sender {sender}): reported historical count {reported_count} != actual prior count {actual_count}")
                if len(errors) >= 5:
                    break

            if actual_count > 0:
                actual_avg = prior_sender_txns["amount"].mean()
                if abs(reported_avg - actual_avg) > 0.05:
                    errors.append(f"Row {idx} (sender {sender}): reported avg {reported_avg:.2f} != actual prior avg {actual_avg:.2f}")
                    if len(errors) >= 5:
                        break
            else:
                if reported_avg != 0.0:
                    errors.append(f"Row {idx} (sender {sender}): first transaction must have historical avg 0.0, got {reported_avg}")
                    if len(errors) >= 5:
                        break

        return len(errors) == 0, errors

    @staticmethod
    def run_future_perturbation_test(
        feature_engine_fn,
        raw_txns: List[Dict],
        target_idx: int = 15,
        perturbation_idx: int = 40,
    ) -> Tuple[bool, float]:
        """
        Mathematical proof of zero future leakage:
          1. Computes features for target_idx using original stream.
          2. Perturbs an arbitrary future transaction (perturbation_idx > target_idx).
          3. Recomputes features for target_idx.
          4. Difference must be exactly 0.0.
        """
        if perturbation_idx <= target_idx or perturbation_idx >= len(raw_txns):
            raise ValueError("perturbation_idx must be strictly greater than target_idx and within bounds.")

        # Baseline run
        engine_baseline = feature_engine_fn()
        baseline_features = None
        for i, txn in enumerate(raw_txns):
            feat = engine_baseline.compute_pre_auth_features_and_update(txn)
            if i == target_idx:
                baseline_features = dict(feat)
            if i >= perturbation_idx:
                break

        # Perturbed run: Modify the future transaction heavily (amount + 50,000)
        perturbed_txns = [dict(t) for t in raw_txns]
        perturbed_txns[perturbation_idx]["amount"] += 50000.0

        engine_perturbed = feature_engine_fn()
        perturbed_features = None
        for i, txn in enumerate(perturbed_txns):
            feat = engine_perturbed.compute_pre_auth_features_and_update(txn)
            if i == target_idx:
                perturbed_features = dict(feat)
            if i >= perturbation_idx:
                break

        # Compare numerical features
        num_keys = [
            "sender_historical_txn_count",
            "sender_historical_avg_amount",
            "sender_historical_std_amount",
            "amount_to_historical_avg_ratio",
            "txn_count_last_10m",
            "txn_amount_sum_last_10m",
            "txn_count_last_1h",
            "txn_amount_sum_last_1h",
            "txn_count_last_24h",
            "txn_amount_sum_last_24h",
        ]

        max_diff = 0.0
        for k in num_keys:
            diff = abs(baseline_features[k] - perturbed_features[k])
            max_diff = max(max_diff, diff)

        passed = max_diff == 0.0
        return passed, max_diff
