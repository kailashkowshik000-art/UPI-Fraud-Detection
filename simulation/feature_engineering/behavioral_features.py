"""
behavioral_features.py — Pre-Authorization Causal Behavioral Feature Engine
============================================================================
Computes all expanding-window historical features, rolling velocity features,
and pre-authorization liquidity ratios strictly from prior transactions (t_j < t_i).
Guarantees zero future leakage across the continuous 180-day timeline.

Mathematical Formulations:
  - sender_historical_txn_count: count(t_j < t_i)
  - sender_historical_avg_amount: mean(amount_j for t_j < t_i) (0.0 if count=0)
  - sender_historical_std_amount: std(amount_j for t_j < t_i) (0.0 if count<2)
  - sender_historical_max_amount: max(amount_j for t_j < t_i) (0.0 if count=0)
  - amount_to_historical_avg_ratio: amount / (sender_historical_avg_amount + 1.0)
  - amount_to_historical_max_ratio: amount / (sender_historical_max_amount + 1.0)
  - balance_utilization_ratio: amount / (sender_balance_before + 1.0)
  - Rolling windows: [t_i - 10m, t_i), [t_i - 1h, t_i), [t_i - 24h, t_i)
"""

from typing import Dict, List, Tuple
from collections import defaultdict, deque
import math
import numpy as np
import pandas as pd


class StatefulBehavioralFeatureEngine:
    """
    Stateful streaming feature computer. Maintains strictly causal entity state
    as transactions are processed chronologically.
    """

    def __init__(self):
        # sender_id -> list of (timestamp_hours, amount)
        self.sender_history: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        # Running statistics for O(1) expanding window computation
        self.sender_stats: Dict[str, Dict] = defaultdict(lambda: {
            "count": 0,
            "sum": 0.0,
            "sum_sq": 0.0,
            "max": 0.0,
        })

    def compute_pre_auth_features_and_update(self, raw_txn: Dict) -> Dict:
        """
        Computes all 13 temporal and velocity features for transaction i strictly
        BEFORE updating sender history with transaction i's amount.
        """
        sender_id = raw_txn["sender_id"]
        t_i = raw_txn["timestamp_hours"]
        amt = raw_txn["amount"]
        bal = raw_txn["sender_balance_before"]

        stats = self.sender_stats[sender_id]
        history = self.sender_history[sender_id]

        # 1. Expanding window historical features (strictly prior)
        hist_count = stats["count"]
        if hist_count == 0:
            hist_avg = 0.0
            hist_std = 0.0
            hist_max = 0.0
        else:
            hist_avg = stats["sum"] / hist_count
            hist_max = stats["max"]
            if hist_count >= 2:
                variance = max(0.0, (stats["sum_sq"] - (stats["sum"] ** 2) / hist_count) / (hist_count - 1))
                hist_std = math.sqrt(variance)
            else:
                hist_std = 0.0

        # Ratios
        amt_to_avg = amt / (hist_avg + 1.0)
        amt_to_max = amt / (hist_max + 1.0)
        bal_util = amt / (bal + 1.0)

        # 2. Rolling velocity features (strictly prior: t_j < t_i)
        t_10m = t_i - (10.0 / 60.0)
        t_1h = t_i - 1.0
        t_24h = t_i - 24.0

        count_10m = 0
        sum_10m = 0.0
        count_1h = 0
        sum_1h = 0.0
        count_24h = 0
        sum_24h = 0.0

        # Scan backwards through recent history
        for past_t, past_amt in reversed(history):
            if past_t < t_24h:
                break
            count_24h += 1
            sum_24h += past_amt
            if past_t >= t_1h:
                count_1h += 1
                sum_1h += past_amt
                if past_t >= t_10m:
                    count_10m += 1
                    sum_10m += past_amt

        # Assemble features into dict
        engineered = dict(raw_txn)
        engineered.update({
            "sender_historical_txn_count": int(hist_count),
            "sender_historical_avg_amount": round(float(hist_avg), 2),
            "sender_historical_std_amount": round(float(hist_std), 2),
            "sender_historical_max_amount": round(float(hist_max), 2),
            "amount_to_historical_avg_ratio": round(float(amt_to_avg), 3),
            "amount_to_historical_max_ratio": round(float(amt_to_max), 3),
            "balance_utilization_ratio": round(float(bal_util), 3),
            "txn_count_last_10m": int(count_10m),
            "txn_amount_sum_last_10m": round(float(sum_10m), 2),
            "txn_count_last_1h": int(count_1h),
            "txn_amount_sum_last_1h": round(float(sum_1h), 2),
            "txn_count_last_24h": int(count_24h),
            "txn_amount_sum_last_24h": round(float(sum_24h), 2),
        })

        # 3. Post-calculation causal state update
        history.append((t_i, amt))
        stats["count"] += 1
        stats["sum"] += amt
        stats["sum_sq"] += amt * amt
        stats["max"] = max(stats["max"], amt)

        return engineered
