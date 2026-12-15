"""
merchant_generator.py — Stateful Merchant Population Generator
==============================================================
Generates and maintains stateful merchant entities for the UPI simulation ecosystem.
Supports 10 diverse retail and digital commercial categories with realistic
ticket sizes, operating hours, acquiring bank relationships, and dynamic
central-switch telemetry (24h distinct senders, inflow/outflow ratio).

Mathematical Specifications:
  - M = 5,000 merchants (IDs: M0001 to M5000).
  - 10 Merchant categories with empirical ticket distribution parameters.
  - Registration age: Uniform(15, 1200) days.
  - Dynamic 24h rolling window telemetry for consortium risk modeling.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


MERCHANT_CATEGORIES = {
    "GROCERY": {"weight": 0.26, "mu": 5.8, "sigma": 0.7, "open_h": 7, "close_h": 22},      # ~₹150 to ₹800
    "DINING": {"weight": 0.18, "mu": 6.3, "sigma": 0.8, "open_h": 11, "close_h": 23},     # ~₹250 to ₹1,500
    "SHOPPING": {"weight": 0.16, "mu": 7.4, "sigma": 0.9, "open_h": 10, "close_h": 22},   # ~₹800 to ₹4,500
    "UTILITIES": {"weight": 0.09, "mu": 6.8, "sigma": 0.8, "open_h": 0, "close_h": 24},    # ~₹400 to ₹2,500
    "ENTERTAINMENT": {"weight": 0.07, "mu": 6.5, "sigma": 0.7, "open_h": 9, "close_h": 24}, # ~₹300 to ₹1,800
    "TRAVEL": {"weight": 0.06, "mu": 7.6, "sigma": 1.1, "open_h": 5, "close_h": 24},       # ~₹1,000 to ₹8,000
    "HEALTH": {"weight": 0.06, "mu": 6.9, "sigma": 0.9, "open_h": 8, "close_h": 22},       # ~₹500 to ₹3,000
    "EDUCATION": {"weight": 0.04, "mu": 8.0, "sigma": 1.0, "open_h": 9, "close_h": 19},    # ~₹1,500 to ₹15,000
    "GAMING": {"weight": 0.04, "mu": 5.5, "sigma": 1.2, "open_h": 0, "close_h": 24},       # ~₹100 to ₹3,000
    "FINANCIAL_SERVICES": {"weight": 0.04, "mu": 8.5, "sigma": 1.1, "open_h": 0, "close_h": 24}, # ~₹2,000 to ₹25,000
}

MERCHANT_BANKS = ["HDFC", "ICICI", "SBI", "AXIS", "KOTAK", "INDUSIND", "YES_BANK"]
MERCHANT_BANK_WEIGHTS = [0.32, 0.28, 0.15, 0.12, 0.06, 0.04, 0.03]


@dataclass
class MerchantAgent:
    merchant_id: str
    category: str
    bank: str
    state: str
    lat: float
    lon: float
    registration_age_days_initial: int
    mean_log_amount: float
    sigma_log_amount: float
    open_hour: int
    close_hour: int

    # Dynamic 24h state telemetry
    total_txns: int = 0
    recent_events_24h: List[Tuple[float, str, float, str]] = field(default_factory=list) # (timestamp_h, sender_id, amount, direction)

    def prune_stale_24h_telemetry(self, current_time_hours: float):
        """Removes telemetry events older than 24 hours (causal sliding window)."""
        cutoff = current_time_hours - 24.0
        self.recent_events_24h = [e for e in self.recent_events_24h if e[0] >= cutoff]

    def record_incoming_payment(self, sender_id: str, amount: float, timestamp_hours: float):
        """Records an incoming merchant payment for telemetry computation."""
        self.prune_stale_24h_telemetry(timestamp_hours)
        self.recent_events_24h.append((timestamp_hours, sender_id, amount, "INFLOW"))
        self.total_txns += 1

    def record_outflow(self, amount: float, timestamp_hours: float):
        """Records an immediate outflow / settlement (crucial for detecting mule cash-outs)."""
        self.prune_stale_24h_telemetry(timestamp_hours)
        self.recent_events_24h.append((timestamp_hours, "SETTLEMENT", amount, "OUTFLOW"))

    def get_distinct_senders_last_24h(self, current_time_hours: float) -> int:
        """Computes receiver_distinct_senders_last_24h causally."""
        self.prune_stale_24h_telemetry(current_time_hours)
        senders = {e[1] for e in self.recent_events_24h if e[3] == "INFLOW"}
        return len(senders)

    def get_inflow_to_outflow_ratio_24h(self, current_time_hours: float) -> float:
        """
        Computes receiver_inflow_to_outflow_ratio_24h causally.
        In normal merchant activity, daily revenue accumulates or settles periodically (~0.8 to 1.5).
        In mule/layering fraud, funds are swept instantly out via cash-out (ratio << 0.15).
        """
        self.prune_stale_24h_telemetry(current_time_hours)
        inflow = sum(e[2] for e in self.recent_events_24h if e[3] == "INFLOW")
        outflow = sum(e[2] for e in self.recent_events_24h if e[3] == "OUTFLOW")
        if outflow <= 0.0:
            return 1.0  # Safe default if no outflow recorded yet
        return float(np.clip(inflow / (outflow + 1e-5), 0.01, 10.0))


class MerchantPopulationGenerator:
    """Generates the merchant population with realistic business profiles and locations."""

    def __init__(self, num_merchants: int = 5000, random_seed: int = 42):
        self.num_merchants = num_merchants
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed + 101)

    def generate_population(self, state_coords: Dict[str, Tuple[float, float, float]]) -> Dict[str, MerchantAgent]:
        merchants: Dict[str, MerchantAgent] = {}
        cats = list(MERCHANT_CATEGORIES.keys())
        cat_weights = [MERCHANT_CATEGORIES[c]["weight"] for c in cats]
        states = list(state_coords.keys())
        state_probs = [state_coords[s][2] for s in states]

        for i in range(1, self.num_merchants + 1):
            merchant_id = f"M{i:04d}"
            cat = self.rng.choice(cats, p=cat_weights)
            spec = MERCHANT_CATEGORIES[cat]

            state = self.rng.choice(states, p=state_probs)
            base_lat, base_lon, _ = state_coords[state]
            # Commercial urban scatter
            lat = float(base_lat + self.rng.normal(0, 0.05))
            lon = float(base_lon + self.rng.normal(0, 0.05))

            bank = self.rng.choice(MERCHANT_BANKS, p=MERCHANT_BANK_WEIGHTS)
            reg_age = int(self.rng.uniform(15, 1200))

            merchants[merchant_id] = MerchantAgent(
                merchant_id=merchant_id,
                category=cat,
                bank=bank,
                state=state,
                lat=lat,
                lon=lon,
                registration_age_days_initial=reg_age,
                mean_log_amount=spec["mu"],
                sigma_log_amount=spec["sigma"],
                open_hour=spec["open_h"],
                close_hour=spec["close_h"],
            )

        return merchants
