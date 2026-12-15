"""
user_generator.py — Stateful User Agent Population Generator
============================================================
Generates and manages stateful user agents for the UPI simulation framework.
Enforces heavy-tailed Pareto activity distribution, realistic liquidity endowments,
salary deposit scheduling, home geographic coordinates, and historical state evolution.

Mathematical Specifications:
  - N = 20,000 users (IDs: U00001 to U20000).
  - Activity distribution: Pareto(alpha = 2.1), bounded to [1, 180] transactions.
  - Endowments: Initial balance ~ Lognormal(mu = 10.2, sigma = 1.1) (INR 1,500 to 350,000).
  - Monthly Salary: Lognormal(mu = 10.5, sigma = 0.8) credited on Day 1-3.
  - Home States: 10 Indian states with realistic demographic weights.
  - Account tenure: Uniform(30, 1800) days at simulation onset.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np


STATE_COORDINATES = {
    "MAHARASHTRA": (19.0760, 72.8777, 0.18),
    "DELHI": (28.6139, 77.2090, 0.14),
    "KARNATAKA": (12.9716, 77.5946, 0.14),
    "TAMIL_NADU": (13.0827, 80.2707, 0.11),
    "TELANGANA": (17.3850, 78.4867, 0.09),
    "GUJARAT": (23.0225, 72.5714, 0.09),
    "UTTAR_PRADESH": (26.8467, 80.9462, 0.09),
    "WEST_BENGAL": (22.5726, 88.3639, 0.06),
    "RAJASTHAN": (26.9124, 75.7873, 0.05),
    "ANDHRA_PRADESH": (17.6868, 83.2185, 0.05),
}

TOP_UPI_BANKS = ["SBI", "HDFC", "ICICI", "AXIS", "PNB", "BOB", "KOTAK", "INDUSIND"]
BANK_WEIGHTS = [0.28, 0.22, 0.18, 0.12, 0.08, 0.05, 0.04, 0.03]
CARRIERS = ["JIO", "AIRTEL", "VI", "BSNL"]
CARRIER_WEIGHTS = [0.44, 0.35, 0.15, 0.06]


@dataclass
class UserAgent:
    user_id: str
    home_state: str
    home_lat: float
    home_lon: float
    bank: str
    carrier: str
    account_age_days_initial: int
    initial_balance: float
    salary_amount: float
    salary_day: int
    activity_weight: float
    spending_mean_log: float
    spending_sigma_log: float
    primary_device_id: str

    # Dynamic mutable state
    current_balance: float = field(init=False)
    account_age_days: int = field(init=False)
    last_txn_time_hours: float = -1.0
    last_txn_lat: float = field(init=False)
    last_txn_lon: float = field(init=False)
    known_devices: set = field(default_factory=set)
    known_receivers: set = field(default_factory=set)

    # Historical aggregations for causal profiling
    txn_amounts: List[float] = field(default_factory=list)
    txn_timestamps_hours: List[float] = field(default_factory=list)

    def __post_init__(self):
        self.current_balance = float(self.initial_balance)
        self.account_age_days = int(self.account_age_days_initial)
        self.last_txn_lat = float(self.home_lat)
        self.last_txn_lon = float(self.home_lon)
        self.known_devices.add(self.primary_device_id)

    def apply_salary_credit_if_due(self, current_day: int, last_salary_month: int) -> int:
        """Credits salary once per calendar month during days 1 to 3."""
        current_month = current_day // 30
        if current_month > last_salary_month and (current_day % 30) in [1, 2, 3]:
            self.current_balance += self.salary_amount
            return current_month
        return last_salary_month

    def record_transaction(self, amount: float, timestamp_hours: float, lat: float, lon: float, device_id: str, receiver_id: str):
        """Updates internal state causally when a transaction is executed."""
        self.current_balance = max(0.0, self.current_balance - amount)
        self.last_txn_time_hours = timestamp_hours
        self.last_txn_lat = lat
        self.last_txn_lon = lon
        self.known_devices.add(device_id)
        self.known_receivers.add(receiver_id)
        self.txn_amounts.append(amount)
        self.txn_timestamps_hours.append(timestamp_hours)


class UserPopulationGenerator:
    """Generates the full synthetic user agent population with reproducible PRNG state."""

    def __init__(self, num_users: int = 20000, random_seed: int = 42):
        self.num_users = num_users
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

    def generate_population(self) -> Dict[str, UserAgent]:
        users: Dict[str, UserAgent] = {}
        states = list(STATE_COORDINATES.keys())
        state_probs = [STATE_COORDINATES[s][2] for s in states]

        for i in range(1, self.num_users + 1):
            user_id = f"U{i:05d}"
            state = self.rng.choice(states, p=state_probs)
            base_lat, base_lon, _ = STATE_COORDINATES[state]
            # Gaussian spatial jitter (~8-10 km radius)
            lat = float(base_lat + self.rng.normal(0, 0.08))
            lon = float(base_lon + self.rng.normal(0, 0.08))

            bank = self.rng.choice(TOP_UPI_BANKS, p=BANK_WEIGHTS)
            carrier = self.rng.choice(CARRIERS, p=CARRIER_WEIGHTS)
            acct_age = int(self.rng.uniform(30, 1800))

            init_bal = float(np.clip(self.rng.lognormal(mean=10.2, sigma=1.1), 1500.0, 350000.0))
            salary = float(np.clip(self.rng.lognormal(mean=10.5, sigma=0.8), 18000.0, 180000.0))
            sal_day = int(self.rng.choice([1, 2, 3]))

            # Pareto activity weight (alpha = 2.1)
            raw_pareto = self.rng.pareto(a=2.1) + 1.0
            activity = float(np.clip(raw_pareto, 1.0, 180.0))

            spending_mu = float(self.rng.uniform(6.0, 7.8))  # log-INR median ~400 to 2,400
            spending_sigma = float(self.rng.uniform(0.6, 1.1))
            dev_id = f"DEV{i:06d}"

            users[user_id] = UserAgent(
                user_id=user_id,
                home_state=state,
                home_lat=lat,
                home_lon=lon,
                bank=bank,
                carrier=carrier,
                account_age_days_initial=acct_age,
                initial_balance=init_bal,
                salary_amount=salary,
                salary_day=sal_day,
                activity_weight=activity,
                spending_mean_log=spending_mu,
                spending_sigma_log=spending_sigma,
                primary_device_id=dev_id,
            )

        return users
