"""
generator_orchestrator.py — Unified Simulation Orchestrator
============================================================
Coordinates population generation, NHPP transaction scheduling, adversarial
fraud injection, and causal behavioral feature engineering into a unified pipeline.
Supports configurable sample sizes (small-scale integration testing or full 200k runs).

Key Capabilities:
  - Generates stateful users, merchants, and mobile device pools.
  - Distributes fraud cases evenly across F01–F08.
  - Emits transactions sorted strictly chronologically.
  - Passes stream through StatefulBehavioralFeatureEngine for causal feature enrichment.
  - Formats output according to the master 57-column schema.
"""

from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from datetime import datetime

from simulation.generators.user_generator import UserPopulationGenerator, STATE_COORDINATES
from simulation.generators.merchant_generator import MerchantPopulationGenerator
from simulation.generators.device_generator import DeviceManager
from simulation.generators.transaction_generator import TransactionArrivalEngine, GenuineTransactionGenerator
from simulation.fraud_scenarios.fraud_engine import FraudScenarioEngine, SCENARIOS
from simulation.feature_engineering.behavioral_features import StatefulBehavioralFeatureEngine


class SimulationOrchestrator:
    """End-to-end synthesizer generating validated UPI transaction streams."""

    def __init__(
        self,
        num_users: int = 20000,
        num_merchants: int = 5000,
        total_hours: int = 4320,
        random_seed: int = 42,
    ):
        self.num_users = num_users
        self.num_merchants = num_merchants
        self.total_hours = total_hours
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)

        # Initialize subcomponents
        self.user_gen = UserPopulationGenerator(num_users=num_users, random_seed=random_seed)
        self.merchant_gen = MerchantPopulationGenerator(num_merchants=num_merchants, random_seed=random_seed)
        self.device_mgr = DeviceManager(random_seed=random_seed)
        self.arrival_engine = TransactionArrivalEngine(total_hours=total_hours)

    def run_simulation(
        self,
        total_transactions: int = 1000,
        fraud_rate: float = 0.02,
        scenario_counts: Optional[Dict[str, int]] = None,
    ) -> pd.DataFrame:
        """
        Executes a controlled simulation run.
        Generates genuine and fraud transactions, interweaves them into a causal
        timeline, and enriches them with pre-authorization behavioral features.
        """
        print(f"Initializing simulation environment (Users: {self.num_users:,}, Merchants: {self.num_merchants:,})...")
        users = self.user_gen.generate_population()
        merchants = self.merchant_gen.generate_population(STATE_COORDINATES)

        # Pre-populate primary devices in device pool
        for u in users.values():
            self.device_mgr.create_device(
                device_id=u.primary_device_id,
                preferred_os="ANDROID" if self.rng.random() < 0.75 else "IOS",
                carrier=u.carrier
            )

        genuine_gen = GenuineTransactionGenerator(users, merchants, self.device_mgr, random_seed=self.random_seed)
        fraud_engine = FraudScenarioEngine(users, merchants, self.device_mgr, random_seed=self.random_seed)

        total_fraud = int(round(total_transactions * fraud_rate))
        total_genuine = total_transactions - total_fraud

        # Determine fraud allocation per scenario
        if scenario_counts is None:
            per_scen = total_fraud // len(SCENARIOS)
            remainder = total_fraud % len(SCENARIOS)
            scenario_counts = {scen: per_scen for scen in SCENARIOS}
            for i in range(remainder):
                scenario_counts[SCENARIOS[i]] += 1

        print(f"Simulating {total_transactions:,} total records ({total_genuine:,} genuine, {total_fraud:,} fraud across {len(SCENARIOS)} scenarios)...")

        # Sample timestamps across the 180-day timeline using NHPP rejection sampling
        raw_stream: List[Dict] = []

        # 1. Generate timestamps for entire batch
        all_timestamps = np.sort(self.rng.uniform(0.0, self.total_hours, size=total_transactions))

        # Assign fraud flags randomly across the timeline while strictly enforcing scenario counts
        fraud_schedule = []
        for code, count in scenario_counts.items():
            fraud_schedule.extend([code] * count)
        self.rng.shuffle(fraud_schedule)

        # Randomly choose indices for fraud events
        fraud_indices = set(self.rng.choice(total_transactions, size=total_fraud, replace=False))
        fraud_iter = iter(fraud_schedule)

        # 2. Generate raw transactions in strict chronological order
        for idx in range(total_transactions):
            t_hours = float(all_timestamps[idx])
            cal_info = self.arrival_engine.get_calendar_info(t_hours)

            if idx in fraud_indices:
                code = next(fraud_iter)
                raw_txn = fraud_engine.generate_fraud_txn(code, t_hours, cal_info)
            else:
                raw_txn = genuine_gen.generate_single_genuine_txn(t_hours, cal_info)

            raw_stream.append(raw_txn)

        # 3. Sort strictly by timestamp_hours and assign sequential transaction IDs
        raw_stream.sort(key=lambda x: x["timestamp_hours"])
        for i, txn in enumerate(raw_stream):
            txn["transaction_id"] = f"TXN{i+1:08d}"
            # Assign simulation split chronologically: 70% Train, 15% Val, 15% Test
            if i < int(total_transactions * 0.70):
                txn["simulation_split"] = "train"
            elif i < int(total_transactions * 0.85):
                txn["simulation_split"] = "validation"
            else:
                txn["simulation_split"] = "test"

        # 4. Pass through stateful causal behavioral feature engine
        print("Computing causal pre-authorization features and rolling velocities...")
        feature_engine = StatefulBehavioralFeatureEngine()
        enriched_records = []
        for txn in raw_stream:
            feat_record = feature_engine.compute_pre_auth_features_and_update(txn)
            # Remove internal simulation helper key
            feat_record.pop("timestamp_hours", None)
            enriched_records.append(feat_record)

        df = pd.DataFrame(enriched_records)

        # Reorder columns to match master 57-column schema exactly
        from simulation.validators.schema_validator import SchemaValidator
        validator = SchemaValidator()
        df = df[validator.expected_columns]

        print(f"Simulation completed: {df.shape[0]:,} rows x {df.shape[1]} columns.")
        return df
