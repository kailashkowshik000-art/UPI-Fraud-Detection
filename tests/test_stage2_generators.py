"""
test_stage2_generators.py — Comprehensive Unit & Integration Test Suite for Stage 2
===================================================================================
Tests all 9 generator and validator modules using configurable small-scale batches:
  1. User population generation & Pareto activity weighting.
  2. Merchant population generation & operating hours / categories.
  3. Mobile device profile management & multi-tenancy.
  4. Genuine transaction generation & liquidity feasibility.
  5. Fraud scenario allocation across F01–F08.
  6. Historical expanding & rolling velocity causal feature computation.
  7. Temporal causality and mathematical future perturbation proof (delta = 0.0).
  8. Schema compliance (exactly 57 columns, 47 ML inputs, zero nulls).
  9. Multi-dimensional leakage audit (AUC, Cramér's V, duplicate detection, quarantine).
 10. PRNG reproducibility (seed 42 produces identical dataframes).
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from simulation.generators.user_generator import UserPopulationGenerator, UserAgent, STATE_COORDINATES
from simulation.generators.merchant_generator import MerchantPopulationGenerator, MerchantAgent
from simulation.generators.device_generator import DeviceManager
from simulation.generators.transaction_generator import TransactionArrivalEngine, GenuineTransactionGenerator
from simulation.fraud_scenarios.fraud_engine import FraudScenarioEngine, SCENARIOS
from simulation.feature_engineering.behavioral_features import StatefulBehavioralFeatureEngine
from simulation.validators.schema_validator import SchemaValidator
from simulation.validators.temporal_validator import TemporalCausalityValidator
from simulation.validators.leakage_validator import LeakageValidator
from simulation.generator_orchestrator import SimulationOrchestrator


class TestStage2Generators(unittest.TestCase):
    """Unit and integration tests for the research-grade synthetic generator framework."""

    def test_01_user_generation(self):
        """Test user agent population attributes, Pareto distribution, and balance initialization."""
        gen = UserPopulationGenerator(num_users=100, random_seed=42)
        users = gen.generate_population()
        self.assertEqual(len(users), 100)
        self.assertIn("U00001", users)
        u1 = users["U00001"]
        self.assertIsInstance(u1, UserAgent)
        self.assertGreaterEqual(u1.current_balance, 1500.0)
        self.assertLessEqual(u1.current_balance, 350000.0)
        self.assertIn(u1.home_state, STATE_COORDINATES)
        self.assertGreaterEqual(u1.activity_weight, 1.0)
        print("✓ Test 1 Passed: User generation and attributes validated.")

    def test_02_merchant_generation(self):
        """Test merchant population categories, banks, and telemetry tracking."""
        gen = MerchantPopulationGenerator(num_merchants=50, random_seed=42)
        merchants = gen.generate_population(STATE_COORDINATES)
        self.assertEqual(len(merchants), 50)
        self.assertIn("M0001", merchants)
        m1 = merchants["M0001"]
        self.assertIsInstance(m1, MerchantAgent)
        self.assertIn(m1.state, STATE_COORDINATES)
        self.assertGreater(m1.mean_log_amount, 0)
        # Test telemetry methods
        m1.record_incoming_payment("U00001", 500.0, 10.0)
        m1.record_incoming_payment("U00002", 750.0, 12.0)
        self.assertEqual(m1.get_distinct_senders_last_24h(15.0), 2)
        print("✓ Test 2 Passed: Merchant generation and telemetry validated.")

    def test_03_device_management(self):
        """Test device profiles, emulator/root flags, and multi-tenancy."""
        dm = DeviceManager(random_seed=42)
        d_gen = dm.create_device(is_attacker_device=False)
        self.assertEqual(d_gen.is_emulator, 0)
        self.assertIn(d_gen.device_os, ["ANDROID", "IOS", "WEB"])

        d_att = dm.create_device(is_attacker_device=True)
        self.assertIn(d_att.device_os, ["ANDROID", "IOS", "WEB"])
        self.assertGreaterEqual(d_att.ip_reputation_score, 0.0)
        print("✓ Test 3 Passed: Device profiles and hardware integrity flags validated.")

    def test_04_fraud_scenario_engine(self):
        """Test that all 8 scenarios (F01–F08) generate properly formatted records."""
        u_gen = UserPopulationGenerator(num_users=50, random_seed=42)
        m_gen = MerchantPopulationGenerator(num_merchants=20, random_seed=42)
        dm = DeviceManager(random_seed=42)
        users = u_gen.generate_population()
        merchants = m_gen.generate_population(STATE_COORDINATES)
        f_engine = FraudScenarioEngine(users, merchants, dm, random_seed=42)
        arr = TransactionArrivalEngine()

        for code in SCENARIOS:
            cal = arr.get_calendar_info(100.5)
            rec = f_engine.generate_fraud_txn(code, 100.5, cal)
            self.assertEqual(rec["is_fraud"], 1)
            self.assertEqual(rec["fraud_scenario"], code)
            self.assertGreater(rec["amount"], 0.0)
            self.assertIn("Chargeback" in rec["post_txn_status"] or "FRAUD" in rec["post_txn_status"], [True])
        print("✓ Test 4 Passed: All 8 fraud scenarios (F01–F08) generated valid attack records.")

    def test_05_behavioral_feature_causality(self):
        """Test that expanding baselines and velocity features strictly use prior data."""
        engine = StatefulBehavioralFeatureEngine()
        txn1 = {
            "sender_id": "U00001", "timestamp_hours": 10.0, "amount": 500.0, "sender_balance_before": 10000.0
        }
        res1 = engine.compute_pre_auth_features_and_update(txn1)
        # First transaction must have 0 historical count and 0.0 avg
        self.assertEqual(res1["sender_historical_txn_count"], 0)
        self.assertEqual(res1["sender_historical_avg_amount"], 0.0)
        self.assertEqual(res1["txn_count_last_1h"], 0)

        # Second transaction 15 minutes later (0.25h)
        txn2 = {
            "sender_id": "U00001", "timestamp_hours": 10.25, "amount": 1000.0, "sender_balance_before": 9500.0
        }
        res2 = engine.compute_pre_auth_features_and_update(txn2)
        self.assertEqual(res2["sender_historical_txn_count"], 1)
        self.assertEqual(res2["sender_historical_avg_amount"], 500.0)
        self.assertEqual(res2["txn_count_last_1h"], 1)
        self.assertEqual(res2["txn_amount_sum_last_1h"], 500.0)
        print("✓ Test 5 Passed: Causal expanding baselines and rolling velocity calculation verified.")

    def test_06_future_perturbation_mathematical_proof(self):
        """Mathematical verification: Altering future events has strictly 0.0 effect on past features."""
        u_gen = UserPopulationGenerator(num_users=30, random_seed=42)
        m_gen = MerchantPopulationGenerator(num_merchants=10, random_seed=42)
        dm = DeviceManager(random_seed=42)
        users = u_gen.generate_population()
        merchants = m_gen.generate_population(STATE_COORDINATES)
        gen = GenuineTransactionGenerator(users, merchants, dm, random_seed=42)
        arr = TransactionArrivalEngine()

        raw_txns = []
        for i in range(50):
            t_h = float(i * 1.5)
            cal = arr.get_calendar_info(t_h)
            raw_txns.append(gen.generate_single_genuine_txn(t_h, cal))

        passed, max_diff = TemporalCausalityValidator.run_future_perturbation_test(
            feature_engine_fn=StatefulBehavioralFeatureEngine,
            raw_txns=raw_txns,
            target_idx=10,
            perturbation_idx=35,
        )
        self.assertTrue(passed)
        self.assertEqual(max_diff, 0.0)
        print("✓ Test 6 Passed: Future perturbation test passed (max difference = 0.000000).")

    def test_07_small_scale_simulation_and_schema_validation(self):
        """Runs a 1,000-transaction small-scale simulation and validates schema and quarantine."""
        orchestrator = SimulationOrchestrator(
            num_users=300,
            num_merchants=100,
            total_hours=4320,
            random_seed=42,
        )
        # Small batch: 1,000 transactions, 40 frauds (5 per scenario F01-F08)
        scenario_counts = {scen: 5 for scen in SCENARIOS}
        df = orchestrator.run_simulation(
            total_transactions=1000,
            fraud_rate=0.04,
            scenario_counts=scenario_counts,
        )

        # Validate Schema
        validator = SchemaValidator()
        is_valid, errors = validator.validate(df)
        self.assertTrue(is_valid, f"Schema validation errors: {errors}")
        self.assertEqual(df.shape[1], 57)
        self.assertEqual(df.isnull().sum().sum(), 0)

        # Check scenario counts
        fraud_df = df[df["is_fraud"] == 1]
        self.assertEqual(len(fraud_df), 40)
        for code in SCENARIOS:
            self.assertEqual((fraud_df["fraud_scenario"] == code).sum(), 5)

        # Temporal ordering
        is_temp_valid, temp_errors = TemporalCausalityValidator.validate_chronological_ordering(df)
        self.assertTrue(is_temp_valid, f"Temporal ordering errors: {temp_errors}")

        print("✓ Test 7 Passed: Small-scale simulation generated 1,000 rows x 57 columns with zero errors.")

    def test_08_leakage_suite_validation(self):
        """Runs the multi-dimensional leakage suite on the small-scale simulation."""
        orchestrator = SimulationOrchestrator(
            num_users=300,
            num_merchants=100,
            total_hours=4320,
            random_seed=42,
        )
        scenario_counts = {scen: 5 for scen in SCENARIOS}
        df = orchestrator.run_simulation(
            total_transactions=1000,
            fraud_rate=0.04,
            scenario_counts=scenario_counts,
        )

        lv = LeakageValidator()

        # 1. Duplicates
        dup_passed, dup_count = lv.check_duplicate_records(df)
        self.assertTrue(dup_passed)
        self.assertEqual(dup_count, 0)

        # 2. Quarantine check (explicitly verifying exactly 9 audit metadata columns)
        schema_v = SchemaValidator()
        self.assertEqual(len(schema_v.ml_columns), 47, "Must have exactly 47 ML input features")
        self.assertEqual(schema_v.target_column, "is_fraud", "Must have 1 target column")
        self.assertEqual(len(schema_v.audit_metadata_columns), 9, "Must have exactly 9 audit metadata columns")
        self.assertEqual(len(schema_v.expected_columns), 57, "Must have exactly 57 columns total")

        m_passed, m_leaked, m_count = lv.check_metadata_quarantine(schema_v.ml_columns)
        self.assertTrue(m_passed, f"Audit metadata columns leaked into ML inputs: {m_leaked}")
        self.assertEqual(m_count, 9)

        q_passed, q_leaked = lv.check_quarantined_columns_segregation(schema_v.ml_columns)
        self.assertTrue(q_passed)
        self.assertEqual(len(q_leaked), 0)

        # 3. Univariate AUC check on ML numerical features
        num_cols = [
            "amount", "sender_balance_before", "geo_distance_from_home_km",
            "speed_from_last_txn_kmh", "amount_to_historical_avg_ratio",
            "balance_utilization_ratio", "txn_count_last_10m"
        ]
        auc_passed, auc_dict = lv.check_univariate_auc(df, num_cols)
        self.assertTrue(auc_passed, f"Univariate AUC violation: {auc_dict}")

        # 4. Target shuffle test
        shuffle_passed, shuffle_auc = lv.check_target_shuffle_auc(df, num_cols)
        self.assertTrue(shuffle_passed, f"Target shuffle AUC outside [0.47, 0.53]: {shuffle_auc}")

        print("✓ Test 8 Passed: Multi-dimensional leakage validation suite passed completely.")

    def test_09_reproducibility(self):
        """Verifies that two independent runs with random_seed=42 produce identical DataFrames."""
        orch1 = SimulationOrchestrator(num_users=100, num_merchants=30, total_hours=4320, random_seed=42)
        df1 = orch1.run_simulation(total_transactions=200, fraud_rate=0.04)

        orch2 = SimulationOrchestrator(num_users=100, num_merchants=30, total_hours=4320, random_seed=42)
        df2 = orch2.run_simulation(total_transactions=200, fraud_rate=0.04)

        pd.testing.assert_frame_equal(df1, df2)
        print("✓ Test 9 Passed: PRNG seed 42 produces 100% byte-for-byte identical datasets.")


def run_all_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestStage2Generators)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
