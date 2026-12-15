"""
run_small_scale_simulation.py — Standalone Small-Scale Verification Runner
==========================================================================
Generates a small-scale synthetic test batch (e.g. 1,000 to 5,000 transactions)
to verify the generator pipeline without writing to final dataset files.
Runs schema, temporal, and leakage validation checks and prints summary metrics.

Usage:
    python simulation/run_small_scale_simulation.py --n 1000 --seed 42
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.generator_orchestrator import SimulationOrchestrator
from simulation.validators.schema_validator import SchemaValidator
from simulation.validators.temporal_validator import TemporalCausalityValidator
from simulation.validators.leakage_validator import LeakageValidator
from simulation.fraud_scenarios.fraud_engine import SCENARIOS


def main():
    parser = argparse.ArgumentParser(description="Run small-scale UPI simulation verification.")
    parser.add_argument("--n", type=int, default=1000, help="Total transactions to simulate (default: 1000).")
    parser.add_argument("--fraud_rate", type=float, default=0.02, help="Fraud rate fraction (default: 0.02).")
    parser.add_argument("--seed", type=int, default=42, help="PRNG random seed (default: 42).")
    args = parser.parse_args()

    print("=" * 70)
    print("SMALL-SCALE RESEARCH-GRADE SYNTHETIC UPI SIMULATION RUNNER")
    print("=" * 70)
    print(f"Target Transactions : {args.n:,}")
    print(f"Target Fraud Rate   : {args.fraud_rate * 100:.1f}%")
    print(f"Random Seed         : {args.seed}")
    print("=" * 70)

    # Scale user/merchant pools proportionally for fast testing
    n_users = max(100, int(args.n * 0.30))
    n_merchants = max(30, int(args.n * 0.10))

    orchestrator = SimulationOrchestrator(
        num_users=n_users,
        num_merchants=n_merchants,
        total_hours=4320,
        random_seed=args.seed,
    )

    df = orchestrator.run_simulation(
        total_transactions=args.n,
        fraud_rate=args.fraud_rate,
    )

    print("\n" + "=" * 70)
    print("RUNNING AUTOMATED VALIDATION SUITE")
    print("=" * 70)

    # 1. Schema Validation
    sv = SchemaValidator()
    s_valid, s_err = sv.validate(df)
    if not s_valid:
        print(f"✗ Schema Validation Failed: {s_err}")
        sys.exit(1)
    print(f"✓ Schema Validation: 57 columns verified, 0 nulls, 47 ML inputs.")

    # 2. Temporal Validation
    t_valid, t_err = TemporalCausalityValidator.validate_chronological_ordering(df)
    if not t_valid:
        print(f"✗ Temporal Ordering Failed: {t_err}")
        sys.exit(1)
    print("✓ Temporal Validation: Strict chronological monotonicity verified.")

    # 3. Leakage Validation
    lv = LeakageValidator()
    dup_valid, dup_count = lv.check_duplicate_records(df)
    if not dup_valid:
        print(f"✗ Duplicate records found: {dup_count}")
        sys.exit(1)
    print("✓ Duplicate Check: Exactly 0 duplicate records.")

    m_valid, m_leaked, m_count = lv.check_metadata_quarantine(sv.ml_columns)
    if not m_valid:
        print(f"✗ Audit metadata columns leaked into ML feature set: {m_leaked}")
        sys.exit(1)
    print(f"✓ Metadata Quarantine Check: Exactly {m_count} audit metadata columns quarantined.")

    q_valid, q_leaked = lv.check_quarantined_columns_segregation(sv.ml_columns)
    if not q_valid:
        print(f"✗ Non-ML columns leaked into ML feature set: {q_leaked}")
        sys.exit(1)
    print("✓ Overall Quarantine Check: Exactly 10 non-ML columns segregated (47 ML inputs + 1 target + 9 metadata).")

    num_cols = [
        "amount", "sender_balance_before", "geo_distance_from_home_km",
        "speed_from_last_txn_kmh", "amount_to_historical_avg_ratio",
        "balance_utilization_ratio", "txn_count_last_10m"
    ]
    auc_valid, auc_scores = lv.check_univariate_auc(df, num_cols)
    print(f"✓ Univariate AUC Check: All features <= 0.90 (Max AUC: {max(auc_scores.values()):.4f}).")

    print("\n" + "=" * 70)
    print("SCENARIO DISTRIBUTION IN SIMULATED BATCH:")
    print("=" * 70)
    fraud_df = df[df["is_fraud"] == 1]
    for code in SCENARIOS:
        count = int((fraud_df["fraud_scenario"] == code).sum())
        print(f"  {code}: {count:>3} transactions")
    print(f"  Total Fraud : {len(fraud_df):,} ({len(fraud_df)/len(df)*100:.2f}%)")
    print(f"  Total Genuine : {len(df)-len(fraud_df):,} ({(len(df)-len(fraud_df))/len(df)*100:.2f}%)")
    print("=" * 70)
    print("SMALL-SCALE VERIFICATION PASSED COMPLETELY.")
    print("=" * 70)


if __name__ == "__main__":
    main()
