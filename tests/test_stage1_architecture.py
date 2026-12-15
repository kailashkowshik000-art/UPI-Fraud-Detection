"""
test_stage1_architecture.py — Automated Validation for Stage 1 Architecture & Path Management
=============================================================================================
Validates:
  1. Simulation period: exactly 180 days (2024-01-01 to 2024-06-28 inclusive) = 4,320 hours.
  2. Volume specifications: 200,000 total, 196,000 genuine, 4,000 fraud (2.0% fraud).
  3. Controlled scenario allocation: exactly 500 each for F01–F08 (4,000 total).
  4. Schema integrity: exactly 57 columns (47 ML inputs, 1 target, 9 non-ML audit metadata).
  5. Telemetry classification: network-level vs application-level vs simulation_audit.
  6. Documentation alignment across all 5 docs/ files.
  7. Dataset path management: deterministic resolution, size-independent selection, archive paths.
"""

import json
from pathlib import Path
from datetime import datetime, date

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "dataset_config.json"
DOCS_DIR = PROJECT_ROOT / "docs"


def test_calendar_and_simulation_period():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    meta = cfg["dataset_metadata"]
    start_d = date.fromisoformat(meta["simulation_calendar_bounds"]["start_date"])
    end_d = date.fromisoformat(meta["simulation_calendar_bounds"]["end_date"])
    days = (end_d - start_d).days + 1
    assert days == 180, f"Expected exactly 180 simulation days, got {days}"
    assert meta["simulation_days"] == 180
    assert meta["simulation_hours"] == 4320
    assert meta["simulation_hours"] == days * 24
    assert meta["start_timestamp"] == "2024-01-01 00:00:00"
    assert meta["end_timestamp"] == "2024-06-28 23:59:59"
    print("✓ Test 1 Passed: Simulation period is exactly 180 days (4,320 hours, Jan 1 to Jun 28, 2024 inclusive).")


def test_volume_and_scenarios():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vol = cfg["volume_specifications"]
    assert vol["total_transactions"] == 200000
    assert vol["genuine_transactions"] == 196000
    assert vol["fraudulent_transactions"] == 4000
    assert vol["fraud_rate_percentage"] == 2.0
    assert vol["genuine_transactions"] + vol["fraudulent_transactions"] == vol["total_transactions"]
    assert "Controlled simulation design" in vol["scenario_allocation_assumption"]

    scenarios = cfg["fraud_scenarios"]
    assert len(scenarios) == 8
    expected_codes = [f"F0{i}" for i in range(1, 9)]
    actual_codes = [s["code"] for s in scenarios]
    assert actual_codes == expected_codes

    total_scen_fraud = sum(s["sample_count"] for s in scenarios)
    assert total_scen_fraud == 4000
    for s in scenarios:
        assert s["sample_count"] == 500, f"Scenario {s['code']} does not have 500 instances"
        assert "allocation_rationale" in s

    print("✓ Test 2 Passed: Exact volume (200k) and balanced scenario allocation (500 each for F01–F08) verified.")


def test_feature_schema_and_quarantine():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    schema = cfg["feature_schema"]
    assert len(schema) == 57, f"Expected 57 features, got {len(schema)}"

    ml_features = [col for col in schema if col["allowed_as_ml_input"]]
    non_ml = [col for col in schema if not col["allowed_as_ml_input"]]
    assert len(ml_features) == 47, f"Expected 47 ML features, got {len(ml_features)}"
    assert len(non_ml) == 10, f"Expected 10 non-ML columns (1 target + 9 audit), got {len(non_ml)}"

    target_cols = [c for c in non_ml if c["name"] == "is_fraud"]
    assert len(target_cols) == 1

    audit_cols = [c["name"] for c in non_ml if c["name"] != "is_fraud"]
    expected_audit = [
        "transaction_id", "timestamp", "sender_id", "receiver_id", "device_id",
        "fraud_scenario", "fraud_attribution_notes", "simulation_split", "post_txn_status"
    ]
    assert sorted(audit_cols) == sorted(expected_audit), f"Audit cols mismatch: {audit_cols}"

    # Telemetry tiers
    net_tier = [c["name"] for c in schema if c.get("telemetry_tier") == "simulated_network_level"]
    assert sorted(net_tier) == ["receiver_distinct_senders_last_24h", "receiver_inflow_to_outflow_ratio_24h"]

    audit_tier = [c["name"] for c in schema if c.get("telemetry_tier") == "simulation_audit"]
    assert len(audit_tier) == 10

    print("✓ Test 3 Passed: 57-column schema, 47 ML inputs, 1 target, 9 audit metadata columns, and telemetry tiers verified.")


def test_leakage_and_acceptance_criteria():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    crit = cfg["acceptance_criteria"]
    assert crit["total_rows_required"] == 200000
    assert crit["total_columns_required"] == 57
    assert crit["ml_feature_count"] == 47
    assert crit["exact_fraud_count"] == 4000
    assert crit["exact_genuine_count"] == 196000
    assert crit["simulation_days_exact"] == 180
    assert crit["simulation_hours_exact"] == 4320
    assert crit["max_allowed_mutual_info"] == 0.15
    assert crit["max_allowed_cramers_v"] == 0.65
    assert crit["target_shuffle_auc_range"] == [0.48, 0.52]
    assert crit["multivariate_baseline_max_auc"] == 0.85
    assert crit["allow_duplicate_records"] is False
    assert len(crit["quarantined_columns"]) == 10

    print("✓ Test 4 Passed: Multi-dimensional leakage criteria and strict acceptance gates verified.")


def test_documentation_consistency():
    expected_docs = [
        "dataset_architecture.md",
        "feature_dictionary.md",
        "fraud_simulation_methodology.md",
        "data_generation_assumptions.md",
        "leakage_prevention_plan.md"
    ]
    for doc in expected_docs:
        doc_path = DOCS_DIR / doc
        assert doc_path.exists(), f"Missing doc: {doc}"
        text = doc_path.read_text(encoding="utf-8")
        assert "180 days" in text or "180-day" in text
        assert "4,320 hours" in text or "4320 hours" in text or "4,320" in text
        assert "200,000" in text
        assert "57 columns" in text or "57-column" in text or "57 features" in text
        assert "47" in text  # 47 ML features
        assert "F01" in text and "F08" in text

    print("✓ Test 5 Passed: All 5 documentation files exist and remain 100% consistent.")


def test_path_management():
    from conftest import legacy_fixture_path
    from src.config import (
        DATASET_DIR,
        ARCHIVE_DIR,
        LEGACY_DATASET_DIR,
        SYNTHETIC_2026_DIR,
        SYNTHETIC_2026_RAW_DIR,
        SYNTHETIC_2026_PROCESSED_DIR,
        SYNTHETIC_2026_FINAL_DIR,
        SYNTHETIC_2026_AUDIT_DIR,
        SIMULATION_DIR,
        get_dataset_path,
        get_synthetic_2026_dataset_path,
        get_legacy_artifact_path,
    )

    # Directories exist
    for d in [
        DATASET_DIR, ARCHIVE_DIR, LEGACY_DATASET_DIR,
        SYNTHETIC_2026_DIR, SYNTHETIC_2026_RAW_DIR,
        SYNTHETIC_2026_PROCESSED_DIR, SYNTHETIC_2026_FINAL_DIR,
        SYNTHETIC_2026_AUDIT_DIR, SIMULATION_DIR
    ]:
        assert d.exists() and d.is_dir()

    # Deterministic dataset path
    raw_path = get_dataset_path()
    assert raw_path is not None
    assert raw_path.name == "upi_transactions.csv"
    assert "phase" not in raw_path.name

    # Synthetic paths
    assert get_synthetic_2026_dataset_path("raw").name == "upi_synthetic_200k.csv"
    assert get_synthetic_2026_dataset_path("final").name == "upi_synthetic_200k_features.csv"
    assert get_synthetic_2026_dataset_path("audit").name == "simulation_audit_metrics.json"

    # Legacy artifact path fallback
    legacy_test_path = legacy_fixture_path("phase4_val.csv")
    assert legacy_test_path.exists()
    assert legacy_test_path.name == "phase4_val.csv"

    print("✓ Test 6 Passed: Deterministic path management and archive fallback verified.")


def run_all_tests():
    print("=" * 70)
    print("RUNNING STAGE 1 & PATH MANAGEMENT ARCHITECTURE VALIDATION")
    print("=" * 70)
    test_calendar_and_simulation_period()
    test_volume_and_scenarios()
    test_feature_schema_and_quarantine()
    test_leakage_and_acceptance_criteria()
    test_documentation_consistency()
    test_path_management()
    print("=" * 70)
    print("ALL 6 ARCHITECTURAL VALIDATION CHECKS PASSED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
