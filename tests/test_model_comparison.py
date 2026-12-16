"""
tests/test_model_comparison.py — Cross-Model Batch Comparison & Threshold Tests
================================================================================
Verifies:
  1. Both LightGBM App-Only (93f, t*=0.16) and CatBoost Combined (95f, t*=0.95)
     receive identical transaction ordering and IDs.
  2. Feature pipelines strictly match Stage 4 feature_names_app.json and
     feature_names_combined.json without target leakage.
  3. Operating thresholds match Stage 7 champion_threshold_metadata.json.
  4. POST /api/v1/predict/batch/compare accurately computes agreement,
     disagreement, average probabilities, and optional ground-truth metrics.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.backend.core.config import PROJECT_ROOT, settings
from src.backend.core.model_loader import model_registry
from src.backend.db.dependencies import get_db
from src.backend.main import app
from src.backend.schemas.transaction import TransactionPayload
from src.backend.services.csv_feature_mapper import csv_feature_mapper
from tests.auth_test_utils import (
    TestSessionLocal,
    authenticate_test_client,
    ensure_test_schema,
)


def _override_db():
    ensure_test_schema()
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture(autouse=True)
def _db_override():
    ensure_test_schema()
    app.dependency_overrides[get_db] = _override_db
    yield
    app.dependency_overrides.clear()


def _build_100_txn_csv(include_labels: bool = False) -> bytes:
    base_genuine = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    base_fraud = base_genuine.copy()
    base_fraud.update({
        "amount": 87500.0,
        "ip_reputation_score": 0.94,
        "geo_distance_from_home_km": 185.0,
        "geo_distance_from_last_txn_km": 240.0,
        "speed_from_last_txn_kmh": 420.0,
        "amount_to_historical_avg_ratio": 25.0,
        "amount_to_historical_max_ratio": 5.83,
        "balance_utilization_ratio": 0.95,
        "txn_count_last_10m": 4.0,
        "txn_amount_sum_last_10m": 87500.0,
        "txn_count_last_1h": 5.0,
        "txn_amount_sum_last_1h": 98000.0,
        "is_device_rooted": 1,
        "is_emulator": 1,
        "device_app_version_outdated": 1,
        "is_vpn_or_proxy": 1,
        "is_unusual_location": 1,
        "is_nocturnal_transaction": 1,
        "is_new_device_for_user": 1,
        "receiver_inflow_to_outflow_ratio_24h": 14.8,
        "receiver_distinct_senders_last_24h": 28.0,
    })

    # Borderline app-suspicious transaction with benign clearing-house telemetry:
    # triggers LightGBM App-Only (t*=0.16) while CatBoost Combined (t*=0.95) stays GENUINE.
    base_borderline = base_genuine.copy()
    base_borderline.update({
        "amount": 42000.0,
        "ip_reputation_score": 0.72,
        "is_vpn_or_proxy": 1,
        "is_new_device_for_user": 1,
        "txn_count_last_10m": 3.0,
        "amount_to_historical_avg_ratio": 12.0,
        "receiver_inflow_to_outflow_ratio_24h": 1.02,
        "receiver_distinct_senders_last_24h": 2.0,
    })

    headers = list(base_genuine.keys())
    if include_labels:
        headers.append("is_fraud")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)

    for i in range(100):
        if i < 8:
            row_dict = dict(base_fraud)
            gt = 1
        elif i < 18:
            row_dict = dict(base_borderline)
            gt = 0
        else:
            row_dict = dict(base_genuine)
            gt = 0
        row_dict["transaction_id"] = f"CMP_TXN_{i + 1:04d}"
        row = [row_dict[h] for h in base_genuine.keys()]
        if include_labels:
            row.append(gt)
        writer.writerow(row)

    return buf.getvalue().encode("utf-8")


def test_thresholds_match_stage7_metadata():
    meta_path = PROJECT_ROOT / "results" / "stage7" / "metrics" / "champion_threshold_metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        stage7_meta = json.load(f)

    assert settings.AVAILABLE_MODELS["optimized_lightgbm_app"]["threshold"] == pytest.approx(
        stage7_meta["application_champion"]["selected_optimal_threshold"]
    )
    assert settings.AVAILABLE_MODELS["optimized_catboost_combined"]["threshold"] == pytest.approx(
        stage7_meta["combined_champion"]["selected_optimal_threshold"]
    )


def test_feature_alignment_93_vs_95_and_no_leakage():
    model_registry.initialize()
    csv_bytes = _build_100_txn_csv(include_labels=True)
    headers, rows, issues = csv_feature_mapper.parse_csv_bytes(csv_bytes)

    rep_app = csv_feature_mapper.inspect_and_prepare(
        headers=headers, rows=rows, model_id="optimized_lightgbm_app", structural_issues=issues
    )
    rep_comb = csv_feature_mapper.inspect_and_prepare(
        headers=headers, rows=rows, model_id="optimized_catboost_combined", structural_issues=issues
    )

    assert "is_fraud" in rep_app.ignored_columns
    assert "is_fraud" in rep_comb.ignored_columns

    X_app = csv_feature_mapper.align_records_to_model_matrix(rep_app.prepared_records, "application_only")
    X_comb = csv_feature_mapper.align_records_to_model_matrix(rep_comb.prepared_records, "combined")

    assert list(X_app.columns) == model_registry.feature_names_app
    assert len(X_app.columns) == 93
    assert list(X_comb.columns) == model_registry.feature_names_combined
    assert len(X_comb.columns) == 95
    assert "is_fraud" not in X_app.columns
    assert "is_fraud" not in X_comb.columns


def test_batch_compare_endpoint_100_rows_with_and_without_labels():
    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")

        # 1. With ground-truth labels
        csv_labeled = _build_100_txn_csv(include_labels=True)
        res = client.post(
            "/api/v1/predict/batch/compare",
            files={"file": ("compare_100_labeled.csv", csv_labeled, "text/csv")},
            data={
                "primary_model_id": "optimized_lightgbm_app",
                "secondary_model_id": "optimized_catboost_combined",
            },
        )
        assert res.status_code == 200, res.text
        data = res.json()

        assert data["total_transactions"] == 100
        assert data["has_ground_truth"] is True
        assert len(data["rows"]) == 100
        assert data["rows"][0]["transaction_id"] == "CMP_TXN_0001"
        assert data["rows"][-1]["transaction_id"] == "CMP_TXN_0100"

        assert data["primary_model"]["feature_count"] == 93
        assert data["primary_model"]["operating_threshold"] == pytest.approx(0.16)
        assert data["secondary_model"]["feature_count"] == 95
        assert data["secondary_model"]["operating_threshold"] == pytest.approx(0.95)
        assert data["agreement_count"] + data["disagreement_count"] == 100
        assert data["primary_model"]["precision"] is not None
        assert data["secondary_model"]["pr_auc"] is not None

        # 2. Without ground-truth labels (never fabricated)
        csv_unlabeled = _build_100_txn_csv(include_labels=False)
        res_un = client.post(
            "/api/v1/predict/batch/compare",
            files={"file": ("compare_100_unlabeled.csv", csv_unlabeled, "text/csv")},
            data={
                "primary_model_id": "optimized_lightgbm_app",
                "secondary_model_id": "optimized_catboost_combined",
            },
        )
        assert res_un.status_code == 200, res_un.text
        data_un = res_un.json()
        assert data_un["has_ground_truth"] is False
        assert data_un["rows"][0]["actual_label"] is None
        assert data_un["primary_model"]["precision"] is None


def test_batch_compare_rejects_missing_combined_telemetry():
    csv_bytes = _build_100_txn_csv(include_labels=False)
    # Strip the 2 network telemetry columns
    text = csv_bytes.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    drop_idx = {
        rows[0].index("receiver_inflow_to_outflow_ratio_24h"),
        rows[0].index("receiver_distinct_senders_last_24h"),
    }
    stripped_buf = io.StringIO()
    writer = csv.writer(stripped_buf)
    for r in rows[:5]:
        writer.writerow([val for idx, val in enumerate(r) if idx not in drop_idx])

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")
        res = client.post(
            "/api/v1/predict/batch/compare",
            files={"file": ("no_telemetry.csv", stripped_buf.getvalue().encode("utf-8"), "text/csv")},
            data={
                "primary_model_id": "optimized_lightgbm_app",
                "secondary_model_id": "optimized_catboost_combined",
            },
        )
        assert res.status_code == 422


def test_batch_compare_after_upload_and_variable_columns():
    """Verifies comparison works after normal batch upload and with extra columns."""
    import uuid
    prefix = f"CMPUP_{uuid.uuid4().hex[:6]}"
    csv_bytes = _build_100_txn_csv(include_labels=False)
    rows = list(csv.reader(io.StringIO(csv_bytes.decode("utf-8"))))
    tid_idx = rows[0].index("transaction_id")
    headers_extra = rows[0] + ["extra_col_1", "extra_col_2", "extra_col_3"]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers_extra)
    for idx, r in enumerate(rows[1:], start=1):
        r_copy = list(r)
        r_copy[tid_idx] = f"{prefix}_{idx:04d}"
        writer.writerow(r_copy + ["x1", "x2", "x3"])
    extra_csv = buf.getvalue().encode("utf-8")

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")
        up = client.post(
            "/api/v1/predict/batch/upload",
            files={"file": ("extra_100.csv", extra_csv, "text/csv")},
            data={"model_id": "optimized_lightgbm_app", "workspace_id": "private", "visibility": "PRIVATE"},
        )
        assert up.status_code == 200, up.text
        up_fraud = up.json()["summary"]["predicted_fraud_count"]

        cmp_res = client.post(
            "/api/v1/predict/batch/compare",
            files={"file": ("extra_100.csv", extra_csv, "text/csv")},
            data={
                "primary_model_id": "optimized_lightgbm_app",
                "secondary_model_id": "optimized_catboost_combined",
            },
        )
        assert cmp_res.status_code == 200, cmp_res.text
        body = cmp_res.json()
        assert body["total_transactions"] == 100
        assert len(body["rows"]) == 100
        assert body["rows"][0]["transaction_id"] == f"{prefix}_0001"
        assert body["primary_model"]["fraud_count"] == up_fraud
        assert body["agreement_count"] + body["disagreement_count"] == 100
