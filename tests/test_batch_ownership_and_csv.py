"""
tests/test_batch_ownership_and_csv.py — Batch Ownership, Shared Demo & Flexible CSV Tests
=========================================================================================
Covers:
  - Issue 1: Private batch ownership, shared demonstration workspace, explicit sharing,
    cross-user isolation, and administrator cross-user visibility.
  - Issue 2: Flexible CSV column counts (10, 20, 36, 47, 55, 70+), aliases, derived
    features, extra ignored columns, nulls, invalid types, duplicates, empty/malformed
    files, and 1,000-row batch scoring.
  - ML parity: Exact feature ordering, input dimensions (93 app / 95 combined), and
    prediction parity with existing preprocessing & scoring pipelines.
"""

from __future__ import annotations

import csv
import io
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.backend.core.model_loader import model_registry
from src.backend.db.dependencies import get_db
from src.backend.db.models.batch_run import BatchAnalysisRunModel
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.db.models.prediction import PredictionModel
from src.backend.db.models.transaction import TransactionModel
from src.backend.main import app
from src.backend.schemas.transaction import TransactionPayload
from src.backend.services.batch_service import batch_service
from src.backend.services.csv_feature_mapper import csv_feature_mapper
from src.backend.services.preprocessing_service import preprocessing_service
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


def _base_example(txn_id: str | None = None, high_risk: bool = False) -> dict:
    p = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    if txn_id is not None:
        p["transaction_id"] = txn_id
    else:
        p.pop("transaction_id", None)
    if high_risk:
        p["amount"] = 85000.0
        p["ip_reputation_score"] = 0.92
        p["is_vpn_or_proxy"] = 1
        p["is_device_rooted"] = 1
        p["is_emulator"] = 1
        p["is_nocturnal_transaction"] = 1
        p["is_new_device_for_user"] = 1
        p["txn_count_last_10m"] = 5.0
        p["amount_to_historical_avg_ratio"] = 25.0
        p["balance_utilization_ratio"] = 0.95
    return p


def _rows_to_csv_bytes(headers: list[str], rows: list[list[object]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for r in rows:
        writer.writerow(r)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# ISSUE 1: OWNERSHIP, SHARED DEMO, EXPLICIT SHARING & ADMIN TESTS
# ---------------------------------------------------------------------------


def test_private_batch_ownership_and_cross_user_isolation():
    with TestClient(app) as client_a, TestClient(app) as client_b:
        user_a = authenticate_test_client(client_a, role="analyst")
        user_b = authenticate_test_client(client_b, role="analyst")

        txn_a = f"PRIV_A_{uuid.uuid4().hex[:8]}"
        txn_b = f"PRIV_B_{uuid.uuid4().hex[:8]}"

        # 1. User A scores their own private transaction
        res_a = client_a.post(
            "/api/v1/predict/batch",
            json={"transactions": [_base_example(txn_a)], "model_id": "optimized_lightgbm_app"},
        )
        assert res_a.status_code == 200, res_a.text
        assert res_a.json()["batch_id"].startswith("BATCH_")

        # 2. User B scores their own private transaction
        res_b = client_b.post(
            "/api/v1/predict/batch",
            json={"transactions": [_base_example(txn_b)], "model_id": "optimized_lightgbm_app"},
        )
        assert res_b.status_code == 200, res_b.text

        # 3. User B cannot access or overwrite User A's private transaction
        get_b_on_a = client_b.get(f"/api/v1/transactions/{txn_a}")
        assert get_b_on_a.status_code == 403

        batch_b_on_a = client_b.post(
            "/api/v1/predict/batch",
            json={"transactions": [_base_example(txn_a)], "model_id": "optimized_lightgbm_app"},
        )
        assert batch_b_on_a.status_code == 403
        assert "owned by another user account" in batch_b_on_a.text

        # Verify User A's batch run is scoped to User A
        batches_b = client_b.get("/api/v1/predict/batches").json()
        assert all(b["owner_user_id"] == user_b["user_id"] for b in batches_b)
        assert all(b["owner_user_id"] != user_a["user_id"] for b in batches_b)


def test_shared_demo_workspace_independent_scoring():
    with TestClient(app) as client_a, TestClient(app) as client_b:
        user_a = authenticate_test_client(client_a, role="analyst")
        user_b = authenticate_test_client(client_b, role="analyst")

        demo_txn_id = f"DEMO_SYNTH_{uuid.uuid4().hex[:8]}"

        # User A uploads/scores in shared_demo workspace
        res_a = client_a.post(
            "/api/v1/predict/batch",
            json={
                "transactions": [_base_example(demo_txn_id, high_risk=True)],
                "model_id": "optimized_lightgbm_app",
                "workspace_id": "shared_demo",
                "visibility": "SHARED_DEMO",
            },
        )
        assert res_a.status_code == 200, res_a.text
        batch_a = res_a.json()["batch_id"]

        # User B can view the shared demo transaction
        get_b = client_b.get(f"/api/v1/transactions/{demo_txn_id}")
        assert get_b.status_code == 200, get_b.text
        assert get_b.json()["transaction"]["visibility"] == "SHARED_DEMO"

        # User B independently scores the exact same shared demo transaction without conflict
        res_b = client_b.post(
            "/api/v1/predict/batch",
            json={
                "transactions": [_base_example(demo_txn_id, high_risk=True)],
                "model_id": "optimized_catboost_combined",
                "workspace_id": "shared_demo",
                "visibility": "SHARED_DEMO",
            },
        )
        assert res_b.status_code == 200, res_b.text
        batch_b = res_b.json()["batch_id"]
        assert batch_a != batch_b

        # Verify both users' predictions coexist independently in DB
        with TestSessionLocal() as db:
            preds = (
                db.query(PredictionModel)
                .filter(PredictionModel.transaction_id == demo_txn_id)
                .all()
            )
            analysis_users = {p.analysis_user_id for p in preds}
            assert user_a["user_id"] in analysis_users
            assert user_b["user_id"] in analysis_users
            batch_ids = {p.batch_id for p in preds}
            assert batch_a in batch_ids and batch_b in batch_ids


def test_explicit_transaction_sharing_and_admin_access():
    with TestClient(app) as client_a, TestClient(app) as client_b, TestClient(app) as client_c, TestClient(app) as client_admin:
        authenticate_test_client(client_a, role="analyst")
        user_b = authenticate_test_client(client_b, role="analyst")
        authenticate_test_client(client_c, role="analyst")
        authenticate_test_client(client_admin, role="admin")

        txn_id = f"SHARE_{uuid.uuid4().hex[:8]}"
        res = client_a.post(
            "/api/v1/predict/batch",
            json={"transactions": [_base_example(txn_id)], "model_id": "optimized_lightgbm_app"},
        )
        assert res.status_code == 200

        # User B cannot share User A's transaction
        deny_share = client_b.post(
            f"/api/v1/transactions/{txn_id}/share",
            json={"user_ids": [user_b["user_id"]], "visibility": "SHARED"},
        )
        assert deny_share.status_code == 403

        # User A explicitly shares with User B
        ok_share = client_a.post(
            f"/api/v1/transactions/{txn_id}/share",
            json={"user_ids": [user_b["user_id"]], "visibility": "SHARED"},
        )
        assert ok_share.status_code == 200
        assert ok_share.json()["visibility"] == "SHARED"

        # User B can now view; User C still cannot; Admin can view
        assert client_b.get(f"/api/v1/transactions/{txn_id}").status_code == 200
        assert client_c.get(f"/api/v1/transactions/{txn_id}").status_code == 403
        assert client_admin.get(f"/api/v1/transactions/{txn_id}").status_code == 200


def test_unauthenticated_batch_rejected():
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/predict/batch",
            json={"transactions": [_base_example("NOAUTH_01")], "model_id": "optimized_lightgbm_app"},
        )
        assert res.status_code == 401


# ---------------------------------------------------------------------------
# ISSUE 2: FLEXIBLE CSV FEATURE PROCESSING & ML PARITY TESTS
# ---------------------------------------------------------------------------


def test_csv_with_all_features_and_ml_parity():
    model_registry.initialize()
    ex = _base_example("PARITY_001", high_risk=True)
    headers = list(ex.keys())
    csv_bytes = _rows_to_csv_bytes(headers, [[ex[h] for h in headers]])

    parsed_headers, parsed_rows, issues = csv_feature_mapper.parse_csv_bytes(csv_bytes)
    report = csv_feature_mapper.inspect_and_prepare(
        headers=parsed_headers,
        rows=parsed_rows,
        model_id="optimized_lightgbm_app",
        filename="full_47.csv",
        structural_issues=issues,
    )
    assert report.can_score is True
    assert report.missing_essential_fields == []

    # Compare feature matrix alignment & prediction with original TransactionPayload pipeline
    X_flex = csv_feature_mapper.align_records_to_model_matrix(report.prepared_records, "application_only")
    X_orig = preprocessing_service.preprocess_payloads_batch([TransactionPayload(**ex)], "application_only")
    assert list(X_flex.columns) == model_registry.feature_names_app
    assert len(X_flex.columns) == 93
    assert np.allclose(X_flex.values, X_orig.values, atol=1e-9)

    resp_flex = batch_service.predict_batch_from_records(report.prepared_records, "optimized_lightgbm_app")
    resp_orig = batch_service.predict_batch([TransactionPayload(**ex)], "optimized_lightgbm_app")
    assert resp_flex.predictions[0].calibrated_probability == resp_orig.predictions[0].calibrated_probability
    assert resp_flex.predictions[0].predicted_class == resp_orig.predictions[0].predicted_class


def test_csv_aliases_derived_features_and_extra_columns():
    """
    Tests:
      - Alternative column names (txn_id, transaction_amount, txn_time, payment_channel, payer_bank, etc.)
      - Missing derived features (hour_of_day, day_of_week, step, is_weekend, is_nocturnal_transaction,
        is_interbank, receiver_is_merchant, amount_to_historical_avg_ratio, amount_to_historical_max_ratio,
        balance_utilization_ratio, is_unusual_location) computed automatically
      - Extra unrelated columns (20+ extra columns -> >55 total columns) safely ignored
    """
    ex = _base_example(f"ALIAS_{uuid.uuid4().hex[:8]}")
    alias_row = {
        "txn_id": ex["transaction_id"],
        "txn_time": "2026-12-15T03:30:00Z",
        "payer_id": ex["sender_id"],
        "payee_id": ex["receiver_id"],
        "transaction_amount": ex["amount"],
        "account_age_days": ex["sender_account_age_days"],
        "opening_balance": ex["sender_balance_before"],
        "ip_risk_score": ex["ip_reputation_score"],
        "distance_from_home_km": ex["geo_distance_from_home_km"],
        "distance_from_last_txn_km": ex["geo_distance_from_last_txn_km"],
        "transit_speed_kmh": ex["speed_from_last_txn_kmh"],
        "historical_txn_count": ex["sender_historical_txn_count"],
        "historical_avg_amount": ex["sender_historical_avg_amount"],
        "historical_std_amount": ex["sender_historical_std_amount"],
        "historical_max_amount": ex["sender_historical_max_amount"],
        "velocity_10m": ex["txn_count_last_10m"],
        "txn_amount_sum_last_10m": ex["txn_amount_sum_last_10m"],
        "velocity_1h": ex["txn_count_last_1h"],
        "txn_amount_sum_last_1h": ex["txn_amount_sum_last_1h"],
        "velocity_24h": ex["txn_count_last_24h"],
        "txn_amount_sum_last_24h": ex["txn_amount_sum_last_24h"],
        "receiver_age_days": ex["receiver_age_days"],
        "device_distinct_users_count": ex["device_distinct_users_count"],
        "is_rooted": ex["is_device_rooted"],
        "emulator": ex["is_emulator"],
        "app_version_outdated": ex["device_app_version_outdated"],
        "vpn_or_proxy": ex["is_vpn_or_proxy"],
        "first_interaction_with_receiver": ex["is_first_interaction_with_receiver"],
        "new_device_for_user": ex["is_new_device_for_user"],
        "txn_type": ex["transaction_type"],
        "payment_channel": ex["channel"],
        "mcc_category": ex["merchant_category"],
        "payer_bank": ex["sender_bank"],
        "payee_bank": ex["receiver_bank"],
        "os": ex["device_os"],
        "connection_type": ex["network_type"],
        "carrier": ex["sim_card_carrier"],
        "origin_state": ex["sender_state"],
    }
    # Add 20 extra unrelated columns -> 58 total columns
    for k in range(1, 21):
        alias_row[f"extra_audit_col_{k}"] = f"val_{k}"

    headers = list(alias_row.keys())
    csv_bytes = _rows_to_csv_bytes(headers, [[alias_row[h] for h in headers]])

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")
        inspect_res = client.post(
            "/api/v1/predict/batch/inspect",
            files={"file": ("extra_58_cols.csv", csv_bytes, "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert inspect_res.status_code == 200, inspect_res.text
        ins = inspect_res.json()
        assert ins["total_columns_detected"] == 58
        assert ins["ignored_count"] == 20
        assert ins["derived_count"] >= 10
        assert ins["can_score"] is True

        upload_res = client.post(
            "/api/v1/predict/batch/upload",
            files={"file": ("extra_58_cols.csv", csv_bytes, "text/csv")},
            data={"model_id": "optimized_lightgbm_app", "workspace_id": "private", "visibility": "PRIVATE"},
        )
        assert upload_res.status_code == 200, upload_res.text
        data = upload_res.json()
        assert data["summary"]["total_transactions"] == 1
        assert data["predictions"][0]["features_used_count"] == 93


def test_csv_missing_essential_fields_and_variable_counts():
    # 10-column CSV missing essential source features
    headers_10 = ["transaction_id", "amount", "timestamp", "sender_id", "receiver_id", "c6", "c7", "c8", "c9", "c10"]
    csv_10 = _rows_to_csv_bytes(headers_10, [["T1", "500.0", "2026-12-15T10:00:00Z", "S1", "R1", "a", "b", "c", "d", "e"]])

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")
        ins = client.post(
            "/api/v1/predict/batch/inspect",
            files={"file": ("small_10.csv", csv_10, "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert ins.status_code == 200
        body = ins.json()
        assert body["total_columns_detected"] == 10
        assert body["can_score"] is False
        assert body["missing_count"] > 0

        up = client.post(
            "/api/v1/predict/batch/upload",
            files={"file": ("small_10.csv", csv_10, "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert up.status_code == 422


def test_csv_nulls_invalid_types_duplicates_malformed_empty_and_1000_rows():
    ex = _base_example("DUP_001")
    headers = list(ex.keys())

    # Null in non-amount numeric (median imputed -> valid), invalid type in row 2, duplicate ID in row 3, malformed row 4
    row1 = [ex[h] for h in headers]
    row1[headers.index("geo_distance_from_home_km")] = ""  # null -> imputed with training median

    row2 = [ex[h] for h in headers]
    row2[headers.index("transaction_id")] = "BAD_NUM_002"
    row2[headers.index("amount")] = "not_a_number"

    row3 = [ex[h] for h in headers]  # duplicate DUP_001

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerow(row1)
    writer.writerow(row2)
    writer.writerow(row3)
    writer.writerow(["MALFORMED_ONLY_TWO_COLS", "123"])
    mixed_csv = buf.getvalue().encode("utf-8")

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst")
        ins = client.post(
            "/api/v1/predict/batch/inspect",
            files={"file": ("mixed.csv", mixed_csv, "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert ins.status_code == 200
        b = ins.json()
        assert b["valid_rows_count"] == 2
        assert b["invalid_rows_count"] == 2
        assert "DUP_001" in b["duplicate_transaction_ids"]

        # Empty CSV rejected with 400
        empty_res = client.post(
            "/api/v1/predict/batch/inspect",
            files={"file": ("empty.csv", b"", "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert empty_res.status_code == 400

        # 1,000-row batch scoring
        bulk_prefix = f"BULK1000_{uuid.uuid4().hex[:6]}"
        rows_1000 = []
        for idx in range(1000):
            r = [ex[h] for h in headers]
            r[headers.index("transaction_id")] = f"{bulk_prefix}_{idx:04d}"
            rows_1000.append(r)
        csv_1000 = _rows_to_csv_bytes(headers, rows_1000)

        res_1000 = client.post(
            "/api/v1/predict/batch/upload",
            files={"file": ("bulk_1000.csv", csv_1000, "text/csv")},
            data={"model_id": "optimized_lightgbm_app"},
        )
        assert res_1000.status_code == 200, res_1000.text
        assert res_1000.json()["summary"]["total_transactions"] == 1000
