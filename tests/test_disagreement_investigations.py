"""
tests/test_disagreement_investigations.py — Model Disagreement Investigation Tests
==================================================================================
Covers:
  - Disagreement generation from POST /api/v1/predict/batch/compare
  - Classification of LIGHTGBM_ONLY_FRAUD, CATBOOST_ONLY_FRAUD, BOTH_FRAUD & priority
  - Duplicate prevention on (batch_id, transaction_id, owner_user_id)
  - Analyst status updates, priority updates, notes persistence & audit history
  - Dual-model TreeSHAP explainability & missing snapshot unavailable state
  - Ground-truth separation from model predictions
  - Private workspace isolation, shared demo visibility & RBAC enforcement
"""

from __future__ import annotations

import csv
import io
import uuid

import pytest
from fastapi.testclient import TestClient

from src.backend.db.dependencies import get_db
from src.backend.db.models.disagreement_investigation import ModelDisagreementInvestigationModel
from src.backend.main import app
from src.backend.schemas.prediction import (
    BatchComparisonResponse,
    BatchComparisonRow,
    ModelComparisonSummary,
)
from src.backend.schemas.transaction import TransactionPayload
from src.backend.services.disagreement_service import disagreement_service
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


def _sample_csv(prefix: str, count: int = 10, include_labels: bool = False) -> bytes:
    base_gen = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    base_fraud = base_gen.copy()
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

    headers = list(base_gen.keys())
    if include_labels:
        headers.append("is_fraud")

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for i in range(count):
        row_d = dict(base_fraud if i < 2 else base_gen)
        row_d["transaction_id"] = f"{prefix}_{i + 1:04d}"
        row = [row_d[h] for h in base_gen.keys()]
        if include_labels:
            row.append(1 if i < 2 else 0)
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


def test_disagreement_classification_priority_and_duplicate_prevention():
    assert disagreement_service.classify_priority(0.95, "FRAUD", 0.16, 0.99, "FRAUD", 0.95) == "CRITICAL"
    assert disagreement_service.classify_priority(0.85, "FRAUD", 0.16, 0.10, "GENUINE", 0.95) == "HIGH"
    assert disagreement_service.classify_priority(0.55, "FRAUD", 0.16, 0.10, "GENUINE", 0.95) == "MEDIUM"
    assert disagreement_service.classify_priority(0.20, "FRAUD", 0.16, 0.10, "GENUINE", 0.95) == "LOW"

    with TestClient(app) as client:
        user = authenticate_test_client(client, role="analyst")
        batch_id = f"CMP_DUP_{uuid.uuid4().hex[:8]}"
        ex = TransactionPayload.model_config["json_schema_extra"]["example"].copy()

        comp = BatchComparisonResponse(
            batch_id=batch_id,
            filename="synthetic_cmp.csv",
            total_transactions=4,
            has_ground_truth=False,
            primary_model=ModelComparisonSummary(
                model_id="optimized_lightgbm_app",
                model_name="LightGBM",
                feature_group="application_only",
                feature_count=93,
                operating_threshold=0.16,
                fraud_count=2,
                genuine_count=2,
                average_probability=0.45,
                high_or_critical_risk_count=2,
                latency_ms=10.0,
            ),
            secondary_model=ModelComparisonSummary(
                model_id="optimized_catboost_combined",
                model_name="CatBoost",
                feature_group="combined",
                feature_count=95,
                operating_threshold=0.95,
                fraud_count=2,
                genuine_count=2,
                average_probability=0.50,
                high_or_critical_risk_count=2,
                latency_ms=10.0,
            ),
            agreement_count=2,
            agreement_pct=50.0,
            disagreement_count=2,
            disagreement_pct=50.0,
            primary_only_fraud_count=1,
            secondary_only_fraud_count=1,
            rows=[
                BatchComparisonRow(
                    transaction_id="D_LGB_ONLY",
                    actual_label=None,
                    primary_probability=0.82,
                    primary_prediction="FRAUD",
                    primary_risk_level="CRITICAL",
                    secondary_probability=0.12,
                    secondary_prediction="GENUINE",
                    secondary_risk_level="MEDIUM",
                    disagreement=True,
                ),
                BatchComparisonRow(
                    transaction_id="D_CB_ONLY",
                    actual_label=None,
                    primary_probability=0.10,
                    primary_prediction="GENUINE",
                    primary_risk_level="MEDIUM",
                    secondary_probability=0.97,
                    secondary_prediction="FRAUD",
                    secondary_risk_level="CRITICAL",
                    disagreement=True,
                ),
                BatchComparisonRow(
                    transaction_id="D_BOTH_FRAUD",
                    actual_label=None,
                    primary_probability=0.96,
                    primary_prediction="FRAUD",
                    primary_risk_level="CRITICAL",
                    secondary_probability=0.99,
                    secondary_prediction="FRAUD",
                    secondary_risk_level="CRITICAL",
                    disagreement=False,
                ),
                BatchComparisonRow(
                    transaction_id="D_BOTH_GEN",
                    actual_label=None,
                    primary_probability=0.01,
                    primary_prediction="GENUINE",
                    primary_risk_level="LOW",
                    secondary_probability=0.01,
                    secondary_prediction="GENUINE",
                    secondary_risk_level="LOW",
                    disagreement=False,
                ),
            ],
            disclaimer="Academic research disclaimer",
        )

        with TestSessionLocal() as db:
            c1 = disagreement_service.create_investigations_from_comparison(
                db=db,
                comparison=comp,
                prepared_records_combined=[ex, ex, ex, ex],
                owner_user_id=user["user_id"],
                actor_username=user["username"],
                batch_id=batch_id,
            )
            assert c1 == 3  # 2 disagreements + 1 BOTH_FRAUD; BOTH_GENUINE excluded from queue
            assert comp.both_genuine_count == 1

            # Calling again for same (batch_id, transaction_id, owner_user_id) creates 0 duplicates
            c2 = disagreement_service.create_investigations_from_comparison(
                db=db,
                comparison=comp,
                prepared_records_combined=[ex, ex, ex, ex],
                owner_user_id=user["user_id"],
                actor_username=user["username"],
                batch_id=batch_id,
            )
            assert c2 == 0


def test_disagreement_end_to_end_review_explainability_isolation_and_rbac():
    with TestClient(app) as client_a, TestClient(app) as client_b, TestClient(app) as client_v, TestClient(app) as client_admin:
        authenticate_test_client(client_a, role="analyst")
        authenticate_test_client(client_b, role="analyst")
        authenticate_test_client(client_v, role="viewer")
        authenticate_test_client(client_admin, role="admin")

        prefix = f"DINV_{uuid.uuid4().hex[:6]}"
        csv_bytes = _sample_csv(prefix, count=6, include_labels=False)

        cmp_res = client_a.post(
            "/api/v1/predict/batch/compare",
            files={"file": ("cmp_dinv.csv", csv_bytes, "text/csv")},
            data={
                "primary_model_id": "optimized_lightgbm_app",
                "secondary_model_id": "optimized_catboost_combined",
                "workspace_id": "private",
                "visibility": "PRIVATE",
            },
        )
        assert cmp_res.status_code == 200, cmp_res.text
        batch_id = cmp_res.json()["batch_id"]
        assert batch_id is not None

        # List investigations for User A
        list_a = client_a.get("/api/v1/disagreements", params={"batch_id": batch_id})
        assert list_a.status_code == 200
        body_a = list_a.json()
        assert body_a["total"] >= 1
        inv_id = body_a["items"][0]["investigation_id"]
        # Ground truth must remain None when not provided in CSV
        assert body_a["items"][0]["ground_truth_label"] is None

        # Detail & Explainability
        det_a = client_a.get(f"/api/v1/disagreements/{inv_id}")
        assert det_a.status_code == 200
        assert len(det_a.json()["history"]) == 1

        exp_a = client_a.get(f"/api/v1/disagreements/{inv_id}/explain")
        assert exp_a.status_code == 200
        exp_data = exp_a.json()
        assert exp_data["lightgbm_explanation"]["available"] is True
        assert exp_data["catboost_explanation"]["available"] is True
        assert len(exp_data["feature_importance_comparison"]) > 0

        # Analyst status update + note + history
        upd = client_a.patch(
            f"/api/v1/disagreements/{inv_id}",
            json={
                "review_status": "CONFIRMED_FRAUD",
                "investigation_priority": "CRITICAL",
                "analyst_notes": "Verified anomalous velocity and device.",
            },
        )
        assert upd.status_code == 200
        assert upd.json()["investigation"]["review_status"] == "CONFIRMED_FRAUD"
        assert upd.json()["investigation"]["investigation_priority"] == "CRITICAL"

        note_res = client_a.post(
            f"/api/v1/disagreements/{inv_id}/notes",
            json={"note": "Escalated to fraud ops."},
        )
        assert note_res.status_code == 200
        hist_res = client_a.get(f"/api/v1/disagreements/{inv_id}/history")
        assert hist_res.status_code == 200
        assert len(hist_res.json()) == 3  # CREATED + STATUS_UPDATED + NOTE_ADDED

        # Private workspace isolation: User B and Viewer cannot access User A's private investigation
        assert client_b.get(f"/api/v1/disagreements/{inv_id}").status_code == 403
        assert client_v.patch(
            f"/api/v1/disagreements/{inv_id}",
            json={"review_status": "FALSE_POSITIVE"},
        ).status_code == 403

        # Admin can inspect across users
        assert client_admin.get(f"/api/v1/disagreements/{inv_id}").status_code == 200


def test_missing_snapshot_returns_unavailable_explainability():
    with TestClient(app) as client:
        user = authenticate_test_client(client, role="analyst")
        inv_id = f"DINV_NOSNAP_{uuid.uuid4().hex[:8]}"
        with TestSessionLocal() as db:
            db.add(
                ModelDisagreementInvestigationModel(
                    investigation_id=inv_id,
                    transaction_id="TXN_NO_SNAP",
                    batch_id="CMP_NO_SNAP",
                    owner_user_id=user["user_id"],
                    workspace_id="private",
                    visibility="PRIVATE",
                    lightgbm_probability=0.5,
                    lightgbm_prediction="FRAUD",
                    lightgbm_threshold=0.16,
                    catboost_probability=0.1,
                    catboost_prediction="GENUINE",
                    catboost_threshold=0.95,
                    probability_delta=0.4,
                    disagreement_category="LIGHTGBM_ONLY_FRAUD",
                    investigation_priority="MEDIUM",
                    review_status="PENDING",
                    transaction_snapshot_json=None,
                )
            )
            db.commit()

        exp = client.get(f"/api/v1/disagreements/{inv_id}/explain")
        assert exp.status_code == 200
        data = exp.json()
        assert data["lightgbm_explanation"]["available"] is False
        assert data["catboost_explanation"]["available"] is False
        assert "unavailable" in data["evidence_note"].lower()
