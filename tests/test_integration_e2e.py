"""
tests/test_integration_e2e.py — Full System Integration and End-to-End Validation Suite
========================================================================================
Validates the complete end-to-end integration loop for Stage 13:
Client Request -> FastAPI Microservice -> Preprocessing -> Model Inference ->
Platt Calibration -> PostgreSQL Persistence -> SHAP Explainability -> Client Response.

Uses the isolated PostgreSQL test database (upi_fraud_detection_test).
Strictly preserves Stage 6 models, Stage 7 thresholds, and production data.
"""

import uuid
import pytest
import numpy as np
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.core.config import settings
from src.backend.db.database import get_engine
from src.backend.db.dependencies import get_db
from src.backend.db.models import Base
from src.backend.db.seed import seed_model_registry


from src.backend.core.model_loader import model_registry
from tests.auth_test_utils import authenticate_test_client


# -----------------------------------------------------------------------------
# Test Database Engine & Session Setup
# -----------------------------------------------------------------------------
test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


def override_get_db():
    """Dependency override providing an isolated test database session."""
    db = TestSessionLocal()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def setup_test_db():
    """Ensures test database tables, seeded metadata, and authenticated session exist."""
    app.dependency_overrides[get_db] = override_get_db
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as session:
        seed_model_registry(session)
    model_registry.initialize()
    authenticate_test_client(client)
    yield
    app.dependency_overrides.clear()


# -----------------------------------------------------------------------------
# Base Test Payloads
# -----------------------------------------------------------------------------
def get_valid_app_payload(tx_id: str = None) -> dict:
    """Returns a valid individual transaction payload for Application-only models."""
    return {
        "transaction_id": tx_id or f"TXN_E2E_{uuid.uuid4().hex[:8].upper()}",
        "timestamp": "2026-11-15T14:30:00Z",
        "sender_id": "SENDER_E2E_01",
        "receiver_id": "REC_E2E_01",
        "device_id": "DEV_E2E_01",
        "step": 1515,
        "hour_of_day": 14,
        "day_of_week": 2,
        "amount": 1250.0,
        "sender_account_age_days": 720.0,
        "sender_balance_before": 25000.0,
        "ip_reputation_score": 0.05,
        "geo_distance_from_home_km": 2.1,
        "geo_distance_from_last_txn_km": 1.2,
        "speed_from_last_txn_kmh": 0.5,
        "sender_historical_txn_count": 95.0,
        "sender_historical_avg_amount": 520.0,
        "sender_historical_std_amount": 180.0,
        "sender_historical_max_amount": 3500.0,
        "amount_to_historical_avg_ratio": 2.40,
        "amount_to_historical_max_ratio": 0.357,
        "balance_utilization_ratio": 0.05,
        "txn_count_last_10m": 0.0,
        "txn_amount_sum_last_10m": 0.0,
        "txn_count_last_1h": 1.0,
        "txn_amount_sum_last_1h": 1250.0,
        "txn_count_last_24h": 3.0,
        "txn_amount_sum_last_24h": 2400.0,
        "receiver_age_days": 480.0,
        "device_distinct_users_count": 1.0,
        "is_weekend": 0,
        "receiver_is_merchant": 1,
        "is_interbank": 0,
        "is_device_rooted": 0,
        "is_emulator": 0,
        "device_app_version_outdated": 0,
        "is_vpn_or_proxy": 0,
        "is_unusual_location": 0,
        "is_first_interaction_with_receiver": 0,
        "is_nocturnal_transaction": 0,
        "is_new_device_for_user": 0,
        "transaction_type": "PAYMENT",
        "channel": "QR_CODE",
        "merchant_category": "GROCERY",
        "sender_bank": "HDFC",
        "receiver_bank": "HDFC",
        "device_os": "ANDROID",
        "network_type": "4G",
        "sim_card_carrier": "AIRTEL",
        "sender_state": "MAHARASHTRA",
    }


def get_high_risk_payload(tx_id: str = None) -> dict:
    """Returns a synthetic high-risk account takeover transaction."""
    payload = get_valid_app_payload(tx_id or f"TXN_FRAUD_{uuid.uuid4().hex[:8].upper()}")
    payload.update({
        "hour_of_day": 3,
        "amount": 88000.0,
        "sender_balance_before": 90000.0,
        "ip_reputation_score": 0.95,
        "geo_distance_from_home_km": 950.0,
        "speed_from_last_txn_kmh": 650.0,
        "amount_to_historical_avg_ratio": 35.0,
        "amount_to_historical_max_ratio": 12.0,
        "balance_utilization_ratio": 0.98,
        "txn_count_last_10m": 4.0,
        "txn_amount_sum_last_10m": 88000.0,
        "is_interbank": 1,
        "is_device_rooted": 1,
        "is_emulator": 1,
        "device_app_version_outdated": 1,
        "is_vpn_or_proxy": 1,
        "is_unusual_location": 1,
        "is_first_interaction_with_receiver": 1,
        "is_nocturnal_transaction": 1,
        "is_new_device_for_user": 1,
        "transaction_type": "TRANSFER",
        "channel": "APP_PAY",
        "merchant_category": "P2P_TRANSFER",
        "sender_bank": "SBI",
        "receiver_bank": "CANARA",
        "receiver_inflow_to_outflow_ratio_24h": 14.5,
        "receiver_distinct_senders_last_24h": 26.0,
    })
    return payload


# -----------------------------------------------------------------------------
# Phase 13.2 / 13.3: System Health & Model Registry Contract Tests
# -----------------------------------------------------------------------------
def test_e2e_system_health():
    """Verifies GET /api/v1/health end-to-end against test database."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert data["database_connected"] is True
    assert data["models_loaded"] >= 6
    assert "optimized_lightgbm_app" in data["loaded_model_ids"]
    assert "optimized_catboost_combined" in data["loaded_model_ids"]


def test_e2e_model_registry_catalog():
    """Verifies GET /api/v1/models contract and champion thresholds."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["total_models_available"] >= 6
    assert data["default_model"] == "optimized_lightgbm_app"

    models_map = {m["model_id"]: m for m in data["models"]}
    # Check LightGBM Application Champion
    lgb_app = models_map["optimized_lightgbm_app"]
    assert lgb_app["feature_count"] == 93
    assert lgb_app["operating_threshold"] == 0.1600
    assert lgb_app["requires_network_telemetry"] is False

    # Check CatBoost Combined Champion
    cat_comb = models_map["optimized_catboost_combined"]
    assert cat_comb["feature_count"] == 95
    assert cat_comb["operating_threshold"] == 0.9500
    assert cat_comb["requires_network_telemetry"] is True


# -----------------------------------------------------------------------------
# Phase 13.3: Individual Prediction Workflow
# -----------------------------------------------------------------------------
def test_e2e_individual_prediction_lightgbm_app():
    """
    Tests complete individual prediction workflow for LightGBM App:
    Inference -> Platt Calibration -> Threshold Comparison -> DB Persistence -> Retrieval.
    """
    tx_id = f"TXN_APP_{uuid.uuid4().hex[:8].upper()}"
    payload = get_valid_app_payload(tx_id)

    # 1. Execute Prediction
    response = client.post("/api/v1/predict", json={
        "transaction": payload,
        "model_id": "optimized_lightgbm_app"
    })
    assert response.status_code == 200
    res = response.json()

    assert res["transaction_id"] == tx_id
    assert res["model_id"] == "optimized_lightgbm_app"
    assert res["features_used_count"] == 93
    assert 0.0 <= res["calibrated_probability"] <= 1.0
    assert res["operating_threshold"] == 0.1600
    assert res["predicted_label"] in ["FRAUD", "GENUINE"]
    assert res["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert res["inference_time_ms"] > 0

    # 2. Verify Transaction Record in Database via API
    tx_resp = client.get(f"/api/v1/transactions/{tx_id}")
    assert tx_resp.status_code == 200
    tx_data = tx_resp.json()
    assert tx_data["transaction"]["transaction_id"] == tx_id
    assert len(tx_data["predictions"]) >= 1

    # 3. Verify Prediction Record in Prediction History
    pred_id = tx_data["predictions"][0]["id"]
    pred_resp = client.get(f"/api/v1/predictions/{pred_id}")
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["transaction_id"] == tx_id
    assert np.isclose(pred_data["calibrated_probability"], res["calibrated_probability"], atol=1e-4)


def test_e2e_individual_prediction_catboost_combined():
    """Tests individual prediction for Combined CatBoost with full telemetry."""
    tx_id = f"TXN_COMB_{uuid.uuid4().hex[:8].upper()}"
    payload = get_high_risk_payload(tx_id)

    response = client.post("/api/v1/predict", json={
        "transaction": payload,
        "model_id": "optimized_catboost_combined"
    })
    assert response.status_code == 200
    res = response.json()

    assert res["transaction_id"] == tx_id
    assert res["model_id"] == "optimized_catboost_combined"
    assert res["features_used_count"] == 95
    assert res["operating_threshold"] == 0.9500
    assert 0.0 <= res["calibrated_probability"] <= 1.0


def test_e2e_combined_model_telemetry_rejection():
    """
    Verifies that calling Combined model without required clearing-house telemetry
    explicitly returns HTTP 422 with validation error details.
    """
    tx_id = f"TXN_NO_TELEM_{uuid.uuid4().hex[:8].upper()}"
    payload = get_valid_app_payload(tx_id)
    # Explicitly clear central network telemetry
    payload["receiver_inflow_to_outflow_ratio_24h"] = None
    payload["receiver_distinct_senders_last_24h"] = None

    response = client.post("/api/v1/predict", json={
        "transaction": payload,
        "model_id": "optimized_catboost_combined"
    })
    assert response.status_code == 422
    err_json = response.json()
    err_msg = err_json.get("error", {}).get("message") or err_json.get("detail", "")
    assert "Combined clearing house models require central network telemetry" in err_msg


# -----------------------------------------------------------------------------
# Phase 13.4: Batch Prediction Workflow
# -----------------------------------------------------------------------------
def test_e2e_batch_prediction_workflow():
    """
    Tests batch prediction workflow:
    Multiple transactions -> Vectorized inference -> Summary calculations -> DB persistence.
    """
    tx_list = [
        get_valid_app_payload(f"TXN_BATCH_1_{uuid.uuid4().hex[:6]}"),
        get_valid_app_payload(f"TXN_BATCH_2_{uuid.uuid4().hex[:6]}"),
        get_high_risk_payload(f"TXN_BATCH_3_{uuid.uuid4().hex[:6]}")
    ]

    response = client.post("/api/v1/predict/batch", json={
        "transactions": tx_list,
        "model_id": "optimized_lightgbm_app"
    })
    assert response.status_code == 200
    data = response.json()

    assert data["model_id"] == "optimized_lightgbm_app"
    summary = data["summary"]
    assert summary["total_transactions"] == 3
    assert summary["predicted_fraud_count"] + summary["predicted_genuine_count"] == 3
    assert 0.0 <= summary["fraud_prevalence_pct"] <= 100.0
    assert 0.0 <= summary["average_calibrated_probability"] <= 1.0
    assert len(data["predictions"]) == 3
    assert data["total_batch_latency_ms"] > 0


def test_e2e_batch_prediction_validation_limits():
    """Tests batch size boundary validation."""
    # 1. Empty list
    resp_empty = client.post("/api/v1/predict/batch", json={
        "transactions": [],
        "model_id": "optimized_lightgbm_app"
    })
    assert resp_empty.status_code == 422

    # 2. Oversized batch (> 1000)
    tx_single = get_valid_app_payload()
    resp_over = client.post("/api/v1/predict/batch", json={
        "transactions": [tx_single] * 1001,
        "model_id": "optimized_lightgbm_app"
    })
    assert resp_over.status_code == 422


# -----------------------------------------------------------------------------
# Phase 13.5: Fraud Alert Workflow & Triage Lifecycle
# -----------------------------------------------------------------------------
def test_e2e_fraud_alert_lifecycle():
    """
    Tests complete fraud alert triage workflow:
    High-risk prediction -> Alert generation -> Alert listing ->
    Status transition: OPEN -> UNDER_REVIEW -> RESOLVED.
    """
    tx_id = f"TXN_ALERT_ATO_{uuid.uuid4().hex[:8].upper()}"
    payload = get_high_risk_payload(tx_id)

    # 1. Submit high-risk prediction
    pred_resp = client.post("/api/v1/predict", json={
        "transaction": payload,
        "model_id": "optimized_lightgbm_app"
    })
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["risk_level"] in ["HIGH", "CRITICAL"]

    # 2. Query alerts for this transaction
    alerts_resp = client.get(f"/api/v1/alerts?limit=10")
    assert alerts_resp.status_code == 200
    alerts_data = alerts_resp.json()
    assert alerts_data["total"] >= 1

    matched_alert = next((a for a in alerts_data["alerts"] if a["transaction_id"] == tx_id), None)
    assert matched_alert is not None
    alert_id = matched_alert["id"]
    assert matched_alert["alert_status"] == "OPEN"
    assert matched_alert["alert_level"] in ["HIGH", "CRITICAL"]

    # 3. Transition to UNDER_REVIEW
    patch_review = client.patch(f"/api/v1/alerts/{alert_id}", json={
        "alert_status": "UNDER_REVIEW",
        "notes": "Analyst assigned: verifying customer location and device fingerprint."
    })
    assert patch_review.status_code == 200
    assert patch_review.json()["alert_status"] == "UNDER_REVIEW"

    # 4. Transition to RESOLVED
    patch_resolve = client.patch(f"/api/v1/alerts/{alert_id}", json={
        "alert_status": "RESOLVED",
        "notes": "Confirmed unauthorized nocturnal ATO attempt. Account locked in test sandbox."
    })
    assert patch_resolve.status_code == 200
    assert patch_resolve.json()["alert_status"] == "RESOLVED"

    # 5. Invalid transition rejection
    patch_invalid = client.patch(f"/api/v1/alerts/{alert_id}", json={
        "alert_status": "UNKNOWN_STATUS",
        "notes": "Invalid test."
    })
    assert patch_invalid.status_code in [400, 422]


# -----------------------------------------------------------------------------
# Phase 13.6: Explainable AI (TreeSHAP) Workflow
# -----------------------------------------------------------------------------
def test_e2e_shap_local_explainability_and_additivity():
    """
    Tests local TreeSHAP explanation endpoint:
    Decomposition into base value phi_0, raw margin f(x), and feature attributions.
    Verifies strict mathematical efficiency: f(x) = phi_0 + sum(phi_j).
    """
    tx_id = f"TXN_SHAP_{uuid.uuid4().hex[:8].upper()}"
    payload = get_high_risk_payload(tx_id)

    response = client.post("/api/v1/explain", json={
        "transaction": payload,
        "model_id": "optimized_lightgbm_app",
        "top_n": 5
    })
    assert response.status_code == 200
    data = response.json()

    assert data["model_id"] == "optimized_lightgbm_app"
    assert data["feature_count"] == 93
    base_value = data["base_value"]
    raw_margin = data["raw_margin_score"]
    all_shaps = data["all_feature_attributions"]

    # Additivity Verification in Raw Margin Space: f(x) = phi_0 + sum(phi_j)
    reconstructed_margin = base_value + sum(all_shaps.values())
    assert np.isclose(raw_margin, reconstructed_margin, atol=1e-4), (
        f"TreeSHAP efficiency violated: f(x)={raw_margin}, reconstructed={reconstructed_margin}"
    )

    # Verify top risk contributors
    assert len(data["top_positive_risk_contributors"]) <= 5
    for item in data["top_positive_risk_contributors"]:
        assert item["shap_attribution"] > 0
        assert item["direction"] == "INCREASES_FRAUD_RISK"

    # Verify top negative trust anchors
    assert len(data["top_negative_risk_contributors"]) <= 5
    for item in data["top_negative_risk_contributors"]:
        assert item["shap_attribution"] < 0
        assert item["direction"] == "DECREASES_FRAUD_RISK"


# -----------------------------------------------------------------------------
# Phase 13.7: Dashboard & Analytics Aggregation
# -----------------------------------------------------------------------------
def test_e2e_dashboard_analytics_summary():
    """Verifies that GET /api/v1/analytics/summary reflects database state."""
    response = client.get("/api/v1/analytics/summary")
    assert response.status_code == 200
    summary = response.json()

    assert summary["total_transactions_analyzed"] >= 0
    assert summary["total_predictions"] >= 0
    assert summary["predicted_fraud_count"] >= 0
    assert summary["predicted_genuine_count"] >= 0
    assert 0.0 <= summary["fraud_prediction_percentage"] <= 100.0
    assert summary["open_alerts"] >= 0


# -----------------------------------------------------------------------------
# Phase 13.9: Defensive Error Handling & Edge Cases
# -----------------------------------------------------------------------------
def test_e2e_defensive_error_handling():
    """Tests API rejection for missing records, negative values, and bad requests."""
    # 1. Non-existent transaction ID
    resp_404_tx = client.get("/api/v1/transactions/NON_EXISTENT_TXN_ID")
    assert resp_404_tx.status_code == 404

    # 2. Non-existent alert ID
    resp_404_alert = client.get("/api/v1/alerts/999999999")
    assert resp_404_alert.status_code == 404

    # 3. Invalid negative amount in payload
    bad_payload = get_valid_app_payload()
    bad_payload["amount"] = -500.0
    resp_bad = client.post("/api/v1/predict", json={"transaction": bad_payload})
    assert resp_bad.status_code == 422
