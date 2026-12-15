"""
tests/test_backend.py — Comprehensive Integration and Unit Test Suite for Stage 10 Backend
========================================================================================
Validates all FastAPI REST API endpoints, model registry, preprocessing pipeline,
telemetry validation, Platt calibration, operational thresholds, batch evaluation,
and SHAP local explainability.
"""

import uuid
import pytest
import numpy as np
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.core.config import settings
from src.backend.core.model_loader import model_registry
from src.backend.db.dependencies import get_db
from src.backend.schemas.transaction import TransactionPayload
from src.backend.services.preprocessing_service import preprocessing_service
from tests.auth_test_utils import authenticate_test_client, make_test_db_override


@pytest.fixture(scope="module")
def client():
    """Provides an authenticated TestClient with preloaded models and lifespans."""
    app.dependency_overrides[get_db] = make_test_db_override()
    with TestClient(app) as test_client:
        authenticate_test_client(test_client)
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def sample_payload():
    """Provides a valid baseline transaction dictionary with a fresh unique tracking ID."""
    payload = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    payload["transaction_id"] = f"TXN_BE_{uuid.uuid4().hex[:8].upper()}"
    return payload


# =====================================================================
# 1. Health and Registry Discovery Tests
# =====================================================================

def test_root_landing_endpoint(client):
    """Verifies root endpoint metadata and OpenAPI docs availability."""
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert data["project"] == settings.PROJECT_NAME
    assert data["version"] == settings.VERSION
    assert "/docs" in data["api_documentation"]
    assert "Academic Research Prototype" in data["disclaimer"]


def test_health_check_endpoint(client):
    """Verifies system health status and loaded model counts."""
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["models_loaded"] == 6
    assert "optimized_lightgbm_app" in data["loaded_model_ids"]
    assert "optimized_catboost_combined" in data["loaded_model_ids"]


def test_models_catalog_endpoint(client):
    """Verifies model catalog listing, default model, and threshold metadata."""
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_models_available"] == 6
    assert data["default_model"] == "optimized_lightgbm_app"

    # Find application and combined champions
    model_map = {m["model_id"]: m for m in data["models"]}
    assert "optimized_lightgbm_app" in model_map
    assert "optimized_catboost_combined" in model_map

    app_champ = model_map["optimized_lightgbm_app"]
    assert app_champ["feature_count"] == 93
    assert app_champ["operating_threshold"] == 0.16
    assert not app_champ["requires_network_telemetry"]

    comb_champ = model_map["optimized_catboost_combined"]
    assert comb_champ["feature_count"] == 95
    assert comb_champ["operating_threshold"] == 0.95
    assert comb_champ["requires_network_telemetry"]


def test_model_detail_endpoint(client):
    """Verifies retrieval of individual model specifications and 404 handling."""
    # Valid model
    resp = client.get("/api/v1/models/optimized_lightgbm_app")
    assert resp.status_code == 200
    assert resp.json()["model_id"] == "optimized_lightgbm_app"

    # Invalid model
    resp_invalid = client.get("/api/v1/models/nonexistent_model_xyz")
    assert resp_invalid.status_code == 404
    assert "not found in registry" in resp_invalid.json()["error"]["message"]


# =====================================================================
# 2. Prediction Pipeline Tests
# =====================================================================

def test_single_prediction_application_champion(client, sample_payload):
    """Verifies single transaction prediction with Application Champion (LightGBM)."""
    resp = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "optimized_lightgbm_app"}
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_id"] == "optimized_lightgbm_app"
    assert data["feature_group"] == "application_only"
    assert data["features_used_count"] == 93
    assert data["operating_threshold"] == 0.16
    assert "raw_margin_score" in data
    assert "raw_probability" in data
    assert "calibrated_probability" in data
    assert data["predicted_class"] in (0, 1)
    assert data["predicted_label"] in ("GENUINE", "FRAUD")
    assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert data["inference_time_ms"] > 0.0


def test_single_prediction_combined_champion(client, sample_payload):
    """Verifies single transaction prediction with Combined Champion (CatBoost)."""
    resp = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "optimized_catboost_combined"}
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_id"] == "optimized_catboost_combined"
    assert data["feature_group"] == "combined"
    assert data["features_used_count"] == 95
    assert data["operating_threshold"] == 0.95
    assert data["predicted_class"] in (0, 1)


def test_combined_model_rejects_missing_telemetry(client, sample_payload):
    """Verifies that Combined model rejects payloads missing central network telemetry."""
    payload_no_telemetry = sample_payload.copy()
    payload_no_telemetry["receiver_inflow_to_outflow_ratio_24h"] = None
    payload_no_telemetry["receiver_distinct_senders_last_24h"] = None

    resp = client.post(
        "/api/v1/predict",
        json={"transaction": payload_no_telemetry, "model_id": "optimized_catboost_combined"}
    )
    assert resp.status_code == 422
    err_detail = resp.json()["error"]["message"]
    assert "Combined clearing house models require central network telemetry" in err_detail
    assert "receiver_inflow_to_outflow_ratio_24h" in err_detail
    assert "receiver_distinct_senders_last_24h" in err_detail


def test_app_model_accepts_missing_telemetry(client, sample_payload):
    """Verifies that Application-Only model succeeds even when network telemetry is absent."""
    payload_no_telemetry = sample_payload.copy()
    payload_no_telemetry["receiver_inflow_to_outflow_ratio_24h"] = None
    payload_no_telemetry["receiver_distinct_senders_last_24h"] = None

    resp = client.post(
        "/api/v1/predict",
        json={"transaction": payload_no_telemetry, "model_id": "optimized_lightgbm_app"}
    )
    assert resp.status_code == 200
    assert resp.json()["features_used_count"] == 93


def test_predict_invalid_model_rejection(client, sample_payload):
    """Verifies HTTP 400 when an unregistered model is requested."""
    resp = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "random_unregistered_model"}
    )
    assert resp.status_code == 400
    assert "Invalid model_id" in resp.json()["error"]["message"]


# =====================================================================
# 3. Data Integrity & Leakage Prevention Tests
# =====================================================================

def test_metadata_exclusion_from_ml_features(sample_payload):
    """Verifies that tracking identifiers are strictly excluded from input matrices."""
    payload_obj = TransactionPayload(**sample_payload)
    df_app = preprocessing_service.preprocess_payload(payload_obj, "application_only")

    forbidden_cols = [
        "transaction_id", "timestamp", "sender_id", "receiver_id", "device_id",
        "fraud_scenario", "fraud_attribution_notes", "simulation_split", "post_txn_status"
    ]
    for col in forbidden_cols:
        assert col not in df_app.columns, f"Forbidden tracking column '{col}' leaked into feature matrix!"


def test_feature_alignment_order_matches_stage4(sample_payload):
    """Verifies that feature columns precisely match the frozen Stage 4 order."""
    payload_obj = TransactionPayload(**sample_payload)
    df_app = preprocessing_service.preprocess_payload(payload_obj, "application_only")
    df_comb = preprocessing_service.preprocess_payload(payload_obj, "combined")

    assert list(df_app.columns) == model_registry.feature_names_app
    assert list(df_comb.columns) == model_registry.feature_names_combined


# =====================================================================
# 4. Batch Prediction Tests
# =====================================================================

def test_batch_prediction_execution(client, sample_payload):
    """Verifies batch inference execution, summary statistics, and prevalence."""
    batch_tag = uuid.uuid4().hex[:6].upper()
    batch_items = [sample_payload.copy() for _ in range(8)]
    for i, item in enumerate(batch_items):
        item["transaction_id"] = f"TXN_BATCH_{batch_tag}_{i:03d}"

    resp = client.post(
        "/api/v1/predict/batch",
        json={"transactions": batch_items, "model_id": "optimized_lightgbm_app"}
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_id"] == "optimized_lightgbm_app"
    summary = data["summary"]
    assert summary["total_transactions"] == 8
    assert summary["predicted_fraud_count"] + summary["predicted_genuine_count"] == 8
    assert len(data["predictions"]) == 8
    assert data["total_batch_latency_ms"] > 0.0


def test_batch_limits_validation(client, sample_payload):
    """Verifies rejection of empty batches and oversized batches."""
    # Empty batch
    resp_empty = client.post(
        "/api/v1/predict/batch",
        json={"transactions": [], "model_id": "optimized_lightgbm_app"}
    )
    assert resp_empty.status_code in (400, 422)

    # Oversized batch (> 1000)
    oversized = [sample_payload] * 1001
    resp_oversized = client.post(
        "/api/v1/predict/batch",
        json={"transactions": oversized, "model_id": "optimized_lightgbm_app"}
    )
    assert resp_oversized.status_code in (400, 422)


# =====================================================================
# 5. Explainable AI (SHAP) Tests
# =====================================================================

def test_explanation_endpoint_and_additivity(client, sample_payload):
    """Verifies local TreeExplainer SHAP attributions and raw margin additivity."""
    resp = client.post(
        "/api/v1/explain",
        json={"transaction": sample_payload, "model_id": "optimized_lightgbm_app", "top_n": 5}
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["model_id"] == "optimized_lightgbm_app"
    assert "base_value" in data
    assert "raw_margin_score" in data
    assert len(data["top_positive_risk_contributors"]) <= 5
    assert len(data["top_negative_risk_contributors"]) <= 5
    assert len(data["all_feature_attributions"]) == 93

    # Additivity Verification: sum(phi_j) + phi_0 == f(x)
    base_val = data["base_value"]
    raw_margin = data["raw_margin_score"]
    shap_sum = sum(data["all_feature_attributions"].values())
    reconstructed_margin = base_val + shap_sum

    assert np.isclose(raw_margin, reconstructed_margin, atol=1e-3), (
        f"SHAP additivity violated: raw={raw_margin}, reconstructed={reconstructed_margin}"
    )


# =====================================================================
# 6. Schema and Input Validation Error Handling Tests
# =====================================================================

def test_invalid_payload_validation_sanitization(client, sample_payload):
    """Verifies that invalid payload fields return sanitized 422 errors without system paths."""
    invalid_payload = sample_payload.copy()
    invalid_payload["amount"] = -500.0  # Invalid negative amount
    invalid_payload["hour_of_day"] = 35  # Invalid hour > 23

    resp = client.post(
        "/api/v1/predict",
        json={"transaction": invalid_payload, "model_id": "optimized_lightgbm_app"}
    )
    assert resp.status_code == 422
    err_body = resp.json()
    assert err_body["success"] is False
    assert err_body["error"]["status_code"] == 422
    assert "details" in err_body["error"]
    # Check that internal file paths are not exposed
    assert "C:\\" not in str(err_body)
    assert "/Users/" not in str(err_body)
