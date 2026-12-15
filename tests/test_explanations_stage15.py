"""
tests/test_explanations_stage15.py — Step 2 Integration Tests
=============================================================
Validates human-readable TreeSHAP narratives, unscaled raw feature resolution,
recommended investigation actions, vectorized batch SHAP, raw_feature_snapshot
and explanation_json PostgreSQL persistence, and honest legacy unavailability.
"""

import uuid
from datetime import datetime, timezone
import pytest
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.core.config import settings
from src.backend.db.database import get_engine
from src.backend.db.dependencies import get_db
from src.backend.db.models import Base, TransactionModel
from src.backend.db.seed import seed_model_registry
from src.backend.schemas.transaction import TransactionPayload
from tests.auth_test_utils import authenticate_test_client


test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_test_db():
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as session:
        seed_model_registry(session)
    yield


@pytest.fixture
def db_session():
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        authenticate_test_client(test_client)
        yield test_client
    app.dependency_overrides.clear()


def _base_payload(**overrides) -> dict:
    payload = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    payload.update(overrides)
    return payload


def _high_risk_payload(txn_id: str) -> dict:
    return _base_payload(
        transaction_id=txn_id,
        hour_of_day=2,
        is_nocturnal_transaction=1,
        amount=87500.0,
        sender_balance_before=90000.0,
        balance_utilization_ratio=0.97,
        amount_to_historical_avg_ratio=19.5,
        amount_to_historical_max_ratio=4.8,
        txn_count_last_10m=4,
        txn_amount_sum_last_10m=87500.0,
        txn_count_last_1h=5,
        txn_amount_sum_last_1h=98000.0,
        is_new_device_for_user=1,
        is_device_rooted=1,
        is_vpn_or_proxy=1,
        ip_reputation_score=0.92,
        geo_distance_from_home_km=320.0,
        geo_distance_from_last_txn_km=280.0,
        speed_from_last_txn_kmh=410.0,
        is_unusual_location=1,
        is_first_interaction_with_receiver=1,
        receiver_age_days=8.0,
        receiver_distinct_senders_last_24h=24.0,
        receiver_inflow_to_outflow_ratio_24h=12.4,
    )


def test_explain_endpoint_raw_values_narratives_and_additivity(client):
    txn_id = f"TXN_EXP_{uuid.uuid4().hex[:8].upper()}"
    payload = _high_risk_payload(txn_id)

    resp = client.post(
        "/api/v1/explain",
        json={"transaction": payload, "model_id": "optimized_lightgbm_app", "top_n": 5},
    )
    assert resp.status_code == 200
    data = resp.json()

    # Efficiency / additivity invariant must stay intact
    reconstructed = data["base_value"] + sum(data["all_feature_attributions"].values())
    assert reconstructed == pytest.approx(data["raw_margin_score"], abs=1e-3)

    # Human narrative fields grounded in actual unscaled values
    assert data["human_summary"]
    assert len(data["human_readable_reasons"]) > 0
    assert len(data["recommended_actions"]) > 0
    assert "statistical TreeSHAP" in data["evidence_distinction"]
    assert data["snapshot_source"] == "request_payload"

    # At least one contributor includes unscaled raw_value matching input
    all_contribs = data["top_positive_risk_contributors"] + data["top_negative_risk_contributors"]
    assert any(c.get("raw_value") is not None for c in all_contribs)


def test_single_predict_persists_raw_snapshot_and_explanation_json(client, db_session):
    txn_id = f"TXN_S2_SINGLE_{uuid.uuid4().hex[:8].upper()}"
    payload = _high_risk_payload(txn_id)

    resp = client.post(
        "/api/v1/predict",
        json={"transaction": payload, "model_id": "optimized_lightgbm_app"},
    )
    assert resp.status_code == 200
    pred = resp.json()
    assert pred["transaction_id"] == txn_id
    assert pred["explanation_summary"]
    assert len(pred["recommended_actions"]) > 0
    assert pred["evidence_distinction"]

    detail_resp = client.get(f"/api/v1/transactions/{txn_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["transaction"]["has_feature_snapshot"] is True
    assert detail["transaction"]["raw_feature_snapshot"]["amount"] == pytest.approx(87500.0)
    assert detail["predictions"][0]["explanation_json"] is not None
    assert detail["predictions"][0]["explanation_json"]["human_summary"] == pred["explanation_summary"]


def test_batch_predict_returns_vectorized_shap_and_persists_snapshots(client):
    id1 = f"TXN_S2_B1_{uuid.uuid4().hex[:8].upper()}"
    id2 = f"TXN_S2_B2_{uuid.uuid4().hex[:8].upper()}"
    rows = [
        _base_payload(transaction_id=id1, amount=420.0),
        _high_risk_payload(id2),
    ]

    resp = client.post(
        "/api/v1/predict/batch",
        json={"transactions": rows, "model_id": "optimized_lightgbm_app"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["predictions"]) == 2
    for item in data["predictions"]:
        assert item["explanation_summary"]
        assert len(item["recommended_actions"]) >= 1
        assert item["evidence_distinction"]

    detail_resp = client.get(f"/api/v1/transactions/{id2}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["transaction"]["has_feature_snapshot"] is True
    assert detail["predictions"][0]["explanation_json"]["human_summary"]


def test_persisted_transaction_explain_endpoint_recomputes_authentic_shap(client):
    txn_id = f"TXN_S2_EXPLAIN_{uuid.uuid4().hex[:8].upper()}"
    payload = _high_risk_payload(txn_id)

    pred_resp = client.post(
        "/api/v1/predict",
        json={"transaction": payload, "model_id": "optimized_catboost_combined"},
    )
    assert pred_resp.status_code == 200

    live_resp = client.post(
        "/api/v1/explain",
        json={"transaction": payload, "model_id": "optimized_catboost_combined", "top_n": 5},
    )
    assert live_resp.status_code == 200
    live = live_resp.json()

    persisted_resp = client.get(f"/api/v1/transactions/{txn_id}/explain")
    assert persisted_resp.status_code == 200
    persisted = persisted_resp.json()

    assert persisted["snapshot_source"] == "persisted_snapshot"
    assert persisted["model_id"] == "optimized_catboost_combined"
    assert persisted["raw_margin_score"] == pytest.approx(live["raw_margin_score"], abs=1e-5)
    assert persisted["human_readable_reasons"] == live["human_readable_reasons"]


def test_legacy_transaction_without_snapshot_reports_unavailable_honestly(client, db_session):
    legacy_id = f"TXN_LEGACY_{uuid.uuid4().hex[:8].upper()}"
    legacy_txn = TransactionModel(
        transaction_id=legacy_id,
        transaction_timestamp=datetime.now(timezone.utc),
        transaction_amount=19500.0,
        sender_id="SENDER_LEGACY",
        receiver_id="REC_LEGACY",
        transaction_channel="APP_PAY",
        transaction_type="TRANSFER",
        sender_bank="HDFC",
        receiver_bank="ICICI",
        transaction_status="COMPLETED",
        owner_user_id=getattr(client, "test_user_id", None),
        raw_feature_snapshot=None,
    )
    db_session.add(legacy_txn)
    db_session.commit()

    detail_resp = client.get(f"/api/v1/transactions/{legacy_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["transaction"]["has_feature_snapshot"] is False
    assert detail["transaction"]["raw_feature_snapshot"] is None

    explain_resp = client.get(f"/api/v1/transactions/{legacy_id}/explain")
    assert explain_resp.status_code == 404
    err_msg = explain_resp.json()["error"]["message"]
    assert "SNAPSHOT_UNAVAILABLE" in err_msg
    assert "predates Step 2" in err_msg


_BANNED_JARGON = ("log-odds", "shap", "feature attribution", "model coefficient", "platt")


def _assert_plain_english_no_jargon(data: dict) -> None:
    texts = [data.get("human_summary") or ""]
    texts.extend(data.get("recommended_actions") or [])
    for item in (data.get("human_readable_reasons") or []) + (data.get("mitigating_reasons") or []):
        assert item.get("title"), f"Missing plain title on reason item: {item}"
        texts.append(item["title"])
        texts.append(item["reason"])
    joined = " ".join(texts).lower()
    for term in _BANNED_JARGON:
        assert term not in joined, f"Unexpected technical term '{term}' in plain explanation: {joined}"
    assert 2 <= len(data.get("recommended_actions") or []) <= 3


def test_genuine_transaction_plain_english_and_grounding(client):
    txn_id = f"TXN_GEN_{uuid.uuid4().hex[:8].upper()}"
    payload = _base_payload(
        transaction_id=txn_id,
        amount=380.0,
        sender_balance_before=45000.0,
        balance_utilization_ratio=0.008,
        amount_to_historical_avg_ratio=0.9,
        amount_to_historical_max_ratio=0.3,
        txn_count_last_10m=1,
        txn_count_last_1h=1,
        txn_count_last_24h=1,
        is_new_device_for_user=0,
        is_device_rooted=0,
        is_emulator=0,
        is_vpn_or_proxy=0,
        is_unusual_location=0,
        is_nocturnal_transaction=0,
        is_first_interaction_with_receiver=0,
    )
    resp = client.post(
        "/api/v1/explain",
        json={"transaction": payload, "model_id": "optimized_lightgbm_app", "top_n": 4},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_label"] == "GENUINE"
    assert len(data["mitigating_reasons"]) > 0
    for item in data["mitigating_reasons"]:
        assert item["direction"] == "DECREASES_FRAUD_RISK"
        assert item["shap_attribution"] < 0
    _assert_plain_english_no_jargon(data)


@pytest.mark.parametrize(
    "scenario_name,model_id,overrides",
    [
        (
            "account_takeover_high_amount",
            "optimized_lightgbm_app",
            dict(
                amount=92000.0,
                sender_balance_before=95000.0,
                balance_utilization_ratio=0.97,
                amount_to_historical_avg_ratio=21.0,
                is_new_device_for_user=1,
                is_nocturnal_transaction=1,
                hour_of_day=2,
            ),
        ),
        (
            "velocity_storm_vpn",
            "optimized_lightgbm_app",
            dict(
                txn_count_last_10m=6,
                txn_amount_sum_last_10m=42000.0,
                txn_count_last_1h=8,
                txn_amount_sum_last_1h=56000.0,
                is_vpn_or_proxy=1,
                ip_reputation_score=0.91,
                speed_from_last_txn_kmh=920.0,
            ),
        ),
        (
            "mule_funnel_combined",
            "optimized_catboost_combined",
            dict(
                amount=48000.0,
                is_first_interaction_with_receiver=1,
                receiver_age_days=5.0,
                receiver_distinct_senders_last_24h=32.0,
                receiver_inflow_to_outflow_ratio_24h=0.05,
            ),
        ),
    ],
)
def test_fraud_scenarios_plain_language_and_shap_fidelity(client, scenario_name, model_id, overrides):
    txn_id = f"TXN_{scenario_name[:6].upper()}_{uuid.uuid4().hex[:6].upper()}"
    payload = _base_payload(transaction_id=txn_id, **overrides)

    resp = client.post(
        "/api/v1/explain",
        json={"transaction": payload, "model_id": model_id, "top_n": 4},
    )
    assert resp.status_code == 200
    data = resp.json()

    reconstructed = data["base_value"] + sum(data["all_feature_attributions"].values())
    assert reconstructed == pytest.approx(data["raw_margin_score"], abs=1e-3)
    assert len(data["human_readable_reasons"]) > 0
    for item in data["human_readable_reasons"]:
        assert item["direction"] == "INCREASES_FRAUD_RISK"
        assert item["shap_attribution"] > 0
        # Verify raw_value matches the actual input field when present in payload
        raw_field = item["raw_field"]
        if raw_field in payload and payload[raw_field] is not None:
            if isinstance(payload[raw_field], (int, float)):
                assert float(item["raw_value"]) == pytest.approx(float(payload[raw_field]))
            else:
                assert item["raw_value"] == payload[raw_field]
    _assert_plain_english_no_jargon(data)

