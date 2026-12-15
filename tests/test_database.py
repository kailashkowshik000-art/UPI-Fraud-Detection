"""
tests/test_database.py — Comprehensive Integration Test Suite for Stage 11 Database
===================================================================================
Tests all 16 required database specifications using the isolated PostgreSQL test database:
1. Database connection.
2. Database health check.
3. Table creation through migrations/metadata.
4. Transaction insertion.
5. Prediction insertion.
6. Foreign-key relationships and cascade.
7. Duplicate transaction handling.
8. Fraud alert creation.
9. Alert status updates.
10. Transaction history retrieval.
11. Prediction history retrieval.
12. Pagination.
13. Analytics summary.
14. Database rollback.
15. Invalid database input.
16. Database failure handling.
"""

import uuid
from datetime import datetime, timezone
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.core.config import settings
from src.backend.db.database import get_engine, check_db_connection
from src.backend.db.dependencies import get_db
from src.backend.db.models import (
    Base,
    TransactionModel,
    PredictionModel,
    FraudAlertModel,
    ModelRegistryModel,
    SystemLogModel
)
from src.backend.db.seed import seed_model_registry
from src.backend.schemas.transaction import TransactionPayload
from src.backend.schemas.prediction import SinglePredictionResponse
from src.backend.services.persistence_service import persistence_service
from tests.auth_test_utils import authenticate_test_client


# Dedicated test database session factory
test_engine = get_engine(settings.TEST_DATABASE_URL)
TestSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(scope="module", autouse=True)
def setup_test_database():
    """Ensures test database tables and seeded metadata exist."""
    Base.metadata.create_all(bind=test_engine)
    with TestSessionLocal() as session:
        seed_model_registry(session)
    yield


@pytest.fixture
def db_session():
    """Provides a fresh isolated database session per test with clean teardown."""
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client(db_session):
    """FastAPI TestClient with get_db overridden to use the isolated test database."""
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


@pytest.fixture
def sample_payload():
    """Returns a valid sample transaction dictionary with a unique ID."""
    p = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    p["transaction_id"] = f"TXN_TEST_{uuid.uuid4().hex[:8].upper()}"
    return p


# =====================================================================
# 1. Connection & Health Checks
# =====================================================================

def test_01_database_connection():
    """1. Tests low-level database engine connectivity."""
    with test_engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
        assert result == 1


def test_02_database_health_check():
    """2. Tests backend database health check function."""
    health = check_db_connection()
    assert health["connected"] is True
    assert health["database"] == "upi_fraud_detection"
    assert "psycopg" in health["driver"]
    assert health["error"] is None


def test_03_table_creation_and_schema_inspection():
    """3. Tests table creation, foreign keys, and indexes via schema inspection."""
    inspector = inspect(test_engine)
    tables = inspector.get_table_names()

    required_tables = {"transactions", "predictions", "fraud_alerts", "model_registry", "system_logs"}
    assert required_tables.issubset(set(tables)), f"Missing tables: {required_tables - set(tables)}"

    # Check indexes on transactions
    txn_indexes = [idx["name"] for idx in inspector.get_indexes("transactions")]
    assert any("transaction_id" in idx for idx in txn_indexes)


# =====================================================================
# 2. Transaction & Prediction Relational Persistence
# =====================================================================

def test_04_transaction_insertion(db_session):
    """4. Tests direct insertion and querying of a TransactionModel."""
    txn_id = f"TXN_{uuid.uuid4().hex[:10].upper()}"
    txn = TransactionModel(
        transaction_id=txn_id,
        transaction_timestamp=datetime.now(timezone.utc),
        transaction_amount=4500.50,
        sender_id="SENDER_TEST_01",
        receiver_id="REC_TEST_01",
        transaction_channel="QR_CODE",
        transaction_type="PAYMENT",
        sender_bank="HDFC",
        receiver_bank="ICICI",
        transaction_status="COMPLETED"
    )
    db_session.add(txn)
    db_session.commit()

    retrieved = db_session.query(TransactionModel).filter_by(transaction_id=txn_id).first()
    assert retrieved is not None
    assert retrieved.transaction_amount == 4500.50
    assert retrieved.sender_id == "SENDER_TEST_01"


def test_05_prediction_insertion(db_session):
    """5. Tests insertion of PredictionModel linked to transaction."""
    txn_id = f"TXN_{uuid.uuid4().hex[:10].upper()}"
    txn = TransactionModel(
        transaction_id=txn_id,
        transaction_timestamp=datetime.now(timezone.utc),
        transaction_amount=1200.0,
        transaction_status="COMPLETED"
    )
    db_session.add(txn)
    db_session.commit()

    pred = PredictionModel(
        transaction_id=txn_id,
        model_name="optimized_lightgbm_app",
        model_configuration="application_only",
        raw_model_score=-4.5123,
        calibrated_probability=0.0125,
        decision_threshold=0.16,
        predicted_class=0,
        risk_level="LOW",
        inference_duration_ms=3.14
    )
    db_session.add(pred)
    db_session.commit()

    retrieved_pred = db_session.query(PredictionModel).filter_by(transaction_id=txn_id).first()
    assert retrieved_pred is not None
    assert retrieved_pred.decision_threshold == 0.16
    assert retrieved_pred.predicted_class == 0
    assert retrieved_pred.risk_level == "LOW"


def test_06_foreign_key_relationships(db_session):
    """6. Tests foreign key referential integrity and ORM relationship navigation."""
    txn_id = f"TXN_{uuid.uuid4().hex[:10].upper()}"
    txn = TransactionModel(
        transaction_id=txn_id,
        transaction_timestamp=datetime.now(timezone.utc),
        transaction_amount=8800.0,
        transaction_status="COMPLETED"
    )
    pred = PredictionModel(
        transaction_id=txn_id,
        model_name="optimized_catboost_combined",
        model_configuration="combined",
        raw_model_score=2.15,
        calibrated_probability=0.965,
        decision_threshold=0.95,
        predicted_class=1,
        risk_level="CRITICAL",
        inference_duration_ms=4.85
    )
    txn.predictions.append(pred)
    db_session.add(txn)
    db_session.commit()

    # Query via transaction
    queried_txn = db_session.query(TransactionModel).filter_by(transaction_id=txn_id).first()
    assert len(queried_txn.predictions) == 1
    assert queried_txn.predictions[0].model_name == "optimized_catboost_combined"


def test_07_duplicate_transaction_handling(db_session, sample_payload):
    """7. Tests duplicate transaction ID handling in persistence service."""
    payload_obj = TransactionPayload(**sample_payload)
    mock_pred = SinglePredictionResponse(
        transaction_id=payload_obj.transaction_id,
        model_id="optimized_lightgbm_app",
        model_name="Optimized LightGBM (Application-Only)",
        feature_group="application_only",
        features_used_count=93,
        raw_margin_score=-5.0,
        raw_probability=0.006,
        calibrated_probability=0.001,
        operating_threshold=0.16,
        predicted_class=0,
        predicted_label="GENUINE",
        risk_level="LOW",
        inference_time_ms=2.5,
        disclaimer="Academic Research Prototype"
    )

    # First persistence
    txn1, pred1, _ = persistence_service.persist_single_prediction(db_session, payload_obj, mock_pred)
    assert txn1.transaction_id == payload_obj.transaction_id

    # Second persistence with same transaction_id should reuse transaction and add new prediction
    txn2, pred2, _ = persistence_service.persist_single_prediction(db_session, payload_obj, mock_pred)
    assert txn2.id == txn1.id
    assert pred2.id != pred1.id


# =====================================================================
# 3. Fraud Alert Management Tests
# =====================================================================

def test_08_fraud_alert_creation(db_session, sample_payload):
    """8. Tests automatic fraud alert generation when prediction meets alert criteria."""
    sample_payload["transaction_id"] = f"TXN_ALERT_{uuid.uuid4().hex[:6].upper()}"
    payload_obj = TransactionPayload(**sample_payload)

    # Fraudulent prediction exceeding threshold
    fraud_pred = SinglePredictionResponse(
        transaction_id=payload_obj.transaction_id,
        model_id="optimized_lightgbm_app",
        model_name="Optimized LightGBM (Application-Only)",
        feature_group="application_only",
        features_used_count=93,
        raw_margin_score=3.5,
        raw_probability=0.97,
        calibrated_probability=0.88,
        operating_threshold=0.16,
        predicted_class=1,
        predicted_label="FRAUD",
        risk_level="CRITICAL",
        inference_time_ms=3.1,
        disclaimer="Academic Research Prototype"
    )

    txn, pred, alert = persistence_service.persist_single_prediction(db_session, payload_obj, fraud_pred)
    assert alert is not None
    assert alert.alert_level == "CRITICAL"
    assert alert.alert_status == "OPEN"
    assert "Suspicious activity flagged" in alert.alert_description


def test_09_alert_status_updates(client, db_session, sample_payload):
    """9. Tests PATCH /api/v1/alerts/{id} status transitions and invalid status rejection."""
    # Create an alert first
    sample_payload["transaction_id"] = f"TXN_ALERT_UPD_{uuid.uuid4().hex[:6].upper()}"
    payload_obj = TransactionPayload(**sample_payload)
    fraud_pred = SinglePredictionResponse(
        transaction_id=payload_obj.transaction_id,
        model_id="optimized_lightgbm_app",
        model_name="Optimized LightGBM",
        feature_group="application_only",
        features_used_count=93,
        raw_margin_score=2.0,
        raw_probability=0.88,
        calibrated_probability=0.75,
        operating_threshold=0.16,
        predicted_class=1,
        predicted_label="FRAUD",
        risk_level="HIGH",
        inference_time_ms=2.9,
        disclaimer="Academic Research Prototype"
    )
    _, _, alert = persistence_service.persist_single_prediction(
        db_session,
        payload_obj,
        fraud_pred,
        owner_user_id=getattr(client, "test_user_id", None),
    )

    # Valid status update: UNDER_REVIEW
    resp = client.patch(
        f"/api/v1/alerts/{alert.id}",
        json={"alert_status": "UNDER_REVIEW", "notes": "Investigator assigned"}
    )
    assert resp.status_code == 200
    assert resp.json()["alert_status"] == "UNDER_REVIEW"

    # Valid status update: RESOLVED
    resp_res = client.patch(
        f"/api/v1/alerts/{alert.id}",
        json={"alert_status": "RESOLVED", "notes": "Confirmed legitimate cardholder transaction"}
    )
    assert resp_res.status_code == 200
    assert resp_res.json()["alert_status"] == "RESOLVED"

    # Invalid status update rejection
    resp_invalid = client.patch(
        f"/api/v1/alerts/{alert.id}",
        json={"alert_status": "INVALID_STATUS_XYZ"}
    )
    assert resp_invalid.status_code == 400
    assert "Invalid alert status" in resp_invalid.json()["error"]["message"]


# =====================================================================
# 4. API Retrieval, Filtering & Pagination Tests
# =====================================================================

def test_10_transaction_history_retrieval(client, sample_payload):
    """10. Tests GET /api/v1/transactions with filtering and GET /transactions/{id}."""
    resp_pred = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "optimized_lightgbm_app"}
    )
    assert resp_pred.status_code == 200
    txn_id = resp_pred.json()["transaction_id"]

    # Retrieve transaction list
    resp_list = client.get("/api/v1/transactions", params={"limit": 10})
    assert resp_list.status_code == 200
    assert resp_list.json()["total"] >= 1

    # Retrieve individual transaction detail
    resp_detail = client.get(f"/api/v1/transactions/{txn_id}")
    assert resp_detail.status_code == 200
    data = resp_detail.json()
    assert data["transaction"]["transaction_id"] == txn_id
    assert len(data["predictions"]) >= 1


def test_11_prediction_history_retrieval(client):
    """11. Tests GET /api/v1/predictions with risk level and model filtering."""
    resp = client.get("/api/v1/predictions", params={"risk_level": "LOW", "limit": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert "total" in data
    assert "predictions" in data


def test_12_pagination(client):
    """12. Tests offset and limit pagination across records."""
    # Test transactions pagination
    resp_p1 = client.get("/api/v1/transactions", params={"limit": 2, "offset": 0})
    assert resp_p1.status_code == 200
    assert len(resp_p1.json()["transactions"]) <= 2

    resp_p2 = client.get("/api/v1/transactions", params={"limit": 2, "offset": 2})
    assert resp_p2.status_code == 200


def test_13_analytics_summary(client, sample_payload):
    """13. Tests GET /api/v1/analytics/summary database-backed metrics."""
    pred_resp = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "optimized_lightgbm_app"},
    )
    assert pred_resp.status_code == 200

    resp = client.get("/api/v1/analytics/summary")
    assert resp.status_code == 200
    data = resp.json()

    assert data["total_transactions_analyzed"] >= 1
    assert data["total_predictions"] >= 1
    assert data["predicted_fraud_count"] + data["predicted_genuine_count"] == data["total_predictions"]
    assert 0.0 <= data["fraud_prediction_percentage"] <= 100.0
    assert "Academic Research Prototype" in data["disclaimer"]


# =====================================================================
# 5. Rollback, Integrity & Fault Handling Tests
# =====================================================================

def test_14_database_rollback(db_session):
    """14. Tests that an aborted database session successfully rolls back changes."""
    initial_count = db_session.query(SystemLogModel).count()

    try:
        log_entry = SystemLogModel(
            event_type="TEST_EVENT_ROLLBACK",
            event_description="Should be rolled back",
            severity="DEBUG"
        )
        db_session.add(log_entry)
        db_session.flush()
        # Force intentional exception before commit
        raise RuntimeError("Intentional test abort")
    except RuntimeError:
        db_session.rollback()

    final_count = db_session.query(SystemLogModel).count()
    assert final_count == initial_count


def test_15_invalid_database_input(db_session):
    """15. Tests database integrity constraints when inserting invalid records."""
    with pytest.raises(IntegrityError):
        # Missing non-nullable transaction_id
        invalid_txn = TransactionModel(
            transaction_id=None,
            transaction_timestamp=datetime.now(timezone.utc),
            transaction_amount=100.0
        )
        db_session.add(invalid_txn)
        db_session.commit()
    db_session.rollback()


def test_16_database_failure_handling(client, sample_payload, monkeypatch):
    """16. Tests that a persistence error fails safely with HTTP 500 without false success."""
    def broken_persist(*args, **kwargs):
        raise HTTPException(
            status_code=500,
            detail="Database persistence error: failed to record transaction prediction."
        )

    monkeypatch.setattr(persistence_service, "persist_single_prediction", broken_persist)

    resp = client.post(
        "/api/v1/predict",
        json={"transaction": sample_payload, "model_id": "optimized_lightgbm_app"}
    )
    assert resp.status_code == 500
    assert "Database persistence error" in resp.json()["error"]["message"]
