"""
tests/test_security_reliability_phase19.py — Phase 19 Security Audit & Reliability Tests
========================================================================================
Verifies:
  1. Legacy NULL owner_user_id isolation (transactions, predictions, alerts, Dataset Studio).
  2. X-Forwarded-For rate-limit spoofing resistance & public token endpoint rate limiting.
  3. Security headers, CORS strictness, production readiness warnings, and service key min length.
  4. Dataset Studio upload security (Content-Type, NUL bytes, streaming 413, traversal, orphan cleanup).
  5. Concurrent multi-user isolation & API latency under load.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import time
import types
import uuid

import pytest
from fastapi.testclient import TestClient

from src.backend.core.config import Settings, settings
from src.backend.core.security import extract_client_ip
from src.backend.db.dependencies import get_db
from src.backend.db.models.fraud_alert import FraudAlertModel
from src.backend.db.models.prediction import PredictionModel
from src.backend.db.models.transaction import TransactionModel
from src.backend.main import app
from src.backend.schemas.prediction import TransactionPayload
from src.backend.services.auth_service import rate_limiter
from src.backend.services.dataset_service import DatasetService
from src.backend.api.routes import datasets as datasets_route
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


@pytest.fixture
def isolated_ds_workspace(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    svc = DatasetService(workspace_dir=ds_dir)
    monkeypatch.setattr(datasets_route, "dataset_service", svc)
    return ds_dir, svc


def test_01_legacy_null_owner_records_hidden_from_ordinary_users(isolated_ds_workspace):
    """Unowned legacy DB rows and unowned disk sessions must NEVER be exposed to non-admin users."""
    ds_dir, _ = isolated_ds_workspace
    ensure_test_schema()
    app.dependency_overrides[get_db] = _override_db

    legacy_txn_id = f"TXN_LEGACY_NULL_{uuid.uuid4().hex[:8].upper()}"
    with TestSessionLocal() as db:
        t = TransactionModel(
            transaction_id=legacy_txn_id,
            transaction_timestamp=datetime.now(timezone.utc),
            transaction_amount=42500.0,
            sender_id="LEGACY_S",
            receiver_id="LEGACY_R",
            transaction_channel="APP_PAY",
            transaction_type="TRANSFER",
            sender_bank="SBI",
            receiver_bank="HDFC",
            transaction_status="COMPLETED",
            owner_user_id=None,
            raw_feature_snapshot=None,
        )
        db.add(t)
        db.flush()
        p = PredictionModel(
            transaction_id=legacy_txn_id,
            model_name="optimized_lightgbm_app",
            model_configuration="application_only",
            raw_model_score=2.5,
            calibrated_probability=0.89,
            decision_threshold=0.16,
            predicted_class=1,
            risk_level="CRITICAL",
            inference_duration_ms=2.0,
            owner_user_id=None,
        )
        db.add(p)
        db.flush()
        a = FraudAlertModel(
            prediction_id=p.id,
            transaction_id=legacy_txn_id,
            alert_level="CRITICAL",
            alert_status="OPEN",
            alert_description="Legacy pre-Phase18 alert",
            owner_user_id=None,
        )
        db.add(a)
        db.commit()
        legacy_pred_id = p.id
        legacy_alert_id = a.id

    # Create legacy unowned Dataset Studio session on disk
    legacy_sess_id = "ds_legacy_unowned_001"
    sdir = ds_dir / legacy_sess_id
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "raw.csv").write_text("Amount,Fraud_Label\n100,0\n200,1\n", encoding="utf-8")
    (sdir / "cleaned.csv").write_text("Amount,Fraud_Label\n100,0\n200,1\n", encoding="utf-8")
    (sdir / "audit.json").write_text(
        json.dumps(
            {
                "overview": {
                    "session_id": legacy_sess_id,
                    "dataset_name": "legacy.csv",
                    "file_size_bytes": 32,
                    "raw_rows": 2,
                    "raw_columns": 2,
                    "cleaned_rows": 2,
                    "cleaned_columns": 2,
                    "total_cells_modified": 0,
                    "total_missing_before": 0,
                    "total_missing_after": 0,
                    "structural_nulls_count": 0,
                    "critical_missing_count": 0,
                    "exact_duplicates_removed": 0,
                    "duplicate_id_conflicts": 0,
                    "chronological_timestamps": None,
                    "timestamp_column_detected": None,
                    "created_at": "2026-01-01T00:00:00+00:00",
                },
                "schema_classification": {
                    "detected_schema": "custom",
                    "schema_label": "Custom",
                    "schema_match_pct": 100.0,
                    "candidate_target_columns": ["Fraud_Label"],
                    "detected_target_column": "Fraud_Label",
                    "target_validation_status": "VALID_BINARY_SUPERVISED",
                    "target_validation_reason": "Valid",
                    "recommended_learning_mode": "supervised",
                    "quarantined_columns": ["Fraud_Label"],
                    "ml_input_columns": ["Amount"],
                },
                "cleaning_operations": [],
                "column_stats": [],
                "removed_duplicate_rows": [],
                "duplicate_conflict_ids": [],
                "critical_missing_alerts": [],
                "validation_warnings": [],
                "cleaned_orig_row_numbers": [1, 2],
                "modified_cells_by_orig_row": {},
                "flagged_cells_by_orig_row": {},
                "flags_detail_by_orig_row": {},
            }
        ),
        encoding="utf-8",
    )

    with (
        TestClient(app) as analyst_client,
        TestClient(app) as viewer_client,
        TestClient(app) as admin_client,
    ):
        authenticate_test_client(analyst_client, role="analyst", verified=True)
        authenticate_test_client(viewer_client, role="viewer", verified=True)
        authenticate_test_client(admin_client, role="admin", verified=True)

        for non_admin in (analyst_client, viewer_client):
            assert all(t["transaction_id"] != legacy_txn_id for t in non_admin.get("/api/v1/transactions").json()["transactions"])
            assert all(pr["id"] != legacy_pred_id for pr in non_admin.get("/api/v1/predictions").json()["predictions"])
            assert all(al["id"] != legacy_alert_id for al in non_admin.get("/api/v1/alerts").json()["alerts"])
            assert all(ds["session_id"] != legacy_sess_id for ds in non_admin.get("/api/v1/datasets").json()["sessions"])

            assert non_admin.get(f"/api/v1/transactions/{legacy_txn_id}").status_code == 403
            assert non_admin.get(f"/api/v1/transactions/{legacy_txn_id}/explain").status_code == 403
            assert non_admin.get(f"/api/v1/predictions/{legacy_pred_id}").status_code == 403
            assert non_admin.get(f"/api/v1/alerts/{legacy_alert_id}").status_code == 403
            assert (
                non_admin.patch(
                    f"/api/v1/alerts/{legacy_alert_id}",
                    json={"alert_status": "RESOLVED"},
                ).status_code
                == 403
            )
            assert non_admin.get(f"/api/v1/datasets/{legacy_sess_id}").status_code == 403

        assert analyst_client.get(f"/api/v1/datasets/{legacy_sess_id}/download").status_code == 403

        # Admin CAN inspect legacy unowned rows
        assert admin_client.get(f"/api/v1/transactions/{legacy_txn_id}").status_code == 200
        assert admin_client.get(f"/api/v1/predictions/{legacy_pred_id}").status_code == 200
        assert admin_client.get(f"/api/v1/alerts/{legacy_alert_id}").status_code == 200
        assert admin_client.get(f"/api/v1/datasets/{legacy_sess_id}").status_code == 200

    app.dependency_overrides.clear()


def test_02_proxy_ip_spoofing_protection_security_headers_and_prod_warnings(monkeypatch):
    """Untrusted X-Forwarded-For headers must be ignored for direct sockets unless configured."""
    fake_req = types.SimpleNamespace(
        client=types.SimpleNamespace(host="198.51.100.42"),
        headers={"X-Forwarded-For": "203.0.113.99"},
    )
    monkeypatch.setattr(settings, "TRUST_PROXY_HEADERS", False)
    assert extract_client_ip(fake_req) == "198.51.100.42"

    # Even with TRUST_PROXY_HEADERS=True, untrusted peer cannot spoof
    monkeypatch.setattr(settings, "TRUST_PROXY_HEADERS", True)
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IPS", ["127.0.0.1"])
    assert extract_client_ip(fake_req) == "198.51.100.42"

    # Trusted proxy peer resolves forwarded IP
    trusted_req = types.SimpleNamespace(
        client=types.SimpleNamespace(host="127.0.0.1"),
        headers={"X-Forwarded-For": "203.0.113.99, 10.0.0.1"},
    )
    assert extract_client_ip(trusted_req) == "203.0.113.99"

    # Production config warnings detect insecure prod defaults cleanly
    prod_settings = Settings(
        APP_ENV="production",
        AUTH_COOKIE_SECURE=False,
        SMTP_HOST="",
        SMTP_FROM_EMAIL="",
        FRONTEND_BASE_URL="http://insecure.local",
        CORS_ORIGINS=["http://insecure.local"],
        INTERNAL_SERVICE_API_KEY="short_key",
    )
    warnings = prod_settings.get_production_security_warnings()
    assert len(warnings) >= 4

    # Security response headers & short service key rejection
    app.dependency_overrides[get_db] = _override_db
    rate_limiter.reset()
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.headers.get("X-Content-Type-Options") == "nosniff"
        assert r.headers.get("X-Frame-Options") == "DENY"
        assert r.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"

        r_auth = client.get("/api/v1/auth/reset-password/validate", params={"token": "short"})
        assert r_auth.headers.get("Cache-Control") == "no-store"

        # Rate-limit enforcement on token validation endpoint
        ip_hdr = {"X-Forwarded-For": "10.99.1.5"}
        got_429 = False
        for _ in range(settings.AUTH_LOGIN_RATE_LIMIT_MAX + 3):
            resp_rl = client.get(
                "/api/v1/auth/reset-password/validate",
                params={"token": "invalid_probe_tok"},
                headers=ip_hdr,
            )
            if resp_rl.status_code == 429:
                got_429 = True
                break
        assert got_429 is True

        # Reject trivially short service keys (<16 chars)
        monkeypatch.setattr(settings, "INTERNAL_SERVICE_API_KEY", "short")
        assert client.get("/api/v1/models", headers={"X-Service-Key": "short"}).status_code == 401
    app.dependency_overrides.clear()


def test_03_dataset_studio_upload_security_traversal_and_cleanup(isolated_ds_workspace, monkeypatch):
    """Dataset upload validates extension, Content-Type, binary NUL bytes, streaming 413, path traversal & cleanup."""
    ds_dir, _ = isolated_ds_workspace
    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        authenticate_test_client(client, role="analyst", verified=True)

        # 1. Wrong file extension
        r_ext = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("malware.exe", b"Amount,Label\n1,0\n", "application/octet-stream")},
        )
        assert r_ext.status_code == 400

        # 2. Disallowed Content-Type
        r_ctype = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("fake.csv", b"Amount,Label\n1,0\n", "application/x-msdownload")},
        )
        assert r_ctype.status_code == 400

        # 3. Binary NUL byte injection disguised as .csv
        r_nul = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("binary_spoof.csv", b"Amount,Label\n1\x00,0\n", "text/csv")},
        )
        assert r_nul.status_code == 400

        # 4. Streaming 413 limit abort before oversized buffering
        monkeypatch.setattr(datasets_route, "MAX_UPLOAD_BYTES", 512)
        oversized_csv = b"Amount,Fraud_Label\n" + (b"123.45,0\n" * 120)
        r_413 = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("huge.csv", oversized_csv, "text/csv")},
        )
        assert r_413.status_code == 413

        # 5. Failed CSV cleanup leaves ZERO orphaned dirs
        bad_dup_csv = b"Amount,Amount\n10,20\n"
        r_bad = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("dup_headers.csv", bad_dup_csv, "text/csv")},
        )
        assert r_bad.status_code == 422
        assert list(ds_dir.iterdir()) == []

        # 6. Path traversal rejection across datasets, supervised, and unsupervised
        assert client.get("/api/v1/datasets/..%2F..%2Fetc").status_code in (400, 404)
        assert client.get("/api/v1/datasets/bad$id!").status_code == 400
        assert client.get("/api/v1/supervised/runs/bad$run").status_code == 400
        assert client.get("/api/v1/unsupervised/runs/bad$run/export").status_code == 400

        # 7. Clean download returns nosniff header
        monkeypatch.setattr(datasets_route, "MAX_UPLOAD_BYTES", 50 * 1024 * 1024)
        up_ok = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("valid_p19.csv", b"Transaction_ID,Amount,Fraud_Label\nT1,100,0\nT2,500,1\n", "text/csv")},
        )
        assert up_ok.status_code == 200
        sid = up_ok.json()["overview"]["session_id"]
        dl = client.get(f"/api/v1/datasets/{sid}/download")
        assert dl.status_code == 200
        assert dl.headers.get("X-Content-Type-Options") == "nosniff"

    app.dependency_overrides.clear()


def test_04_performance_and_concurrent_multi_user_isolation():
    """Measures single/batch inference & dashboard read latencies under concurrent multi-user traffic."""
    app.dependency_overrides[get_db] = _override_db
    base_payload = TransactionPayload.model_config["json_schema_extra"]["example"].copy()

    def _run_user_flow(worker_idx: int) -> tuple[float, float, str]:
        with TestClient(app) as c:
            authenticate_test_client(c, role="analyst", verified=True)
            txn_id = f"TXN_PERF_{worker_idx}_{uuid.uuid4().hex[:6].upper()}"
            p = dict(base_payload)
            p["transaction_id"] = txn_id

            t0 = time.perf_counter()
            r_pred = c.post("/api/v1/predict", json={"transaction": p, "model_id": "optimized_lightgbm_app"})
            t_single = (time.perf_counter() - t0) * 1000.0
            assert r_pred.status_code == 200

            r_list = c.get("/api/v1/transactions", params={"limit": 50})
            assert r_list.status_code == 200
            ids = {item["transaction_id"] for item in r_list.json()["transactions"]}
            assert ids == {txn_id}

            r_sum = c.get("/api/v1/analytics/summary")
            assert r_sum.status_code == 200
            assert r_sum.json()["total_transactions_analyzed"] == 1
            return t_single, (time.perf_counter() - t0) * 1000.0, txn_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_user_flow, range(4)))

    assert len({r[2] for r in results}) == 4
    for t_single, t_flow, _ in results:
        assert t_single < 5000.0
        assert t_flow < 10000.0

    # Measure 100-row batch latency
    with TestClient(app) as c:
        authenticate_test_client(c, role="analyst", verified=True)
        tag = uuid.uuid4().hex[:6].upper()
        batch_rows = []
        for i in range(100):
            row = dict(base_payload)
            row["transaction_id"] = f"TXN_B100_{tag}_{i:03d}"
            batch_rows.append(row)
        t0 = time.perf_counter()
        r_batch = c.post(
            "/api/v1/predict/batch",
            json={"transactions": batch_rows, "model_id": "optimized_lightgbm_app"},
        )
        batch_ms = (time.perf_counter() - t0) * 1000.0
        assert r_batch.status_code == 200
        assert r_batch.json()["summary"]["total_transactions"] == 100
        assert batch_ms < 10000.0

    app.dependency_overrides.clear()
