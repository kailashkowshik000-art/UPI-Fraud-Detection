"""
tests/test_rbac_isolation_phase18.py — Phase 18 RBAC, Bootstrap CLI & Multi-User Isolation Tests
==================================================================================================
Verifies real PostgreSQL-backed role enforcement, secure administrator bootstrap CLI,
cross-user data isolation across relational tables & workspace artifacts, session revocation
on deactivation, and recovery request ownership.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
import uuid

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.cli.bootstrap_admin import AdminBootstrapError, bootstrap_first_admin
from src.backend.core.config import PROJECT_ROOT
from src.backend.core.security import verify_password
from src.backend.db.dependencies import get_db
from src.backend.db.models.auth import AuthAuditLogModel, UserModel, UserSessionModel
from src.backend.main import app
from src.backend.schemas.prediction import TransactionPayload
from src.backend.services.dataset_service import DatasetService
from src.backend.services.supervised_service import SupervisedService
from src.backend.services.unsupervised_service import UnsupervisedService
from src.backend.api.routes import datasets as datasets_route
from src.backend.api.routes import supervised as supervised_route
from src.backend.api.routes import unsupervised as unsupervised_route
from src.ml_lab.supervised_lab import SupervisedLabEngine
from src.ml_lab.unsupervised_lab import UnsupervisedLabEngine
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


def _sample_txn(txn_id: str, high_risk: bool = True) -> dict:
    p = TransactionPayload.model_config["json_schema_extra"]["example"].copy()
    p["transaction_id"] = txn_id
    if high_risk:
        p.update(
            {
                "hour_of_day": 2,
                "is_nocturnal_transaction": 1,
                "amount": 87500.0,
                "sender_balance_before": 90000.0,
                "balance_utilization_ratio": 0.97,
                "amount_to_historical_avg_ratio": 19.5,
                "amount_to_historical_max_ratio": 4.8,
                "txn_count_last_10m": 4,
                "txn_amount_sum_last_10m": 87500.0,
                "txn_count_last_1h": 5,
                "txn_amount_sum_last_1h": 98000.0,
                "is_new_device_for_user": 1,
                "is_device_rooted": 1,
                "is_vpn_or_proxy": 1,
                "ip_reputation_score": 0.92,
                "geo_distance_from_home_km": 320.0,
                "geo_distance_from_last_txn_km": 280.0,
                "speed_from_last_txn_kmh": 410.0,
                "is_unusual_location": 1,
                "is_first_interaction_with_receiver": 1,
                "receiver_age_days": 8.0,
                "receiver_distinct_senders_last_24h": 24.0,
                "receiver_inflow_to_outflow_ratio_24h": 12.4,
            }
        )
    return p


def _lab_csv_bytes(n_rows: int = 80) -> bytes:
    rows = []
    for i in range(n_rows):
        is_fraud = 1 if i % 6 == 0 else 0
        rows.append(
            {
                "Transaction_ID": f"LAB_{i:04d}",
                "Amount": 92000.0 if is_fraud else 180.0 + i * 2.0,
                "Hour_Of_Day": 2 if is_fraud else 14,
                "Tx_Count_Last_1h": 9 if is_fraud else 1,
                "Balance_Utilization_Ratio": 0.95 if is_fraud else 0.12,
                "Fraud_Label": is_fraud,
                "Fraud_Type": "MULE_RING" if is_fraud else "NONE",
            }
        )
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture
def isolated_workspaces(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    sup_dir = tmp_path / "sup_runs"
    unsup_dir = tmp_path / "unsup_runs"
    test_ds = DatasetService(workspace_dir=ds_dir)
    test_sup_svc = SupervisedService(
        engine=SupervisedLabEngine(datasets_workspace_dir=ds_dir, runs_dir=sup_dir)
    )
    test_unsup_svc = UnsupervisedService(
        engine=UnsupervisedLabEngine(datasets_workspace_dir=ds_dir, runs_dir=unsup_dir)
    )
    monkeypatch.setattr(datasets_route, "dataset_service", test_ds)
    monkeypatch.setattr(supervised_route, "supervised_service", test_sup_svc)
    monkeypatch.setattr(unsupervised_route, "unsupervised_service", test_unsup_svc)
    return ds_dir, sup_dir, unsup_dir


# =====================================================================
# 1 & 2. Secure Admin Bootstrap CLI & Public Registration Lockdown
# =====================================================================


def test_01_admin_bootstrap_cli_and_duplicate_block():
    ensure_test_schema()
    suffix = uuid.uuid4().hex[:8]

    # Isolate first-admin condition cleanly in the test DB
    with TestSessionLocal() as db:
        db.query(UserModel).filter(UserModel.role == "admin").delete()
        db.commit()

    # Run actual CLI module via subprocess with --password-env (never CLI arg)
    env = os.environ.copy()
    env["PHASE18_ADMIN_SECRET"] = f"Adm1n!Secret_{suffix}"
    cmd = [
        sys.executable,
        "-m",
        "src.backend.cli.bootstrap_admin",
        "--full-name",
        "Root Platform Admin",
        "--username",
        f"rootadmin_{suffix}",
        "--email",
        f"rootadmin_{suffix}@upi-test.local",
        "--password-env",
        "PHASE18_ADMIN_SECRET",
        "--use-test-db",
    ]
    res1 = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
    assert res1.returncode == 0, f"Bootstrap CLI failed: {res1.stderr}"
    assert "bootstrapped successfully" in res1.stdout.lower()
    assert env["PHASE18_ADMIN_SECRET"] not in res1.stdout

    # Verify Argon2id hash + audit log persisted in PostgreSQL
    with TestSessionLocal() as db:
        admin = db.query(UserModel).filter(UserModel.username == f"rootadmin_{suffix}").first()
        assert admin is not None
        assert admin.role == "admin"
        assert admin.is_active is True
        assert admin.is_verified is True
        assert admin.password_hash.startswith("$argon2id$")
        assert verify_password(env["PHASE18_ADMIN_SECRET"], admin.password_hash)

        boot_log = (
            db.query(AuthAuditLogModel)
            .filter(
                AuthAuditLogModel.user_id == admin.id,
                AuthAuditLogModel.event_type == "ADMIN_BOOTSTRAPPED",
            )
            .first()
        )
        assert boot_log is not None and boot_log.outcome == "SUCCESS"

    # Duplicate bootstrap must be strictly blocked (both via CLI subprocess and function)
    res2 = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
    assert res2.returncode == 2
    assert "already exists" in res2.stderr.lower()

    with TestSessionLocal() as db:
        with pytest.raises(AdminBootstrapError) as exc_info:
            bootstrap_first_admin(
                db,
                full_name="Second Admin",
                username=f"dupadmin_{suffix}",
                email=f"dup_{suffix}@upi-test.local",
                password=f"Str0ng!Pass_{suffix}",
            )
        assert exc_info.value.exit_code == 2

        blocked_log = (
            db.query(AuthAuditLogModel)
            .filter(AuthAuditLogModel.event_type == "ADMIN_BOOTSTRAP_BLOCKED")
            .order_by(AuthAuditLogModel.id.desc())
            .first()
        )
        assert blocked_log is not None and blocked_log.outcome == "DENIED"


def test_02_public_registration_cannot_assign_admin_or_custom_role():
    app.dependency_overrides[get_db] = _override_db
    suffix = uuid.uuid4().hex[:8]
    with TestClient(app) as client:
        client.headers["X-Forwarded-For"] = "10.22.1.10"
        # Extra field `role` must be rejected by RegisterRequest (extra="forbid")
        bad_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Privilege Escalation Attempt",
                "email": f"pe_{suffix}@upi-test.local",
                "username": f"pe_{suffix}",
                "password": f"Str0ng!Pass_{suffix}",
                "confirm_password": f"Str0ng!Pass_{suffix}",
                "accept_terms": True,
                "role": "admin",
            },
        )
        assert bad_reg.status_code == 422

        # Normal registration always sets role='analyst'
        good_reg = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Standard Analyst",
                "email": f"std_{suffix}@upi-test.local",
                "username": f"std_{suffix}",
                "password": f"Str0ng!Pass_{suffix}",
                "confirm_password": f"Str0ng!Pass_{suffix}",
                "accept_terms": True,
            },
        )
        assert good_reg.status_code == 201
        assert good_reg.json()["user"]["role"] == "analyst"
    app.dependency_overrides.clear()


# =====================================================================
# 3 & 4. RBAC Permissions (Admin / Analyst / Viewer) & Admin Governance
# =====================================================================


def test_03_rbac_role_enforcement_matrix(isolated_workspaces):
    app.dependency_overrides[get_db] = _override_db

    with (
        TestClient(app) as admin_client,
        TestClient(app) as analyst_client,
        TestClient(app) as viewer_client,
    ):
        admin_info = authenticate_test_client(admin_client, role="admin", verified=True)
        analyst_info = authenticate_test_client(analyst_client, role="analyst", verified=True)
        viewer_info = authenticate_test_client(viewer_client, role="viewer", verified=True)

        # Viewer: allowed read-only dashboards & catalogs
        assert viewer_client.get("/api/v1/analytics/summary").status_code == 200
        assert viewer_client.get("/api/v1/models").status_code == 200
        assert viewer_client.get("/api/v1/transactions").status_code == 200

        # Viewer: forbidden from inference, explain, upload, lab execution, or admin endpoints
        txn_payload = _sample_txn(f"TXN_VIEW_BLK_{uuid.uuid4().hex[:6]}")
        assert viewer_client.post("/api/v1/predict", json={"transaction": txn_payload}).status_code == 403
        assert (
            viewer_client.post(
                "/api/v1/predict/batch", json={"transactions": [txn_payload]}
            ).status_code
            == 403
        )
        assert viewer_client.post("/api/v1/explain", json={"transaction": txn_payload}).status_code == 403
        assert (
            viewer_client.post(
                "/api/v1/datasets/upload",
                files={"file": ("viewer_blocked.csv", _lab_csv_bytes(30), "text/csv")},
            ).status_code
            == 403
        )
        assert (
            viewer_client.post(
                "/api/v1/supervised/train",
                json={
                    "dataset_ref": "builtin:custom_80k_train",
                    "target_column": "Fraud_Label",
                    "model_ids": ["logistic_regression"],
                },
            ).status_code
            == 403
        )
        assert (
            viewer_client.post(
                "/api/v1/unsupervised/analyze",
                json={"dataset_ref": "builtin:custom_80k_train", "algo_id": "pca_reconstruction"},
            ).status_code
            == 403
        )
        assert viewer_client.get("/api/v1/auth/admin/users").status_code == 403

        # Analyst: forbidden from admin management & audit endpoints
        assert analyst_client.get("/api/v1/auth/admin/users").status_code == 403
        assert (
            analyst_client.patch(
                f"/api/v1/auth/admin/users/{viewer_info['user_id']}/role",
                json={"role": "admin"},
            ).status_code
            == 403
        )
        assert (
            analyst_client.patch(
                f"/api/v1/auth/admin/users/{viewer_info['user_id']}/status",
                json={"is_active": False},
            ).status_code
            == 403
        )
        assert analyst_client.get("/api/v1/auth/admin/recovery-requests").status_code == 403
        assert analyst_client.get("/api/v1/auth/admin/audit-logs").status_code == 403

        # Admin: user directory search, role change, self-protection, audit logs
        users_resp = admin_client.get(
            "/api/v1/auth/admin/users",
            params={"search": analyst_info["username"], "role": "analyst"},
        )
        assert users_resp.status_code == 200
        assert any(u["id"] == analyst_info["user_id"] for u in users_resp.json()["items"])

        # Admin cannot self-demote or self-deactivate
        assert (
            admin_client.patch(
                f"/api/v1/auth/admin/users/{admin_info['user_id']}/role",
                json={"role": "analyst"},
            ).status_code
            == 400
        )
        assert (
            admin_client.patch(
                f"/api/v1/auth/admin/users/{admin_info['user_id']}/status",
                json={"is_active": False},
            ).status_code
            == 400
        )

        # Admin promotes viewer -> analyst, verifying DB persistence + permission upgrade
        role_upd = admin_client.patch(
            f"/api/v1/auth/admin/users/{viewer_info['user_id']}/role",
            json={"role": "analyst", "reason": "Promoted for case review"},
        )
        assert role_upd.status_code == 200
        assert role_upd.json()["user"]["role"] == "analyst"

        # Now the promoted user can score a transaction!
        prom_txn = _sample_txn(f"TXN_PROMOTED_{uuid.uuid4().hex[:6]}")
        assert viewer_client.post("/api/v1/predict", json={"transaction": prom_txn}).status_code == 200

        # Audit logs contain recorded denied access & role change
        logs_resp = admin_client.get("/api/v1/auth/admin/audit-logs", params={"limit": 50})
        assert logs_resp.status_code == 200
        event_types = {e["event_type"] for e in logs_resp.json()["items"]}
        assert "ADMIN_ACCESS_DENIED" in event_types
        assert "ROLE_ACCESS_DENIED" in event_types
        assert "ADMIN_USER_ROLE_CHANGED" in event_types

    app.dependency_overrides.clear()


# =====================================================================
# 5. Strict Cross-User Isolation Across DB & Workspace Artifacts
# =====================================================================


def test_04_cross_user_isolation_across_transactions_alerts_datasets_and_labs(isolated_workspaces):
    app.dependency_overrides[get_db] = _override_db

    with (
        TestClient(app) as user_a,
        TestClient(app) as user_b,
        TestClient(app) as admin_client,
    ):
        a_info = authenticate_test_client(user_a, role="analyst", verified=True)
        b_info = authenticate_test_client(user_b, role="analyst", verified=True)
        authenticate_test_client(admin_client, role="admin", verified=True)

        # 1. User A creates a high-risk transaction (generating txn, prediction, and fraud alert)
        a_txn_id = f"TXN_ISOL_A_{uuid.uuid4().hex[:8].upper()}"
        pred_a = user_a.post(
            "/api/v1/predict",
            json={"transaction": _sample_txn(a_txn_id, high_risk=True)},
        )
        assert pred_a.status_code == 200

        a_txns = user_a.get("/api/v1/transactions").json()["transactions"]
        assert any(t["transaction_id"] == a_txn_id for t in a_txns)
        a_preds = user_a.get("/api/v1/predictions").json()["predictions"]
        a_pred_row = next(p for p in a_preds if p["transaction_id"] == a_txn_id)
        a_alerts = user_a.get("/api/v1/alerts").json()["alerts"]
        a_alert_row = next(al for al in a_alerts if al["transaction_id"] == a_txn_id)

        # User B MUST NOT see User A's records in list or access them by ID
        b_txns = user_b.get("/api/v1/transactions").json()["transactions"]
        assert all(t["transaction_id"] != a_txn_id for t in b_txns)
        b_preds = user_b.get("/api/v1/predictions").json()["predictions"]
        assert all(p["id"] != a_pred_row["id"] for p in b_preds)
        b_alerts = user_b.get("/api/v1/alerts").json()["alerts"]
        assert all(al["id"] != a_alert_row["id"] for al in b_alerts)

        assert user_b.get(f"/api/v1/transactions/{a_txn_id}").status_code == 403
        assert user_b.get(f"/api/v1/transactions/{a_txn_id}/explain").status_code == 403
        assert user_b.get(f"/api/v1/predictions/{a_pred_row['id']}").status_code == 403
        assert user_b.get(f"/api/v1/alerts/{a_alert_row['id']}").status_code == 403
        assert (
            user_b.patch(
                f"/api/v1/alerts/{a_alert_row['id']}",
                json={"alert_status": "RESOLVED", "notes": "Hijack attempt"},
            ).status_code
            == 403
        )
        # Transaction ID collision hijack on POST /predict or POST /predict/batch -> 403
        assert (
            user_b.post(
                "/api/v1/predict",
                json={"transaction": _sample_txn(a_txn_id, high_risk=False)},
            ).status_code
            == 403
        )
        assert (
            user_b.post(
                "/api/v1/predict/batch",
                json={"transactions": [_sample_txn(a_txn_id, high_risk=False)]},
            ).status_code
            == 403
        )

        # Admin CAN inspect User A's transaction & alert
        assert admin_client.get(f"/api/v1/transactions/{a_txn_id}").status_code == 200
        assert admin_client.get(f"/api/v1/alerts/{a_alert_row['id']}").status_code == 200

        # 2. Dataset Studio isolation
        up_a = user_a.post(
            "/api/v1/datasets/upload",
            files={"file": ("user_a_private.csv", _lab_csv_bytes(60), "text/csv")},
        )
        assert up_a.status_code == 200
        session_a = up_a.json()["overview"]["session_id"]

        assert any(s["session_id"] == session_a for s in user_a.get("/api/v1/datasets").json()["sessions"])
        assert all(s["session_id"] != session_a for s in user_b.get("/api/v1/datasets").json()["sessions"])
        assert user_b.get(f"/api/v1/datasets/{session_a}").status_code == 403
        assert user_b.get(f"/api/v1/datasets/{session_a}/preview").status_code == 403
        assert user_b.get(f"/api/v1/datasets/{session_a}/download").status_code == 403

        # User B cannot reference User A's Dataset Studio session in ML Labs
        assert (
            user_b.get(
                "/api/v1/supervised/datasets/inspect",
                params={"dataset_ref": f"session:{session_a}"},
            ).status_code
            == 403
        )
        assert (
            user_b.get(
                "/api/v1/unsupervised/datasets/inspect",
                params={"dataset_ref": f"session:{session_a}"},
            ).status_code
            == 403
        )

        # 3. Supervised & Unsupervised Lab run isolation
        sup_start = user_a.post(
            "/api/v1/supervised/train",
            json={
                "dataset_ref": f"session:{session_a}",
                "target_column": "Fraud_Label",
                "model_ids": ["logistic_regression"],
                "split_strategy": "stratified_random",
            },
        )
        assert sup_start.status_code == 200
        sup_run_a = sup_start.json()["run_id"]

        unsup_start = user_a.post(
            "/api/v1/unsupervised/analyze",
            json={
                "dataset_ref": f"session:{session_a}",
                "algo_id": "pca_reconstruction",
            },
        )
        assert unsup_start.status_code == 200
        unsup_run_a = unsup_start.json()["run_id"]

        for _ in range(60):
            s_stat = user_a.get(f"/api/v1/supervised/runs/{sup_run_a}").json()["status"]
            u_stat = user_a.get(f"/api/v1/unsupervised/runs/{unsup_run_a}").json()["status"]
            if s_stat in ("completed", "failed") and u_stat in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert all(r["run_id"] != sup_run_a for r in user_b.get("/api/v1/supervised/runs").json()["runs"])
        assert all(r["run_id"] != unsup_run_a for r in user_b.get("/api/v1/unsupervised/runs").json()["runs"])
        assert user_b.get(f"/api/v1/supervised/runs/{sup_run_a}").status_code == 403
        assert user_b.get(f"/api/v1/unsupervised/runs/{unsup_run_a}").status_code == 403
        assert user_b.get(f"/api/v1/unsupervised/runs/{unsup_run_a}/export").status_code == 403

        # Admin can read User A's runs & dataset session
        assert admin_client.get(f"/api/v1/datasets/{session_a}").status_code == 200
        assert admin_client.get(f"/api/v1/supervised/runs/{sup_run_a}").status_code == 200
        assert admin_client.get(f"/api/v1/unsupervised/runs/{unsup_run_a}").status_code == 200

        # DB persistence check: verify owner_user_id stored accurately
        with TestSessionLocal() as db:
            from src.backend.db.models.transaction import TransactionModel
            txn_row = db.query(TransactionModel).filter_by(transaction_id=a_txn_id).first()
            assert txn_row is not None
            assert txn_row.owner_user_id == a_info["user_id"]
            assert txn_row.owner_user_id != b_info["user_id"]

    app.dependency_overrides.clear()


# =====================================================================
# 6. Recovery Ownership + Deactivation Immediate Session Revocation
# =====================================================================


def test_05_recovery_ownership_and_disabled_account_session_revocation():
    app.dependency_overrides[get_db] = _override_db

    with (
        TestClient(app) as user_a,
        TestClient(app) as user_b,
        TestClient(app) as admin_client,
    ):
        a_info = authenticate_test_client(user_a, role="analyst", verified=True)
        authenticate_test_client(user_b, role="analyst", verified=True)
        authenticate_test_client(admin_client, role="admin", verified=True)

        # User A submits a recovery request
        rec_resp = user_a.post(
            "/api/v1/auth/recovery/lost-email",
            json={
                "username": a_info["username"],
                "contact_email": "backup@upi-test.local",
                "explanation": "Lost corporate mailbox credentials and need manual review.",
            },
        )
        assert rec_resp.status_code == 201

        a_my_reqs = user_a.get("/api/v1/auth/recovery/my-requests")
        assert a_my_reqs.status_code == 200
        assert len(a_my_reqs.json()["items"]) >= 1

        b_my_reqs = user_b.get("/api/v1/auth/recovery/my-requests")
        assert b_my_reqs.status_code == 200
        assert all(item["user_id"] != a_info["user_id"] for item in b_my_reqs.json()["items"])

        # Admin deactivates User A -> User A's active session is immediately revoked
        deact = admin_client.patch(
            f"/api/v1/auth/admin/users/{a_info['user_id']}/status",
            json={"is_active": False, "reason": "Suspected compromise during incident"},
        )
        assert deact.status_code == 200
        assert deact.json()["user"]["is_active"] is False

        with TestSessionLocal() as db:
            active_sess = (
                db.query(UserSessionModel)
                .filter(
                    UserSessionModel.user_id == a_info["user_id"],
                    UserSessionModel.revoked_at.is_(None),
                )
                .count()
            )
            assert active_sess == 0

        # Disabled User A cannot access protected routes with old cookies or log back in
        assert user_a.get("/api/v1/auth/me").status_code == 401
        assert user_a.get("/api/v1/transactions").status_code == 401
        login_blocked = user_a.post(
            "/api/v1/auth/login",
            json={
                "identifier": a_info["email"],
                "password": a_info["password"],
                "remember_me": False,
            },
        )
        assert login_blocked.status_code == 403

    app.dependency_overrides.clear()
