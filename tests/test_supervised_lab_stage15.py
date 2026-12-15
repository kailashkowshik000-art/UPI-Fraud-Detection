"""
tests/test_supervised_lab_stage15.py — Step 3 Supervised Learning Lab Tests
===========================================================================
Tests Dataset Studio session discovery, sealed holdout blocking, leakage column
quarantine (Fraud_Type, Transaction_Status, IDs, timestamps), binary target validation,
train-only preprocessing, chronological splitting, and 5-model training/evaluation.
"""

import io
import time
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.db.dependencies import get_db
from src.backend.services.dataset_service import DatasetService
from src.backend.services.supervised_service import SupervisedService
from src.ml_lab.supervised_lab import SupervisedLabEngine, is_sealed_holdout_name
import src.backend.api.routes.datasets as datasets_route
import src.backend.api.routes.supervised as supervised_route
from tests.auth_test_utils import authenticate_test_client, make_test_db_override


def _build_labelled_csv_bytes(n_rows: int = 320, include_leakage: bool = True) -> bytes:
    rng = np.random.default_rng(42)
    base_ts = datetime(2025, 1, 1, 0, 0, 0)
    rows = []
    for i in range(n_rows):
        is_fraud = 1 if (i % 8 == 0) else 0
        amt = float(rng.uniform(45000, 95000) if is_fraud else rng.uniform(120, 4500))
        vel = int(rng.integers(4, 10) if is_fraud else rng.integers(0, 2))
        is_vpn = 1 if (is_fraud and i % 16 == 0) else 0
        row = {
            "Transaction_ID": f"TXN_SUP_{i:05d}",
            "Transaction_Timestamp": (base_ts + timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S"),
            "Sender_ID": f"U_{i % 40:03d}",
            "Receiver_ID": f"M_{i % 25:03d}",
            "Transaction_Amount_INR": round(amt, 2),
            "Transactions_Last_1_Hour": vel,
            "Is_VPN_Used": is_vpn,
            "Account_Age_Days": int(15 if is_fraud else 420),
            "Last_Transaction_Gap_Minutes": 9999.0 if i % 10 == 0 else float(rng.uniform(5, 300)),
            "Transaction_Channel": "APP_PAY" if is_fraud else "QR_CODE",
            "Fraud_Label": is_fraud,
        }
        if include_leakage:
            row["Fraud_Type"] = "ATO_LEAK" if is_fraud else "NONE"
            row["Transaction_Status"] = "BLOCKED_POST_TXN" if is_fraud else "SETTLED"
        rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture
def isolated_lab_client(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    runs_dir = tmp_path / "supervised_runs"
    test_ds_svc = DatasetService(workspace_dir=ds_dir)
    test_engine = SupervisedLabEngine(datasets_workspace_dir=ds_dir, runs_dir=runs_dir)
    test_sup_svc = SupervisedService(engine=test_engine)

    monkeypatch.setattr(datasets_route, "dataset_service", test_ds_svc)
    monkeypatch.setattr(supervised_route, "supervised_service", test_sup_svc)
    app.dependency_overrides[get_db] = make_test_db_override()

    with TestClient(app) as client:
        authenticate_test_client(client)
        yield client, runs_dir
    app.dependency_overrides.clear()


def test_sealed_holdouts_excluded_and_blocked(isolated_lab_client):
    client, _ = isolated_lab_client

    cat_resp = client.get("/api/v1/supervised/datasets")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()

    model_ids = {m["model_id"] for m in cat["models"]}
    assert model_ids == {
        "logistic_regression",
        "decision_tree",
        "lightgbm",
        "xgboost",
        "catboost",
    }

    refs_and_names = " ".join(f"{d['dataset_ref']} {d['name']}" for d in cat["datasets"]).lower()
    for forbidden in ("upi_fraud_demo_20k", "stage8_34k", "test.csv", "validation.csv"):
        assert forbidden not in refs_and_names

    # Uploading a holdout-named CSV into Dataset Studio must still be blocked in Supervised Lab
    assert is_sealed_holdout_name("upi_fraud_demo_20k.csv")
    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("upi_fraud_demo_20k.csv", _build_labelled_csv_bytes(120), "text/csv")},
    )
    assert up_resp.status_code == 200
    holdout_session_id = up_resp.json()["overview"]["session_id"]

    inspect_resp = client.get(
        "/api/v1/supervised/datasets/inspect",
        params={"dataset_ref": f"session:{holdout_session_id}"},
    )
    assert inspect_resp.status_code == 400
    assert "sealed" in inspect_resp.json()["error"]["message"].lower()


def test_leakage_quarantine_and_invalid_target_rejection(isolated_lab_client):
    client, _ = isolated_lab_client

    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("clean_train_lab.csv", _build_labelled_csv_bytes(200), "text/csv")},
    )
    assert up_resp.status_code == 200
    session_id = up_resp.json()["overview"]["session_id"]

    # Verify new GET /api/v1/datasets session listing integrates cleanly
    list_resp = client.get("/api/v1/datasets")
    assert list_resp.status_code == 200
    assert any(s["session_id"] == session_id for s in list_resp.json()["sessions"])

    inspect_resp = client.get(
        "/api/v1/supervised/datasets/inspect",
        params={"dataset_ref": f"session:{session_id}"},
    )
    assert inspect_resp.status_code == 200
    insp = inspect_resp.json()

    assert insp["selected_target_column"] == "Fraud_Label"
    assert insp["target_is_valid"] is True
    assert insp["chronological_split_available"] is True

    allowed = set(insp["allowed_feature_columns"])
    quarantined = {q["column_name"] for q in insp["quarantined_columns"]}
    for leak_col in ("Fraud_Type", "Transaction_Status", "Transaction_ID", "Sender_ID", "Transaction_Timestamp"):
        assert leak_col in quarantined
        assert leak_col not in allowed

    # Attempting to force Fraud_Type into selected_features must return 400
    bad_feat_resp = client.post(
        "/api/v1/supervised/train",
        json={
            "dataset_ref": f"session:{session_id}",
            "target_column": "Fraud_Label",
            "model_ids": ["logistic_regression"],
            "selected_features": ["Transaction_Amount_INR", "Fraud_Type"],
        },
    )
    assert bad_feat_resp.status_code == 400
    assert "Fraud_Type" in bad_feat_resp.json()["error"]["message"]

    # Attempting to use Fraud_Type as target_column must return 400
    bad_target_resp = client.post(
        "/api/v1/supervised/train",
        json={
            "dataset_ref": f"session:{session_id}",
            "target_column": "Fraud_Type",
            "model_ids": ["logistic_regression"],
        },
    )
    assert bad_target_resp.status_code == 400


def test_supervised_training_5_models_chronological_and_isolated(isolated_lab_client):
    client, runs_dir = isolated_lab_client

    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("upi_supervised_sample.csv", _build_labelled_csv_bytes(320), "text/csv")},
    )
    assert up_resp.status_code == 200
    session_id = up_resp.json()["overview"]["session_id"]

    start_resp = client.post(
        "/api/v1/supervised/train",
        json={
            "dataset_ref": f"session:{session_id}",
            "target_column": "Fraud_Label",
            "model_ids": [
                "logistic_regression",
                "decision_tree",
                "lightgbm",
                "xgboost",
                "catboost",
            ],
            "split_strategy": "chronological",
            "train_ratio": 0.75,
            "scaler_type": "robust",
            "imbalance_strategy": "balanced_weights",
            "decision_threshold": 0.50,
            "random_seed": 42,
        },
    )
    assert start_resp.status_code == 200
    run_id = start_resp.json()["run_id"]

    final_status = None
    for _ in range(80):
        poll = client.get(f"/api/v1/supervised/runs/{run_id}")
        assert poll.status_code == 200
        body = poll.json()
        if body["status"] in ("completed", "failed"):
            final_status = body
            break
        time.sleep(0.25)

    assert final_status is not None
    assert final_status["status"] == "completed", final_status.get("error_message")
    res = final_status["result"]

    assert res["split_strategy"] == "chronological"
    assert res["train_rows"] == 240
    assert res["test_rows"] == 80
    assert "240 rows" in res["preprocessor_fit_scope"]
    assert res["experimental_only"] is True
    assert res["production_registered"] is False
    assert "Fraud_Type" not in res["selected_raw_features"]
    assert "Transaction_Status" not in res["selected_raw_features"]
    assert len(res["models"]) == 5

    for m in res["models"]:
        assert m["experimental_model"] is True
        assert m["production_registered"] is False
        cm = m["confusion_matrix"]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 80
        assert 0.0 <= m["metrics"]["pr_auc"] <= 1.0
        assert 0.0 <= m["metrics"]["roc_auc"] <= 1.0
        assert len(m["roc_curve"]) >= 2
        assert len(m["pr_curve"]) >= 2
        assert m["plain_english_summary"]
        assert (runs_dir / run_id / "models" / f"{m['model_id']}.pkl").exists()

    # Verify experimental runs appear in history and production /api/v1/models stays untouched at 6
    runs_resp = client.get("/api/v1/supervised/runs")
    assert runs_resp.status_code == 200
    assert any(r["run_id"] == run_id for r in runs_resp.json()["runs"])

    prod_models_resp = client.get("/api/v1/models")
    assert prod_models_resp.status_code == 200
    assert prod_models_resp.json()["total_models_available"] == 6
