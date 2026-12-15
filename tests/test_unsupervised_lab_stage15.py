"""
tests/test_unsupervised_lab_stage15.py — Step 4 Unsupervised Learning Lab Tests
===============================================================================
Tests label-free dataset discovery, sealed holdout blocking, strict Fraud_Label &
Fraud_Type quarantine, invariance of fitting to label presence/flipping, execution
of all 4 supported detectors (LOF, DBSCAN, PCA Reconstruction, One-Class SVM),
optional post-hoc diagnostic separation, and CSV export.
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
from src.backend.services.unsupervised_service import UnsupervisedService
from src.ml_lab.unsupervised_lab import UnsupervisedLabEngine
import src.backend.api.routes.datasets as datasets_route
import src.backend.api.routes.unsupervised as unsupervised_route
from tests.auth_test_utils import authenticate_test_client, make_test_db_override


def _build_unsupervised_csv_bytes(
    n_rows: int = 120,
    include_label: bool = False,
    flip_label: bool = False,
) -> bytes:
    rng = np.random.default_rng(7)
    base_ts = datetime(2025, 2, 1, 8, 0, 0)
    rows = []
    for i in range(n_rows):
        is_outlier = i in (5, 25, 60, 95)
        amt = float(rng.uniform(120000, 180000) if is_outlier else rng.uniform(250, 2800))
        vel = int(14 if is_outlier else rng.integers(0, 3))
        vpn = 1 if is_outlier else 0
        age = int(4 if is_outlier else rng.integers(250, 1200))
        row = {
            "Transaction_ID": f"TXN_UNS_{i:05d}",
            "Transaction_Timestamp": (base_ts + timedelta(minutes=15 * i)).strftime("%Y-%m-%d %H:%M:%S"),
            "Sender_ID": f"U_{i % 30:03d}",
            "Receiver_ID": f"M_{i % 20:03d}",
            "Transaction_Amount_INR": round(amt, 2),
            "Transactions_Last_1_Hour": vel,
            "Is_VPN_Used": vpn,
            "Account_Age_Days": age,
            "Last_Transaction_Gap_Minutes": 9999.0 if i % 12 == 0 else float(rng.uniform(10, 240)),
            "Transaction_Channel": "INTENT" if is_outlier else "QR_CODE",
        }
        if include_label:
            if flip_label:
                lbl = 1 if i in (0, 1, 2, 3) else 0
            else:
                lbl = 1 if is_outlier else 0
            row["Fraud_Label"] = lbl
            row["Fraud_Type"] = "MULE_BURST" if lbl == 1 else "NONE"
            row["Transaction_Status"] = "BLOCKED" if lbl == 1 else "COMPLETED"
        rows.append(row)
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


@pytest.fixture
def isolated_unsupervised_client(tmp_path, monkeypatch):
    ds_dir = tmp_path / "datasets"
    runs_dir = tmp_path / "unsupervised_runs"
    test_ds_svc = DatasetService(workspace_dir=ds_dir)
    test_engine = UnsupervisedLabEngine(datasets_workspace_dir=ds_dir, runs_dir=runs_dir)
    test_unsup_svc = UnsupervisedService(engine=test_engine)

    monkeypatch.setattr(datasets_route, "dataset_service", test_ds_svc)
    monkeypatch.setattr(unsupervised_route, "unsupervised_service", test_unsup_svc)
    app.dependency_overrides[get_db] = make_test_db_override()

    with TestClient(app) as client:
        authenticate_test_client(client)
        yield client, runs_dir
    app.dependency_overrides.clear()


def _poll_until_done(client: TestClient, run_id: str) -> dict:
    for _ in range(80):
        r = client.get(f"/api/v1/unsupervised/runs/{run_id}")
        assert r.status_code == 200
        body = r.json()
        if body["status"] in ("completed", "failed"):
            return body
        time.sleep(0.15)
    raise AssertionError("Timed out polling unsupervised run")


def test_unsupervised_catalog_unlabelled_discovery_and_holdout_block(isolated_unsupervised_client):
    client, _ = isolated_unsupervised_client

    # Upload an unlabelled CSV into Dataset Studio
    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("unlabelled_upi_stream.csv", _build_unsupervised_csv_bytes(120, include_label=False), "text/csv")},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["schema_classification"]["recommended_learning_mode"] == "unsupervised"
    sess_id = up_resp.json()["overview"]["session_id"]

    cat_resp = client.get("/api/v1/unsupervised/datasets")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()
    assert any(d["dataset_ref"] == f"session:{sess_id}" and d["has_binary_label"] is False for d in cat["datasets"])

    algo_ids = {a["algo_id"] for a in cat["algorithms"]}
    assert algo_ids == {"local_outlier_factor", "dbscan", "pca_reconstruction", "one_class_svm"}

    # Sealed holdouts must never appear and must be rejected if referenced
    hold_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("upi_fraud_demo_20k.csv", _build_unsupervised_csv_bytes(80, include_label=True), "text/csv")},
    )
    assert hold_resp.status_code == 200
    hold_sess = hold_resp.json()["overview"]["session_id"]

    insp_hold = client.get("/api/v1/unsupervised/datasets/inspect", params={"dataset_ref": f"session:{hold_sess}"})
    assert insp_hold.status_code == 400
    assert "sealed" in insp_hold.json()["error"]["message"].lower()


def test_unsupervised_label_quarantine_and_zero_label_fitting_invariance(isolated_unsupervised_client):
    client, _ = isolated_unsupervised_client

    up1 = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("labelled_a.csv", _build_unsupervised_csv_bytes(120, include_label=True, flip_label=False), "text/csv")},
    )
    up2 = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("labelled_flipped.csv", _build_unsupervised_csv_bytes(120, include_label=True, flip_label=True), "text/csv")},
    )
    assert up1.status_code == 200 and up2.status_code == 200
    s1 = up1.json()["overview"]["session_id"]
    s2 = up2.json()["overview"]["session_id"]

    insp = client.get("/api/v1/unsupervised/datasets/inspect", params={"dataset_ref": f"session:{s1}"}).json()
    allowed = set(insp["allowed_feature_columns"])
    quarantined = {q["column_name"] for q in insp["quarantined_columns"]}
    for forbidden in ("Fraud_Label", "Fraud_Type", "Transaction_Status", "Transaction_ID", "Sender_ID", "Transaction_Timestamp"):
        assert forbidden in quarantined
        assert forbidden not in allowed

    # Trying to force Fraud_Label or Fraud_Type into selected_features must return 400
    bad_req = client.post(
        "/api/v1/unsupervised/analyze",
        json={
            "dataset_ref": f"session:{s1}",
            "algo_id": "local_outlier_factor",
            "selected_features": ["Transaction_Amount_INR", "Fraud_Label"],
        },
    )
    assert bad_req.status_code == 400
    assert "Fraud_Label" in bad_req.json()["error"]["message"]

    # Run PCA reconstruction on labelled_a vs labelled_flipped: anomaly scores MUST be identical
    r1 = _poll_until_done(
        client,
        client.post(
            "/api/v1/unsupervised/analyze",
            json={"dataset_ref": f"session:{s1}", "algo_id": "pca_reconstruction", "contamination": 0.05},
        ).json()["run_id"],
    )
    r2 = _poll_until_done(
        client,
        client.post(
            "/api/v1/unsupervised/analyze",
            json={"dataset_ref": f"session:{s2}", "algo_id": "pca_reconstruction", "contamination": 0.05},
        ).json()["run_id"],
    )
    assert r1["status"] == "completed" and r2["status"] == "completed"
    res1, res2 = r1["result"], r2["result"]
    assert res1["used_labels_during_fit"] is False
    assert res1["anomaly_count"] == res2["anomaly_count"]
    assert res1["mean_anomaly_score"] == res2["mean_anomaly_score"]
    assert [t["raw_anomaly_score"] for t in res1["transactions"][:10]] == [
        t["raw_anomaly_score"] for t in res2["transactions"][:10]
    ]
    # Post-hoc diagnostic still reports label overlap transparently without altering scores
    assert res1["post_hoc_overlap"] is not None
    assert res1["post_hoc_overlap"]["flagged_true_fraud_overlap"] > res2["post_hoc_overlap"]["flagged_true_fraud_overlap"]


@pytest.mark.parametrize(
    "algo_id",
    ["local_outlier_factor", "dbscan", "pca_reconstruction", "one_class_svm"],
)
def test_all_supported_unsupervised_algorithms_and_csv_export(isolated_unsupervised_client, algo_id):
    client, _ = isolated_unsupervised_client

    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": (f"unsup_{algo_id}.csv", _build_unsupervised_csv_bytes(120, include_label=False), "text/csv")},
    )
    assert up.status_code == 200
    sess_id = up.json()["overview"]["session_id"]

    start = client.post(
        "/api/v1/unsupervised/analyze",
        json={
            "dataset_ref": f"session:{sess_id}",
            "algo_id": algo_id,
            "contamination": 0.05,
            "max_rows": 1000,
            "scaler_type": "robust",
        },
    )
    assert start.status_code == 200
    final = _poll_until_done(client, start.json()["run_id"])
    assert final["status"] == "completed", final.get("error_message")

    res = final["result"]
    assert res["rows_analyzed"] == 120
    assert res["anomaly_count"] >= 1
    assert res["used_labels_during_fit"] is False
    assert res["experimental_only"] is True
    assert res["production_registered"] is False
    assert sum(b["normal_count"] + b["anomaly_count"] for b in res["score_histogram"]) == 120
    assert len(res["scatter_points"]) == 120
    assert len(res["transactions"]) > 0
    assert res["transactions"][0]["primary_reason"]

    # Verify CSV export works and preserves row count without label leakage
    exp = client.get(f"/api/v1/unsupervised/runs/{res['run_id']}/export")
    assert exp.status_code == 200
    exported_df = pd.read_csv(io.StringIO(exp.text))
    assert len(exported_df) == 120
    assert "anomaly_score_0_to_100" in exported_df.columns
    assert "is_anomaly" in exported_df.columns
    assert "Fraud_Label" not in exported_df.columns

    # Verify production registry remains untouched at 6 models
    prod = client.get("/api/v1/models").json()
    assert prod["total_models_available"] == 6
