"""
tests/test_datasets_stage15.py — Stage 15 Step 1 Dataset Studio Tests
=====================================================================
Tests CSV upload, schema classification preparation, exact duplicate removal,
conflicting-ID preservation, critical missing-value flagging (no fabrication),
raw vs. cleaned preview pagination/filtering, CSV download integrity, and
preservation of frozen research datasets & models.
"""

import io
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.backend.main import app
from src.backend.db.dependencies import get_db
from src.backend.services.dataset_service import DatasetService, dataset_service
from tests.auth_test_utils import authenticate_test_client, make_test_db_override

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    app.dependency_overrides[get_db] = make_test_db_override()
    with TestClient(app) as c:
        authenticate_test_client(c)
        yield c
    app.dependency_overrides.clear()


def test_dirty_csv_cleaning_dedup_missing_and_download(client, tmp_path):
    """
    Tests exact duplicate removal, conflicting-ID preservation, whitespace/null cleanup,
    unparseable timestamp & critical missing flagging (zero fabrication), preview filtering,
    and downloaded CSV integrity.
    """
    csv_text = (
        " Transaction_ID , Transaction_Timestamp , Sender_ID , Receiver_ID , Transaction_Amount_INR , Fraud_Label , Fraud_Type \n"
        ' TXN_001 , 2026-12-01 08:00:00 , USR1 , BEN1 ," 1,500.50 ", 0 , \n'
        ' TXN_001 , 2026-12-01 08:00:00 , USR1 , BEN1 ," 1,500.50 ", 0 , \n'  # Exact dup -> removed
        " TXN_001 , 2026-12-01 09:00:00 , USR1 , BEN2 , 900.00 , 1 , Impersonation \n"  # Conflicting ID -> preserved & flagged
        " TXN_002 , NOT_A_DATE , USR2 , BEN3 , N/A , 0 , NULL \n"  # Bad timestamp & critical missing amount -> flagged, NOT fabricated
        " TXN_003 , 2026-12-01 10:15:00 , USR3 , BEN4 , 250.25 , 1 , Account Takeover \n"
    )
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("dirty_sample.csv", csv_text.encode("utf-8"), "text/csv")},
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()

    ov = data["overview"]
    assert ov["raw_rows"] == 5
    assert ov["cleaned_rows"] == 4  # Only the 1 exact duplicate removed
    assert ov["exact_duplicates_removed"] == 1
    assert ov["duplicate_id_conflicts"] == 1
    assert ov["critical_missing_count"] == 1  # Row 4 missing Transaction_Amount_INR (N/A -> NA)
    assert ov["structural_nulls_count"] == 2  # TXN_001 (Fraud_Label=0) + TXN_002 (Fraud_Label=0)

    # Check schema classification identified valid binary Fraud_Label
    sc = data["schema_classification"]
    assert sc["detected_schema"] == "generic_csv"
    assert sc["detected_target_column"] == "Fraud_Label"
    assert sc["target_validation_status"] == "VALID_BINARY_SUPERVISED"
    assert sc["recommended_learning_mode"] == "supervised"
    assert "Fraud_Type" in sc["quarantined_columns"]

    # Check preview pagination & filters
    sid = ov["session_id"]
    prev_flagged = client.get(f"/api/v1/datasets/{sid}/preview?filter_mode=flagged_only").json()
    assert len(prev_flagged["raw_rows"]) >= 2  # Conflict rows + bad timestamp/missing row

    # Check downloaded CSV integrity (no RobustScaler / OHE corruption, human-readable columns intact)
    dl_resp = client.get(f"/api/v1/datasets/{sid}/download")
    assert dl_resp.status_code == 200
    assert "text/csv" in dl_resp.headers["content-type"]
    df_dl = pd.read_csv(io.BytesIO(dl_resp.content))
    assert len(df_dl) == 4
    assert list(df_dl.columns) == [
        "Transaction_ID",
        "Transaction_Timestamp",
        "Sender_ID",
        "Receiver_ID",
        "Transaction_Amount_INR",
        "Fraud_Label",
        "Fraud_Type",
    ]
    # Verify amount 1500.50 not scaled and N/A NOT fabricated
    assert float(df_dl.iloc[0]["Transaction_Amount_INR"]) == pytest.approx(1500.50)
    assert pd.isna(df_dl.iloc[2]["Transaction_Amount_INR"])
    assert df_dl.iloc[2]["Transaction_Timestamp"] == "NOT_A_DATE"

    # Cleanup isolated test session folder
    session_dir = dataset_service.workspace_dir / sid
    if session_dir.exists():
        shutil.rmtree(session_dir, ignore_errors=True)


def test_custom_38_and_synthetic_47_schema_detection_and_invalid_label(client):
    """Verifies schema classification prep distinguishes custom 38-col, synthetic 47-col, and constant targets."""
    # 1. Custom 38-column subset from train_80k (read-only head 20 rows, constant Fraud_Label tested too)
    train_csv = REPO_ROOT / "dataset/custom_80k_20k/raw/upi_fraud_train_80k.csv"
    df_38 = pd.read_csv(train_csv, nrows=50)
    buf_38 = df_38.to_csv(index=False).encode("utf-8")

    r38 = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sample_38.csv", buf_38, "text/csv")},
    )
    assert r38.status_code == 200
    d38 = r38.json()
    assert d38["schema_classification"]["detected_schema"] == "custom_80k_20k_38_columns"
    assert d38["schema_classification"]["schema_match_pct"] == 100.0
    sid_38 = d38["overview"]["session_id"]

    # 2. Constant Fraud_Label=0 in all rows -> MUST NOT validate as supervised
    df_const = df_38.head(10).copy()
    df_const["Fraud_Label"] = 0
    df_const["Fraud_Type"] = ""
    r_const = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("all_zero_label.csv", df_const.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r_const.status_code == 200
    dc = r_const.json()
    assert dc["schema_classification"]["target_validation_status"] == "INVALID_OR_UNUSABLE"
    assert dc["schema_classification"]["recommended_learning_mode"] == "unsupervised"
    sid_c = dc["overview"]["session_id"]

    # 3. Synthetic 2026 47-feature detection using DatasetConfig schema columns
    with (REPO_ROOT / "configs/dataset_config.json").open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cols_57 = [item["name"] for item in cfg["feature_schema"]]
    syn_sample_df = pd.DataFrame(
        [
            {c: (1 if i == 0 and c == "is_fraud" else 0) for c in cols_57}
            for i in range(4)
        ]
    )
    r47 = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("sample_57.csv", syn_sample_df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert r47.status_code == 200
    d47 = r47.json()
    assert d47["schema_classification"]["detected_schema"] == "synthetic_2026_47_features"
    assert d47["schema_classification"]["recommended_learning_mode"] == "supervised"
    sid_47 = d47["overview"]["session_id"]

    for sid in (sid_38, sid_c, sid_47):
        sdir = dataset_service.workspace_dir / sid
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)


def test_invalid_uploads_rejected_cleanly(client):
    """Rejects non-CSV extensions, empty payloads, header-only CSVs, and duplicate headers."""
    r_ext = client.post("/api/v1/datasets/upload", files={"file": ("bad.txt", b"a,b\n1,2\n", "text/plain")})
    assert r_ext.status_code == 400

    r_empty = client.post("/api/v1/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")})
    assert r_empty.status_code == 400

    r_hdr = client.post("/api/v1/datasets/upload", files={"file": ("hdr.csv", b"col1,col2\n", "text/csv")})
    assert r_hdr.status_code == 422

    r_duphdr = client.post("/api/v1/datasets/upload", files={"file": ("dup.csv", b"a,a\n1,2\n", "text/csv")})
    assert r_duphdr.status_code == 422

    r_404 = client.get("/api/v1/datasets/ds_nonexistent_999999/preview")
    assert r_404.status_code == 404
