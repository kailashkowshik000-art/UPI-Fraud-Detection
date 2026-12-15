"""
services/unsupervised_service.py — Unsupervised Learning Lab Service (Step 4)
=============================================================================
Manages safe dataset/feature inspection, label-free quarantine validation,
asynchronous anomaly detection execution, live progress polling, and CSV export.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException

from src.backend.core.logging_config import logger
from src.backend.schemas.unsupervised import (
    SkippedAlgorithmNote,
    UnsupervisedAlgorithmItem,
    UnsupervisedAnalyzeRequest,
    UnsupervisedCatalogResponse,
    UnsupervisedDatasetInspectResponse,
    UnsupervisedDatasetOption,
    UnsupervisedRunListResponse,
    UnsupervisedRunResult,
    UnsupervisedRunStatusResponse,
    UnsupervisedRunSummaryItem,
)
from src.ml_lab.unsupervised_lab import (
    SKIPPED_ALGORITHMS_NOTES,
    SUPPORTED_UNSUPERVISED_ALGORITHMS,
    SUPPORTED_UNSUPERVISED_IDS,
    UNSUPERVISED_DISCLAIMER,
    UnsupervisedLabEngine,
)


class UnsupervisedService:
    """Orchestrates isolated Unsupervised Learning Lab analysis runs."""

    def __init__(self, engine: Optional[UnsupervisedLabEngine] = None):
        self.engine = engine or UnsupervisedLabEngine()
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def get_catalog(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> UnsupervisedCatalogResponse:
        datasets = [
            UnsupervisedDatasetOption(**d)
            for d in self.engine.list_available_datasets(
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
        ]
        algorithms = [UnsupervisedAlgorithmItem(**a) for a in SUPPORTED_UNSUPERVISED_ALGORITHMS]
        skipped = [SkippedAlgorithmNote(**s) for s in SKIPPED_ALGORITHMS_NOTES]
        return UnsupervisedCatalogResponse(
            datasets=datasets,
            algorithms=algorithms,
            skipped_algorithms=skipped,
            sealed_holdout_policy=(
                "Sealed evaluation holdouts (upi_fraud_demo_20k.csv, stage8_34k, test/validation CSVs) "
                "are strictly blocked from analysis."
            ),
            disclaimer=UNSUPERVISED_DISCLAIMER,
        )

    def inspect_dataset(
        self,
        dataset_ref: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> UnsupervisedDatasetInspectResponse:
        try:
            data = self.engine.inspect_dataset(
                dataset_ref=dataset_ref,
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
            return UnsupervisedDatasetInspectResponse(**data)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _validate_request_sync(
        self,
        req: UnsupervisedAnalyzeRequest,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> None:
        if req.algo_id not in SUPPORTED_UNSUPERVISED_IDS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported unsupervised algorithm '{req.algo_id}'. Supported: {sorted(SUPPORTED_UNSUPERVISED_IDS)}",
            )

        try:
            inspection = self.engine.inspect_dataset(
                dataset_ref=req.dataset_ref,
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.selected_features is not None:
            if len(req.selected_features) == 0:
                raise HTTPException(status_code=400, detail="Select at least one input feature column.")
            quarantined_names = {q["column_name"] for q in inspection["quarantined_columns"]}
            forbidden = [c for c in req.selected_features if c in quarantined_names]
            if forbidden:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupervised leakage guard blocked forbidden column(s): {forbidden}. "
                        "Labels (Fraud_Label/is_fraud), Fraud_Type, post-outcome fields, IDs, and timestamps cannot be fitted."
                    ),
                )
            unknown = [
                c for c in req.selected_features if c not in set(inspection["allowed_feature_columns"])
            ]
            if unknown:
                raise HTTPException(
                    status_code=400,
                    detail=f"Requested feature(s) missing or constant in dataset: {unknown}",
                )

    def _run_worker(
        self,
        run_id: str,
        created_at: str,
        req: UnsupervisedAnalyzeRequest,
        owner_user_id: Optional[int],
        is_admin: bool,
    ) -> None:
        def _update_progress(pct: int, stage: str) -> None:
            with self._lock:
                if run_id in self._jobs:
                    self._jobs[run_id].update(
                        {
                            "status": "running",
                            "progress_pct": pct,
                            "current_stage": stage,
                        }
                    )

        try:
            _update_progress(2, "Initializing label-free anomaly analysis")
            result = self.engine.run_analysis(
                run_id=run_id,
                dataset_ref=req.dataset_ref,
                algo_id=req.algo_id,
                selected_features=req.selected_features,
                contamination=req.contamination,
                max_rows=req.max_rows,
                scaler_type=req.scaler_type,
                n_neighbors=req.n_neighbors,
                dbscan_min_samples=req.dbscan_min_samples,
                dbscan_eps=req.dbscan_eps,
                include_post_hoc_evaluation=req.include_post_hoc_evaluation,
                progress_cb=_update_progress,
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
            result["created_at"] = created_at
            result["owner_user_id"] = owner_user_id
            run_json_path = self.engine.runs_dir / run_id / "run_record.json"
            with run_json_path.open("w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2)

            with self._lock:
                self._jobs[run_id] = {
                    "run_id": run_id,
                    "owner_user_id": owner_user_id,
                    "status": "completed",
                    "progress_pct": 100,
                    "current_stage": "Anomaly analysis completed",
                    "created_at": created_at,
                    "error_message": None,
                    "result": result,
                }
            logger.info(
                f"Unsupervised Lab run completed: run_id={run_id}, algo={req.algo_id}, "
                f"rows={result['rows_analyzed']}, anomalies={result['anomaly_count']}"
            )
        except Exception as exc:
            logger.error(f"Unsupervised Lab run {run_id} failed: {exc}", exc_info=True)
            with self._lock:
                self._jobs[run_id] = {
                    "run_id": run_id,
                    "owner_user_id": owner_user_id,
                    "status": "failed",
                    "progress_pct": 100,
                    "current_stage": "Analysis failed",
                    "created_at": created_at,
                    "error_message": str(exc),
                    "result": None,
                }

    def start_analysis(
        self,
        req: UnsupervisedAnalyzeRequest,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> UnsupervisedRunStatusResponse:
        self._validate_request_sync(req, owner_user_id=owner_user_id, is_admin=is_admin)

        run_id = f"unsup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()

        initial_job = {
            "run_id": run_id,
            "owner_user_id": owner_user_id,
            "status": "queued",
            "progress_pct": 0,
            "current_stage": "Queued for label-free preprocessing & anomaly detection",
            "created_at": created_at,
            "error_message": None,
            "result": None,
        }
        with self._lock:
            self._jobs[run_id] = dict(initial_job)

        self._executor.submit(self._run_worker, run_id, created_at, req, owner_user_id, is_admin)
        return UnsupervisedRunStatusResponse(**{k: v for k, v in initial_job.items() if k != "owner_user_id"})

    def get_run_status(
        self,
        run_id: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> UnsupervisedRunStatusResponse:
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id.")

        with self._lock:
            job = self._jobs.get(run_id)
            if job:
                if not is_admin and job.get("owner_user_id") != owner_user_id:
                    raise HTTPException(status_code=403, detail="You do not have permission to access this unsupervised run.")
                payload = {k: v for k, v in job.items() if k != "owner_user_id"}
                if payload.get("result") is not None:
                    payload["result"] = UnsupervisedRunResult(**payload["result"])
                return UnsupervisedRunStatusResponse(**payload)

        runs_root = self.engine.runs_dir.resolve()
        run_dir = (self.engine.runs_dir / run_id).resolve()
        if run_dir.parent != runs_root or run_dir.is_symlink():
            raise HTTPException(status_code=400, detail="Invalid run path.")
        run_json = run_dir / "run_record.json"
        if not run_json.exists():
            raise HTTPException(status_code=404, detail=f"Unsupervised run '{run_id}' not found.")

        with run_json.open("r", encoding="utf-8") as fh:
            record = json.load(fh)
        if not is_admin and record.get("owner_user_id") != owner_user_id:
            raise HTTPException(status_code=403, detail="You do not have permission to access this unsupervised run.")
        return UnsupervisedRunStatusResponse(
            run_id=record["run_id"],
            status="completed",
            progress_pct=100,
            current_stage="Anomaly analysis completed",
            created_at=record.get("created_at", ""),
            error_message=None,
            result=UnsupervisedRunResult(**record),
        )

    def list_runs(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> UnsupervisedRunListResponse:
        runs = []
        if not self.engine.runs_dir.exists():
            return UnsupervisedRunListResponse(total=0, runs=[])

        for entry in self.engine.runs_dir.iterdir():
            if not entry.is_dir():
                continue
            rfile = entry / "run_record.json"
            if not rfile.exists():
                continue
            try:
                with rfile.open("r", encoding="utf-8") as fh:
                    rec = json.load(fh)
                if not is_admin and rec.get("owner_user_id") != owner_user_id:
                    continue
                runs.append(
                    UnsupervisedRunSummaryItem(
                        run_id=rec["run_id"],
                        dataset_name=rec["dataset_name"],
                        algo_id=rec["algo_id"],
                        algo_name=rec["algo_name"],
                        rows_analyzed=rec["rows_analyzed"],
                        anomaly_count=rec["anomaly_count"],
                        anomaly_rate_pct=rec["anomaly_rate_pct"],
                        created_at=rec.get("created_at", ""),
                    )
                )
            except Exception:
                continue

        runs.sort(key=lambda r: r.created_at, reverse=True)
        return UnsupervisedRunListResponse(total=len(runs), runs=runs)

    def get_export_csv_info(
        self,
        run_id: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> Tuple[Path, str]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id.")
        runs_root = self.engine.runs_dir.resolve()
        run_dir = (self.engine.runs_dir / run_id).resolve()
        if run_dir.parent != runs_root or run_dir.is_symlink():
            raise HTTPException(status_code=400, detail="Invalid run path.")
        run_json = run_dir / "run_record.json"
        if not run_json.exists():
            raise HTTPException(status_code=404, detail=f"Unsupervised run '{run_id}' not found.")
        with run_json.open("r", encoding="utf-8") as fh:
            record = json.load(fh)
        if not is_admin and record.get("owner_user_id") != owner_user_id:
            raise HTTPException(status_code=403, detail="You do not have permission to export this unsupervised run.")
        csv_path = run_dir / "anomaly_results.csv"
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail=f"Export CSV not found for run '{run_id}'.")
        return csv_path, f"{run_id}_anomaly_results.csv"


unsupervised_service = UnsupervisedService()
