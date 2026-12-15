"""
services/supervised_service.py — Supervised Learning Lab Service (Phase 15 Step 3)
===================================================================================
Orchestrates safe dataset/target inspection, leakage pre-checks, asynchronous
background training execution, progress tracking, and run history retrieval.
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

from src.backend.core.logging_config import logger
from src.backend.schemas.supervised import (
    SupervisedCatalogResponse,
    SupervisedDatasetInspectResponse,
    SupervisedDatasetOption,
    SupervisedModelCatalogItem,
    SupervisedRunListResponse,
    SupervisedRunResult,
    SupervisedRunStatusResponse,
    SupervisedRunSummaryItem,
    SupervisedTrainRequest,
)
from src.ml_lab.supervised_lab import (
    ALL_POST_OUTCOME_LEAKAGE,
    EXPERIMENTAL_DISCLAIMER,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS_CATALOG,
    SupervisedLabEngine,
)


class SupervisedService:
    """Manages Supervised Learning Lab inspection and isolated experiment runs."""

    def __init__(self, engine: Optional[SupervisedLabEngine] = None):
        self.engine = engine or SupervisedLabEngine()
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._lock = threading.Lock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def get_catalog(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> SupervisedCatalogResponse:
        datasets = [
            SupervisedDatasetOption(**d)
            for d in self.engine.list_available_datasets(
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
        ]
        models = [SupervisedModelCatalogItem(**m) for m in SUPPORTED_MODELS_CATALOG]
        return SupervisedCatalogResponse(
            datasets=datasets,
            models=models,
            sealed_holdout_policy=(
                "Sealed evaluation holdouts (upi_fraud_demo_20k.csv, stage8_34k, and test/validation splits) "
                "are strictly blocked from training."
            ),
            disclaimer=EXPERIMENTAL_DISCLAIMER,
        )

    def inspect_dataset(
        self,
        dataset_ref: str,
        target_column: Optional[str] = None,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> SupervisedDatasetInspectResponse:
        try:
            data = self.engine.inspect_dataset(
                dataset_ref=dataset_ref,
                target_column=target_column,
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
            return SupervisedDatasetInspectResponse(**data)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _validate_request_sync(
        self,
        req: SupervisedTrainRequest,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> None:
        unknown = [m for m in req.model_ids if m not in SUPPORTED_MODEL_IDS]
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unsupported supervised model(s): {unknown}")

        try:
            inspection = self.engine.inspect_dataset(
                dataset_ref=req.dataset_ref,
                target_column=req.target_column,
                owner_user_id=owner_user_id,
                is_admin=is_admin,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not inspection["target_is_valid"]:
            raise HTTPException(status_code=400, detail=inspection["target_validation_message"])

        if req.selected_features is not None:
            if len(req.selected_features) == 0:
                raise HTTPException(status_code=400, detail="Select at least one input feature column.")
            quarantined_names = {q["column_name"] for q in inspection["quarantined_columns"]}
            forbidden = [
                c
                for c in req.selected_features
                if c == req.target_column
                or c in quarantined_names
                or c.strip().lower() in ALL_POST_OUTCOME_LEAKAGE
            ]
            if forbidden:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Leakage protection blocked forbidden column(s): {forbidden}. "
                        "Target labels, Fraud_Type/post-outcome fields, IDs, and raw timestamps cannot be features."
                    ),
                )
            unknown_feats = [
                c for c in req.selected_features if c not in set(inspection["allowed_feature_columns"])
            ]
            if unknown_feats:
                raise HTTPException(
                    status_code=400,
                    detail=f"Requested feature(s) not permitted or missing from dataset: {unknown_feats}",
                )

    def _run_worker(
        self,
        run_id: str,
        created_at: str,
        req: SupervisedTrainRequest,
        owner_user_id: Optional[int],
        is_admin: bool,
    ) -> None:
        def _update_progress(pct: int, stage: str, done_models: List[str]) -> None:
            with self._lock:
                if run_id in self._jobs:
                    self._jobs[run_id].update(
                        {
                            "status": "running",
                            "progress_pct": pct,
                            "current_stage": stage,
                            "completed_models": done_models,
                        }
                    )

        try:
            _update_progress(2, "Initializing isolated Supervised Lab session", [])
            result = self.engine.run_experiment(
                run_id=run_id,
                dataset_ref=req.dataset_ref,
                target_column=req.target_column,
                model_ids=req.model_ids,
                selected_features=req.selected_features,
                split_strategy=req.split_strategy,
                train_ratio=req.train_ratio,
                max_rows=req.max_rows,
                scaler_type=req.scaler_type,
                imbalance_strategy=req.imbalance_strategy,
                decision_threshold=req.decision_threshold,
                random_seed=req.random_seed,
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
                    "current_stage": "Experiment completed",
                    "completed_models": result["completed_models"],
                    "created_at": created_at,
                    "error_message": None,
                    "result": result,
                }
            logger.info(
                f"Supervised Lab run completed: run_id={run_id}, best={result['best_model_id']}, "
                f"models={len(result['models'])}"
            )
        except Exception as exc:
            logger.error(f"Supervised Lab run {run_id} failed: {exc}", exc_info=True)
            with self._lock:
                self._jobs[run_id] = {
                    "run_id": run_id,
                    "owner_user_id": owner_user_id,
                    "status": "failed",
                    "progress_pct": 100,
                    "current_stage": "Experiment failed",
                    "completed_models": [],
                    "created_at": created_at,
                    "error_message": str(exc),
                    "result": None,
                }

    def start_training(
        self,
        req: SupervisedTrainRequest,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> SupervisedRunStatusResponse:
        self._validate_request_sync(req, owner_user_id=owner_user_id, is_admin=is_admin)

        run_id = f"sup_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        created_at = datetime.now(timezone.utc).isoformat()

        initial_job = {
            "run_id": run_id,
            "owner_user_id": owner_user_id,
            "status": "queued",
            "progress_pct": 0,
            "current_stage": "Queued for leakage-checked preprocessing & training",
            "completed_models": [],
            "created_at": created_at,
            "error_message": None,
            "result": None,
        }
        with self._lock:
            self._jobs[run_id] = dict(initial_job)

        self._executor.submit(self._run_worker, run_id, created_at, req, owner_user_id, is_admin)
        return SupervisedRunStatusResponse(**{k: v for k, v in initial_job.items() if k != "owner_user_id"})

    def get_run_status(
        self,
        run_id: str,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> SupervisedRunStatusResponse:
        if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", run_id):
            raise HTTPException(status_code=400, detail="Invalid run_id.")

        with self._lock:
            job = self._jobs.get(run_id)
            if job:
                if not is_admin and job.get("owner_user_id") != owner_user_id:
                    raise HTTPException(status_code=403, detail="You do not have permission to access this supervised run.")
                payload = {k: v for k, v in job.items() if k != "owner_user_id"}
                if payload.get("result") is not None:
                    payload["result"] = SupervisedRunResult(**payload["result"])
                return SupervisedRunStatusResponse(**payload)

        runs_root = self.engine.runs_dir.resolve()
        run_dir = (self.engine.runs_dir / run_id).resolve()
        if run_dir.parent != runs_root or run_dir.is_symlink():
            raise HTTPException(status_code=400, detail="Invalid run path.")
        run_json = run_dir / "run_record.json"
        if not run_json.exists():
            raise HTTPException(status_code=404, detail=f"Supervised run '{run_id}' not found.")

        with run_json.open("r", encoding="utf-8") as fh:
            record = json.load(fh)
        if not is_admin and record.get("owner_user_id") != owner_user_id:
            raise HTTPException(status_code=403, detail="You do not have permission to access this supervised run.")
        return SupervisedRunStatusResponse(
            run_id=record["run_id"],
            status="completed",
            progress_pct=100,
            current_stage="Experiment completed",
            completed_models=record.get("completed_models", []),
            created_at=record.get("created_at", ""),
            error_message=None,
            result=SupervisedRunResult(**record),
        )

    def list_runs(
        self,
        owner_user_id: Optional[int] = None,
        is_admin: bool = True,
    ) -> SupervisedRunListResponse:
        runs: List[SupervisedRunSummaryItem] = []
        if not self.engine.runs_dir.exists():
            return SupervisedRunListResponse(total=0, runs=[])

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
                best_pr = max((m["metrics"]["pr_auc"] for m in rec.get("models", [])), default=0.0)
                runs.append(
                    SupervisedRunSummaryItem(
                        run_id=rec["run_id"],
                        dataset_name=rec["dataset_name"],
                        target_column=rec["target_column"],
                        split_strategy=rec["split_strategy"],
                        train_rows=rec["train_rows"],
                        test_rows=rec["test_rows"],
                        best_model_name=rec["best_model_name"],
                        best_pr_auc=best_pr,
                        model_count=len(rec.get("models", [])),
                        created_at=rec.get("created_at", ""),
                    )
                )
            except Exception:
                continue

        runs.sort(key=lambda r: r.created_at, reverse=True)
        return SupervisedRunListResponse(total=len(runs), runs=runs)


supervised_service = SupervisedService()
