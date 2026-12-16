# Batch Analysis Improvements — Ownership, Shared Demo Workspace & Flexible CSV Processing

## 1. Root Cause of the Transaction Ownership Issue
1. **`transactions.transaction_id` Global Uniqueness + Sequential Client IDs**: In `frontend/src/pages/BatchAnalysis.tsx`, rows without a `transaction_id` column were assigned sequential deterministic IDs (`BATCH_TXN_0001`, `BATCH_TXN_0002`, ...).
2. **Global Ownership Rejection**: `PersistenceService.validate_transaction_ownership()` checked `TransactionModel.transaction_id.in_(submitted_ids)` globally and raised `HTTP 403` (`"Transaction 'BATCH_TXN_0001' is owned by another user account."`) whenever `txn.owner_user_id != owner_user_id`.
3. **Lack of Workspace/Visibility Separation**: There was no `batch_id`, `workspace_id`, `visibility` (`PRIVATE` / `SHARED_DEMO` / `SHARED`), or `analysis_user_id` column, so two different users could not independently score a shared synthetic demonstration dataset without colliding on `transactions.transaction_id` or overwriting each other's analysis.

## 2. Root Cause of the 47-Column Schema Restriction
1. **Hardcoded Frontend Header List**: `BatchAnalysis.tsx` hardcoded `REQUIRED_ML_HEADERS` (all 47 raw features) and rejected any CSV missing any exact header name with `"Schema mismatch: missing 47 required ML feature column(s)..."`.
2. **Rigid Payload & Preprocessing Expectations**: `POST /api/v1/predict/batch` validated every item against `TransactionPayload` (all 45/47 fields required) and `PreprocessingService` required exact canonical column names without alias normalization, extra-column filtering, or derived feature engineering.

## 3. Files Modified & Created
### Backend
- `src/backend/db/models/batch_run.py` *(created)* — `BatchAnalysisRunModel` (`batch_analysis_runs` table).
- `src/backend/db/models/transaction.py` — Added `batch_id`, `workspace_id`, `visibility`, `shared_with_user_ids`.
- `src/backend/db/models/prediction.py` — Added `analysis_user_id`, `batch_id`, `workspace_id`.
- `src/backend/db/models/fraud_alert.py` — Added `batch_id`.
- `src/backend/db/models/__init__.py` — Exported `BatchAnalysisRunModel`.
- `alembic/versions/g1b2c3d4e5f6_add_batch_runs_and_visibility.py` *(created)* — Non-destructive, reversible migration adding `batch_analysis_runs` and ownership/visibility columns + indexes.
- `src/backend/services/csv_feature_mapper.py` *(created)* — Flexible CSV parser, column normalizer, alias mapper, derived feature generator, row/type/null/duplicate validator, and exact Stage 4 matrix aligner.
- `src/backend/services/batch_service.py` — Extracted shared `_score_aligned_matrix`, added `predict_batch_from_records`, `high_risk_count`, and `critical_risk_count`.
- `src/backend/services/persistence_service.py` — Added `batch_id` generation (`BATCH_<UUID12>`), workspace/visibility-aware ownership validation (`PRIVATE`, `SHARED_DEMO`, `SHARED`), non-overwriting per-user predictions (`analysis_user_id`), and `BatchAnalysisRunModel` persistence.
- `src/backend/schemas/prediction.py` & `src/backend/schemas/database.py` — Added `CsvInspectionResponse`, `BatchRunSummaryItem`, `TransactionShareRequest`, and batch/workspace fields.
- `src/backend/api/routes/batch.py` — Added `POST /api/v1/predict/batch/inspect`, `POST /api/v1/predict/batch/upload`, `GET /api/v1/predict/batches`, and `GET /api/v1/predict/batch/template` while preserving `POST /api/v1/predict/batch`.
- `src/backend/api/routes/transactions.py` & `src/backend/api/routes/predictions_history.py` — Added `SHARED_DEMO` (opt-in listing via `include_shared_demo=true`, direct lookup by ID) & `SHARED` access rules, `analysis_user_id` scoping, and `POST /api/v1/transactions/{transaction_id}/share`.

### Frontend
- `frontend/src/types/api.ts` — Added `CsvInspectionResponse`, `workspace_id`, `visibility`, `batch_id`, `high_risk_count`, `critical_risk_count`.
- `frontend/src/services/predictionService.ts` — Added `inspectBatchCsv` and `uploadBatchCsv`.
- `frontend/src/pages/BatchAnalysis.tsx` — Added Workspace Mode selector (`Private Workspace` vs `Shared Demo Workspace`), server-backed CSV Processing Summary (rows, columns, valid/invalid, mapped, derived, ignored extra, missing essential fields), flexible CSV template download, and 6-card post-scoring summary.

### Tests
- `tests/auth_test_utils.py` — Added idempotent column checks for test DB schema.
- `tests/test_batch_ownership_and_csv.py` *(created)* — Automated ownership, shared demo, explicit sharing, flexible CSV, and ML parity tests.

## 4. Database Migration
- **Revision**: `g1b2c3d4e5f6_add_batch_runs_and_visibility` (revises `f8a2b3c4d5e6`), verified with `python -m alembic upgrade head`.
- **Reversible**: `downgrade()` cleanly drops all added indexes, foreign keys, columns, and `batch_analysis_runs`.

## 5. New Feature Mapping Architecture & How to Use It
1. **Column Normalization & Aliases**: Headers are normalized (`lowercase`, non-alphanumeric to `_`) and matched against `COLUMN_ALIASES` (e.g., `txn_id` -> `transaction_id`, `transaction_amount`/`txn_amount`/`transaction_value` -> `amount`, `txn_time` -> `timestamp`, `payment_channel` -> `channel`, `payer_bank` -> `sender_bank`, `payee_bank` -> `receiver_bank`, `os` -> `device_os`, `carrier` -> `sim_card_carrier`, `origin_state` -> `sender_state`). Ambiguous mappings are flagged rather than guessed.
2. **Extra Columns**: Unrelated CSV columns are safely ignored for ML inference (`ignored_columns`) and preserved in `raw_feature_snapshot["_extra_csv_columns"]` for audit.
3. **Supported Derived Features**: Automatically computed when prerequisite source columns exist:
   - From `timestamp`: `hour_of_day`, `day_of_week`, `step`
   - From `day_of_week` / `hour_of_day`: `is_weekend`, `is_nocturnal_transaction`
   - From `sender_bank` & `receiver_bank`: `is_interbank`
   - From `merchant_category`: `receiver_is_merchant`
   - From `amount` & history/balance: `amount_to_historical_avg_ratio`, `amount_to_historical_max_ratio`, `balance_utilization_ratio`
   - From geo distances: `is_unusual_location`
4. **Missing Essential Fields**: If required model source features cannot be mapped or derived, `can_score` is `false` and the UI/API lists each missing field and its exact resolution (e.g., switching to `optimized_lightgbm_app` if clearing-house telemetry is absent).
5. **Exact Model Alignment**: `align_records_to_model_matrix()` applies frozen Stage 4 `RobustScaler` medians/IQRs and categorical one-hot encoding, producing the exact 93 (`application_only`) or 95 (`combined`) feature columns in training order.

## 6. Supported Input Formats & Limitations
- **Supported**: `.csv` up to `25 MB` and `1,000` rows per batch; RFC 4180 quoted fields, UTF-8 BOM, variable column counts (`10`, `20`, `36`, `47`, `58`, `70+`), alternative column aliases, median imputation for nulls in non-amount numerical columns, and strict row-level error reporting for invalid types or `amount <= 0`.
- **Limitations**: Arbitrary CSVs missing non-derivable essential model features (e.g., 10-column minimal logs lacking behavioral/device/bank features) are not fabricated and cannot be scored until required source columns are supplied.

## 7. Verification Results
- **Python Compilation** (`python -m compileall -q src tests simulation alembic`): **Passed** (`0` errors).
- **Backend & ML Regression Suite** (14 active pytest suites, including `tests/test_batch_ownership_and_csv.py`): **107 passed, 0 failed** (34 deprecation/SHAP warnings) in `59.72s`.
- **Frontend TypeScript & Production Build** (`npx tsc -b && npm run build`): **Passed** (`3,156` modules transformed, built in `3.44s`).
- **Remaining Note**: Frontend `npm run lint` (`oxlint`) remains blocked locally by Windows Application Control policy on `oxlint.win32-x64-msvc.node` (run in CI before merging).
