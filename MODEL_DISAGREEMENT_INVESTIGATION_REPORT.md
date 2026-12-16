# Model Disagreement Investigation Report

## 1. Existing Architecture Inspected
- **Batch Comparison Engine**: `src/backend/api/routes/batch.py` (`POST /api/v1/predict/batch/compare`), `src/backend/services/batch_service.py` (`compare_models_on_records`), and `src/backend/services/csv_feature_mapper.py` (93-feature `application_only` vs. 95-feature `combined` alignment).
- **Explainability Service**: `src/backend/services/explanation_service.py` (`_extract_shap_matrix_and_base`, `explain_persisted_transaction`) using `ModelRegistry` TreeExplainer instances.
- **Database & Auth**: `src/backend/db/models/batch_run.py`, `transaction.py`, `prediction.py`, `src/backend/middleware/auth.py` (`require_viewer_or_above`, `require_analyst_or_admin`, `principal_owner_id`, `is_admin_principal`).
- **Frontend**: `frontend/src/pages/BatchAnalysis.tsx`, `frontend/src/services/predictionService.ts`, `frontend/src/types/api.ts`, and shared dark AML components (`SectionCard`, `StatCard`, `DataTable`, `Badge`, `RiskBadge`, `Pagination`, `ErrorBanner`).

## 2. Root Design Decisions
- **Automatic Persistence on Comparison**: Running `POST /api/v1/predict/batch/compare` automatically persists `ModelDisagreementInvestigationModel` records for all disagreements (`LIGHTGBM_ONLY_FRAUD`, `CATBOOST_ONLY_FRAUD`) and `BOTH_FRAUD` cases, while recording `both_genuine_count` on `BatchAnalysisRunModel` so the investigation queue stays focused without losing the `Both models predicting genuine` KPI.
- **Duplicate Prevention**: Enforced via `UniqueConstraint("batch_id", "transaction_id", "owner_user_id", name="uq_disagreement_batch_txn_owner")` and pre-insert deduplication.
- **Configurable Risk Prioritisation** (`src/backend/core/config.py`):
  - `CRITICAL`: Both models predict `FRAUD`.
  - `HIGH`: One model predicts `FRAUD` with probability `>= DISAGREEMENT_HIGH_CONFIDENCE_THRESHOLD` (`0.80`).
  - `MEDIUM`: One model predicts `FRAUD` with probability `>= DISAGREEMENT_MODERATE_CONFIDENCE_THRESHOLD` (`0.40`).
  - `LOW`: Models disagree near their thresholds (`DISAGREEMENT_NEAR_THRESHOLD_MARGIN = 0.10`) or below `0.40` confidence.
- **Ground-Truth Separation**: `ground_truth_label` is only populated when the uploaded CSV explicitly contains `is_fraud` or `fraud_label`; model predictions never mutate `ground_truth_label`.

## 3. Files Created and Modified
### Created
- `src/backend/db/models/disagreement_investigation.py` — `ModelDisagreementInvestigationModel` and `DisagreementAuditLogModel`.
- `alembic/versions/h1c2d3e4f5a6_add_disagreement_investigations.py` — Reversible PostgreSQL migration (`h1c2d3e4f5a6`).
- `src/backend/schemas/disagreement.py` — Request/response schemas for queue, summary KPIs, detail dossier, dual-model SHAP explainability, status/priority updates, notes, and audit history.
- `src/backend/services/disagreement_service.py` — Investigation creation, priority classification, filtering, objective disagreement analysis, dual-model TreeSHAP, and immutable audit history.
- `src/backend/api/routes/disagreements.py` — Protected `/api/v1/disagreements` endpoints.
- `frontend/src/services/disagreementService.ts` — Typed API client for `/disagreements`.
- `frontend/src/components/batch/ModelDisagreementWorkspace.tsx` — Investigation dashboard (8 KPIs, 6 category/review filters, priority filter, search, table, and accessible detail drawer with A–F sections).
- `tests/test_disagreement_investigations.py` — Automated backend tests.

### Modified
- `src/backend/core/config.py` — Added configurable disagreement priority thresholds.
- `src/backend/db/models/__init__.py` — Exported new ORM models.
- `src/backend/api/router.py` — Registered `disagreements_router` behind `require_authenticated_principal`.
- `src/backend/schemas/prediction.py` & `src/backend/api/routes/batch.py` — Persisted disagreement investigations during `POST /api/v1/predict/batch/compare` and returned `batch_id`, `both_fraud_count`, `both_genuine_count`, and `investigations_created`.
- `frontend/src/types/api.ts`, `frontend/src/services/predictionService.ts`, and `frontend/src/pages/BatchAnalysis.tsx` — Integrated `ModelDisagreementWorkspace` into Batch Analysis.

## 4. Database Migration Details
- **Revision**: `h1c2d3e4f5a6_add_disagreement_investigations` (revises `g1b2c3d4e5f6`).
- **Tables**: `model_disagreement_investigations` and `disagreement_investigation_history` with foreign keys to `users.id`, composite uniqueness `(batch_id, transaction_id, owner_user_id)`, and indexes on `batch_id`, `owner_user_id`, `disagreement_category`, `investigation_priority`, `review_status`, and `created_at`.
- **Verified**: `python -m alembic upgrade head` -> `h1c2d3e4f5a6 (head)`.

## 5. API Endpoints
All routes are mounted under `/api/v1/disagreements`:
- `GET /api/v1/disagreements` — List investigations with filters (`batch_id`, `disagreement_category`, `priority`, `review_status`, `search`, `include_shared_demo`, `limit`, `offset`) + KPI summary.
- `GET /api/v1/disagreements/summary` — Return all 8 investigation KPIs.
- `GET /api/v1/disagreements/{investigation_id}` — Return transaction metadata, LightGBM & CatBoost predictions, objective disagreement analysis, and audit history.
- `GET /api/v1/disagreements/{investigation_id}/explain` — Compute dual-model TreeSHAP attributions and feature importance comparison from the persisted snapshot (or return an explicit unavailable state).
- `PATCH /api/v1/disagreements/{investigation_id}` — Update `review_status`, `investigation_priority`, and/or `analyst_notes` (`analyst`/`admin` only) and append audit log.
- `POST /api/v1/disagreements/{investigation_id}/notes` — Append analyst note (`analyst`/`admin` only) and record audit log.
- `GET /api/v1/disagreements/{investigation_id}/history` — Retrieve chronological audit history.

## 6. Frontend Functionality
- Added **Model Disagreement Investigation** section to `BatchAnalysis.tsx` via `ModelDisagreementWorkspace.tsx`.
- Displays all 8 KPIs, category/review/priority filters, search, priority badges, and an Escape-dismissible Investigation Detail Drawer with Transaction Info, LightGBM vs. CatBoost predictions, Objective Disagreement Analysis, Dual-Model SHAP table, Analyst Review Controls, and Audit History Timeline.

## 7. Security and Permission Controls
- Unauthenticated requests are rejected (`HTTP 401`).
- Read endpoints require `require_viewer_or_above`; mutation endpoints (`PATCH`, `POST .../notes`) require `require_analyst_or_admin` (`Viewer` receives `HTTP 403`).
- Private investigations (`visibility="PRIVATE"`) are strictly isolated by `owner_user_id` (`HTTP 403` on cross-user access); `SHARED_DEMO` investigations support opt-in read access (`include_shared_demo=true`); `Admin` has cross-user inspection access.

## 8. Test Results
- **Python Compilation** (`python -m compileall -q src tests simulation alembic`): **Passed** (`0` errors).
- **Full Backend Regression Suite** (16 active pytest suites including `tests/test_disagreement_investigations.py`): **115 passed, 0 failed** (40 warnings) in `79.24s`.
- **Frontend TypeScript & Build** (`npx tsc -b && npm run build`): **Passed** (`3,158` modules transformed, built in `4.79s`).

## 9. Known Limitations
- Local `npm run lint` (`oxlint`) remains blocked by Windows Application Control policy on `oxlint.win32-x64-msvc.node` (run in CI).
- Dual-model SHAP explainability requires a persisted `transaction_snapshot_json`; legacy or snapshot-less records cleanly report `available: false` without fabricating values.

## 10. Manual Testing Instructions
1. Start backend (`python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000 --reload`) and frontend (`Set-Location frontend; npm run dev`).
2. Sign in as an Analyst at `http://localhost:5173/login`.
3. Open **Batch Analysis**, upload a compatible UPI CSV, and click **Compare Both Models**.
4. Scroll to **Model Disagreement Investigation** to inspect the 8 KPIs, apply category/priority filters, click **Investigate** on any row, review the dual-model SHAP comparison, and update status/notes to verify the audit timeline updates.
