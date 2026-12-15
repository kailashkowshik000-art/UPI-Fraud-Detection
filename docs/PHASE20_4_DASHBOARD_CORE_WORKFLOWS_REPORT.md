# Phase 20.4 Dashboard & Core Workflows Redesign Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 8, 2026  
**Scope:** End-to-End UX Polish, Shared Scoring Architecture, RFC 4180 CSV Parsing, Honest Query Semantics, and Accessibility Alignment Across Dashboard, Dataset Studio, Fraud Detection, Batch Analysis, and Transactions

---

## 1. Pages Improved

1. **Dashboard** — [`frontend/src/pages/Dashboard.tsx`](frontend/src/pages/Dashboard.tsx) (`/`, `/dashboard`, `/dashboard#transaction-network`)
2. **Dataset Studio** — [`frontend/src/pages/DatasetManagement.tsx`](frontend/src/pages/DatasetManagement.tsx) (`/datasets`)
3. **Fraud Detection** — [`frontend/src/pages/FraudDetection.tsx`](frontend/src/pages/FraudDetection.tsx) (`/predict`, `/detect`)
4. **Batch Analysis** — [`frontend/src/pages/BatchAnalysis.tsx`](frontend/src/pages/BatchAnalysis.tsx) (`/batch`)
5. **Transactions** — [`frontend/src/pages/Transactions.tsx`](frontend/src/pages/Transactions.tsx) (`/transactions`)

---

## 2. Components Reused

Across all five redesigned views, the existing Phase 20.2–20.3 shared design system and domain components were directly reused without rebuilding primitives:

- Layout & Headers: `PageHeader`, `SectionCard`
- Inputs, Actions & Feedback: `Button`, `ToastProvider` (`useToast`), `ErrorBanner`, `EmptyState`
- Telemetry & Status: `StatCard`, `Badge`, `RiskBadge`, `AlertStatusBadge`
- Structured Data & Loading: `DataTable`, `Pagination`, `LoadingSpinner`, `SkeletonMetricCard`, `SkeletonCard`, `SkeletonTable`, `SkeletonChart`
- Specialized Intelligence Views: `TransactionNetworkContainer`, `HumanExplanationCard`
- Unified API Error Extraction: `extractErrorMessage` (`frontend/src/services/api.ts`)

---

## 3. Components & Utilities Created

- [`frontend/src/components/predict/TransactionScoringWorkspace.tsx`](frontend/src/components/predict/TransactionScoringWorkspace.tsx) — Shared single-transaction prediction workspace consumed by both `Dashboard` (`mode="embedded"`) and `FraudDetection` (`mode="standalone"`). Eliminates duplicated 47-feature form logic, provides plain-English field descriptions and inline validation, preserves frozen thresholds (`t* = 0.1600` LightGBM / `t* = 0.9500` CatBoost), surfaces the classification policy guide, renders `HumanExplanationCard`, and keeps calibrated probabilities strictly separate from raw SHAP log-odds.
- [`frontend/src/utils/csvParser.ts`](frontend/src/utils/csvParser.ts) — RFC 4180 compliant CSV parser (`parseCsvRecords`, `parseCsvText`) and serializer (`escapeCsvCell`) supporting quoted values, commas inside quotes, escaped double quotes (`""`), embedded newlines inside quoted fields, empty fields, UTF-8 BOM stripping, and per-row structural mismatch tracking.

---

## 4. Dashboard Improvements

- **KPI Strip (6 Cards, Strictly Database-Backed via `/analytics/summary`):** Total Transactions, Genuine Transactions, Fraudulent Transactions, Fraud Rate (`%`), High-Risk Transactions (`HIGH + CRITICAL`), and Open Fraud Alerts (`resolved_alerts` subtitle). Zero hardcoded or invented statistics.
- **Quick Actions Bar:** Functional actions for **Run Fraud Detection** (`/predict`), **Upload Dataset** (`/datasets`), **Open Investigations** (`/investigations`), **View Fraud Alerts** (`/alerts`), and **Explore 3D Network** (smooth scroll to `#transaction-network`). Upload and detection quick actions automatically hide for `viewer` accounts.
- **Transaction Activity Visualizations:**
  - *Transaction Volume & Fraud Trend Over Time:* Chronological stacked `BarChart` (Genuine vs. Fraudulent volume) and `LineChart` (Period Fraud Rate `%`) computed strictly from PostgreSQL `visibleTransactions` and `predictions`, honoring the active Dashboard date window (`24H` switches buckets to hourly; wider windows use daily buckets).
  - *Risk Severity Distribution & UPI Channels:* `PieChart` of `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` risk tiers alongside stacked Genuine vs. Fraudulent `BarChart` per observed UPI channel.
- **Recent Suspicious Activity & Alert Queue:** Unified `DataTable` displaying Transaction ID, Sender → Receiver, Amount (`₹`), Risk Level (`RiskBadge`), Prediction (`FRAUD` / `GENUINE` + calibrated probability), Timestamp, and live Investigation Status (`AlertStatusBadge`), with toggleable `Suspicious & Flagged` vs `All Recent` filter tabs and 1-click navigation to `/investigations/:id`.
- **Reviewer Metric Glossary & Static Benchmark Separation:** Plain-English cards explaining **PR-AUC**, **Fraud Rate & Operating Threshold (`t*`)**, **Recall**, and **Platt Scaling vs. SHAP (Log-Odds)** alongside clearly separated frozen Stage 8 offline holdout benchmarks.
- **3D Transaction Network & Embedded Scoring:** Preserved `#transaction-network` hash target/navigation and embedded `TransactionScoringWorkspace` with live SHAP margin decomposition chart (`Local Explainability Decomposition (Raw Log-Odds)`), cleanly replaced by the Read-Only Viewer notice card for `viewer` accounts.

---

## 5. Dataset Studio Improvements

- **Clear 4-Step Visual Workflow Indicator & Status Badge:** Tracks `Initial Upload` → `Uploading CSV` / `Processing & Cleaning` → `Cleaning Complete · Download Ready` → `Downloaded` (plus `Validation Failed` error banner + toast state).
- **Saved Isolated Sessions Selector:** Fetches caller-permitted sessions via `datasetService.listSessions()` so users can reopen previously audited datasets (`getSummary`) in one click.
- **Explicit Schema Pipeline Isolation:** Clearly explains and badges the three isolated pipelines without mixing preprocessing: `synthetic_2026_47_features` (47 features), `custom_80k_20k_38_columns` (38 columns), and `generic_csv`.
- **Audit Metrics, Logs & Tabbed Previews:** Surfaces original vs. cleaned rows, duplicates removed, ID conflicts flagged, missing/invalid cells (`before → after`, structural vs. critical), standardized cells, target validation, quarantined/eligible columns, and cleaning operations alongside tabbed `Side-by-Side`, `Cleaned Dataset Preview`, `Raw Dataset Preview`, and `Before/After Column Stats` tables using shared `Pagination` and CSV export toasts.

---

## 6. Fraud Detection Improvements

- Replaced inline duplicated form logic in `FraudDetection.tsx` with `PageHeader` + `TransactionScoringWorkspace` (`mode="standalone"`).
- Grouped transaction inputs into four logical panels (`Core Transaction & Entity Tracking`, `Sender Account, Balance & Velocity`, `Receiver & Clearing-House Telemetry`, `Device Trust, Network & Geographic Velocity`) with field-level helper text and range validation.
- **Classification Policy & SHAP Margin Separation Guide:** Explains exact backend rules (`src/backend/services/prediction_service.py`):
  - **GENUINE (LOW RISK):** `p_cal < 5.0%` (`0.05`)
  - **SUSPICIOUS (MEDIUM RISK):** `5.0% <= p_cal < t*` (`0.1600` App-Only / `0.9500` Combined; binary prediction remains `GENUINE`)
  - **HIGH RISK (FRAUD):** `t* <= p_cal < 80.0%` (flagging fraud alerts)
  - **FRAUD (CRITICAL):** `p_cal >= 80.0%` (and `>= t*`)
- Explicitly separates Platt-calibrated probabilities (`%`) from raw SHAP attribution values (`φ` in log-odds space: `f(x) = φ₀ + ∑φⱼ`).
- Verified HTML5 `step="any"` on fractional `[0, 1]` inputs (`balance_utilization_ratio`, `ip_reputation_score`) so all presets (`ATO Attack F01`, `Mule Sweep F08`, `Collect Phish F02`, `Benign QR`) submit smoothly whether collapsible groups are open or closed.

---

## 7. Batch Analysis Improvements

- **RFC 4180 CSV Parsing (`parseCsvText`):** Replaced naive `.split(',')` parsing with state-machine RFC 4180 parsing supporting quoted fields, embedded commas, escaped quotes `""`, embedded newlines in quoted cells, empty fields, and UTF-8 BOM handling.
- **Explicit Validation & Limit Handling (No Silent Row Dropping):** Validates headers against all 47 required raw schema features, reports structural column mismatches and invalid numeric fields per row number (with `[transaction_id]` label when present) in the `CSV Validation Diagnostics` banner, and enforces the actual backend `max_length = 1000` API cap transparently rather than silently truncating at `500`.
- **Results Ledger & RFC 4180 Export:** Displays summary `StatCard` metrics (`Total Scored`, `Flagged Fraud` + prevalence `%`, `Genuine Cleared`, `High / Critical Risk`, `Batch Latency`), filterable/searchable `DataTable` + `Pagination`, expandable `HumanExplanationCard` explanations (`Why Flagged?`), direct investigation links, and properly escaped CSV download (`escapeCsvCell`).

---

## 8. Transactions Page Improvements

- **Backend Contract Verification (`src/backend/api/routes/transactions.py`):** Verified `GET /api/v1/transactions` accepts `limit` (`1..100`), `offset`, `sender_id` (exact), `receiver_id` (exact), `transaction_status`, `min_amount`, and `max_amount`, and does **not** implement global substring `search`. Meanwhile, `GET /api/v1/transactions/{transaction_id}` performs exact global Transaction ID retrieval across permitted records.
- **Honest Server Queries + Direct Lookup + Explicit Page Filter:**
  - Wired **Exact Sender ID**, **Exact Receiver ID**, **Min ₹**, and **Max ₹** directly as server-side queries with `Apply Server Filters` / `Reset` (resetting `offset = 0`).
  - Added a dedicated **Exact Transaction ID Lookup** form querying `GET /api/v1/transactions/{transaction_id}` across all permitted database pages.
  - Clearly labeled the quick table filter `"Filter current N page rows..."` with helper text stating substring search filters only the 15 loaded rows on the current page.
- **Accessible Quick Detail Modal:** Upgraded quick view modal to `createPortal(..., document.body)` with `role="dialog"`, `aria-modal="true"`, `aria-labelledby`, `Escape` and backdrop dismissal, `#root` `inert` masking, `Tab` focus trapping, and focus restoration.

---

## 9. API Compatibility

All UI enhancements strictly preserve existing FastAPI endpoints and Pydantic schemas:
- `/api/v1/analytics/summary`
- `/api/v1/transactions`, `/api/v1/transactions/{transaction_id}`
- `/api/v1/predictions`, `/api/v1/predict`, `/api/v1/predict/batch`, `/api/v1/explain`
- `/api/v1/alerts`
- `/api/v1/datasets`, `/api/v1/datasets/upload`, `/api/v1/datasets/{id}`, `/api/v1/datasets/{id}/preview`, `/api/v1/datasets/{id}/download`

No backend API routes, request schemas, response fields, or authentication/RBAC middlewares were changed.

---

## 10. Data Integrity Checks

- **Zero Fabricated Metrics or Predictions:** Dashboard KPIs and charts compute strictly from live PostgreSQL query results (`summary`, `transactions`, `predictions`, `alerts`); offline holdout benchmarks remain clearly labeled static Stage 8 reference evaluations.
- **Frozen Model Artifacts & Thresholds Intact:** App-Only LightGBM (`t* = 0.1600`, 93 engineered features) and Combined CatBoost (`t* = 0.9500`, 95 features) remain completely untouched.
- **SHAP Interpretation Preserved:** All SHAP charts and explanations retain raw additive log-odds units (`φ`), never converted into percentages or linear probability deltas.
- **Schema Isolation & No Silent Imputation:** Dataset Studio continues to separate `synthetic_2026_47_features`, `custom_80k_20k_38_columns`, and `generic_csv`, highlighting critical nulls and duplicate conflicts without fabricating values.

---

## 11. Test & Build Results

| Check | Command | Exit Code | Observed Result |
| --- | --- | --- | --- |
| TypeScript | `npx tsc -b` | `0` | Passed cleanly with zero type errors (re-run after final edit) |
| Linter | `npm run lint` (`oxlint`) | `0` | `Found 44 warnings and 0 errors` (re-run after final edit) |
| Production Bundle | `npm run build` (`vite build`) | `0` | `✓ 3136 modules transformed`, `✓ built in 4.44s` (re-run after final edit) |
| Frontend Unit Tests | `Get-ChildItem -Recurse frontend\src -Include "*.test.*","*.spec.*"` | `0` | `0` frontend test files exist in repository |
| Backend Regression Suites | `python -m pytest tests/test_datasets_stage15.py tests/test_explanations_stage15.py tests/test_integration_e2e.py tests/test_rbac_isolation_phase18.py -q` | `0` | `28 passed, 15 warnings in 25.18s` |

---

## 12. Browser Verification

Verified live against FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`):

- **Analyst (`p20analyst`) E2E Core Workflows (`1440x900`):**
  - *Dashboard:* Verified 6 KPI cards (`Total Transactions`, `Genuine Transactions`, `Fraudulent Transactions`, `Fraud Rate`, `High-Risk Transactions`, `Open Fraud Alerts`), all 5 Quick Actions + `#transaction-network` scroll, volume/trend/risk/channel charts, Metric Glossary, Recent Suspicious Activity table, and embedded scoring (`TXN_CMD_700200`, HTTP `200`, `CRITICAL` `99.93%`, `f(x) = 8.3577 log-odds`, `HumanExplanationCard`, and TreeSHAP chart).
  - *Dataset Studio:* Uploaded `phase20_4_dataset_sample.csv` (`5 → 4` rows, `1` exact duplicate removed, `1` missing cell flagged, `generic_csv` detected, `is_fraud` `VALID_BINARY_SUPERVISED`), inspected all preview/stats tabs, and verified `cleaned_phase20_4_dataset_sample.csv` download.
  - *Fraud Detection:* Initial test uncovered an HTML5 `step="0.05"` constraint block when `Group 02` was expanded; fixed to `step="any"` on `Balance Utilization` and `IP Risk Score`, then re-verified with both `Group 02` and `Group 04` expanded (`aria-expanded="true"`) across `ATO Attack (F01)` (`TXN_F01_488358`, HTTP `200`, `CRITICAL`), `Mule Sweep (F08)` (`TXN_F08_496085`, CatBoost HTTP `200`, `CRITICAL`), and `Collect Phish (F02)` (`TXN_F02_504482`, HTTP `200`, `CRITICAL`) — zero validation errors.
  - *Batch Analysis:* Uploaded `phase20_4_batch_rfc4180.csv`; verified RFC 4180 handling of `"TXN_RFC_""QUOTED"",1"` (`GENUINE`, `LOW`), invalid row flagging (`Row 3: amount must be > 0`), `Score 3 Transactions` HTTP `200` (`3` scored, `1` fraud `33.3%`, `79.6 ms`), verdict filter, expandable `Why Flagged?` `HumanExplanationCard`, and CSV export.
  - *Transactions:* Verified server-side filter (`Min ₹ = 50000` -> `3` records; `Reset` -> `5` records), `Exact Transaction ID Lookup` (`TXN_RFC_FRAUD_2`, `[role="dialog"][aria-modal="true"]` open & `Escape` close), and loaded-page filter (`5 → 1`).
- **Role-Based Permissions (`1440x900`):**
  - *Viewer (`p20viewer`):* Confirmed Read-Only Viewer card on Dashboard, hidden `Run Fraud Detection` / `Upload Dataset` Quick Actions, hidden `Score New Transaction` on `/transactions`, and `RoleGuard` redirect to `/unauthorized` (`HTTP 403`) on `/predict`, `/batch`, and `/datasets`.
  - *Admin (`p18admin`):* Confirmed full access across `/dashboard` (103 total transactions, 296 evaluations, 20.27% fraud rate, 52 open alerts), `/datasets`, `/predict`, `/batch`, and `/transactions` (`HTTP 200`).
- **Responsive Viewports (`1024x768` & `390x844`):**
  - Verified `/dashboard`, `/datasets`, `/predict`, `/batch`, and `/transactions` at both `1024x768` (`1018.4px <= 1024`) and `390x844` (`384.8px <= 390`) with `0` horizontal page overflow, `0` clipped controls, `0` console errors, and `0` unexpected HTTP `>= 400` responses (only initial unauthenticated `GET /api/v1/auth/me -> 401` on `/login`).

---

## 13. Remaining Issues (Queued for Phase 20.5)

1. **Secondary Workspace & Admin Modules:** `Investigations.tsx`, `Alerts.tsx` (summary/table design system alignment), `SupervisedLab.tsx`, `UnsupervisedLab.tsx`, `Explainability.tsx`, `ModelAnalytics.tsx`, `PaymentInstruments.tsx`, `SystemStatus.tsx`, and `AdminDashboardPage.tsx` (`UserManagementPanel`, `UserProfile`) remain queued for Phase 20.5 polish and `ConfirmDialog` adoption.
2. **Backend Partial-Text Transaction Search (Out of Phase 20.4 Scope):** Substring search on `/transactions` intentionally filters only the active page slice because `GET /api/v1/transactions` accepts exact `sender_id` / `receiver_id` / status / amount filters rather than partial-match search; expanding backend query semantics remains optional for a future API phase.
3. **Validation Diagnostic ID Verification on Batch Re-Upload:** The diagnostic message improvement adding `[transaction_id]` prefix inside `rowIssues` was compiled cleanly in `BatchAnalysis.tsx` (`tsc -b`, `oxlint`, `vite build`) after the Batch file upload browser step; existing row-number validation diagnostic behavior was observed prior to adding the ID prefix.
