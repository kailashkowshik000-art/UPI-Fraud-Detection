# Phase 20.5B – Fraud Investigation Experience Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 10, 2026  
**Scope:** End-to-End Enhancement of the Investigations Workspace, Fraud Alerts Management, Structured Incident Dossier (Sections A–E), and Evidence-Linked Analyst Recommendations.

---

## 1. Existing Functionality Inspected

Before modifying code, we audited the full investigation and alert stack:

- **Frontend Pages & Components:**
  - `frontend/src/pages/Investigations.tsx` — Had a narrow left transaction rail (`recentTxns.slice(0, 35)`) and inline dossier panels without KPI cards, searchable/filterable/paginated case table, dedicated `Investigation Timeline`, structured `Related Entities` cards, or separated `Observed Facts vs. Model Inference vs. Suggested Actions` recommendations.
  - `frontend/src/pages/Alerts.tsx` — Had custom inline table/pagination markup and `4` KPIs (`Total Incidents`, `Pending Review`, `Under Investigation`, `Resolved / Cleared`) computed on the loaded page without severity KPIs, joined prediction risk scores in the alerts table, quick `Resolve` confirmation dialogs, or `ToastProvider` feedback. Already implemented accessible portal dialog semantics (`role="dialog"`, `aria-modal="true"`, focus trap, `#root` `inert`, `Escape` closure).
  - `frontend/src/components/explain/HumanExplanationCard.tsx`, `frontend/src/components/network/TransactionNetworkContainer.tsx`, and Phase 20.2 shared UI primitives (`PageHeader`, `SectionCard`, `Button`, `DataTable`, `Pagination`, `ConfirmDialog`, `ToastProvider`, `Skeleton*`, `Badge`, `StatCard`, `ErrorBanner`).
- **Backend Endpoints & Database Schemas:**
  - `src/backend/api/routes/transactions.py` (`GET /api/v1/transactions`, `GET /api/v1/transactions/{transaction_id}`, `GET /api/v1/transactions/{transaction_id}/explain`) — Enforces owner-scoped isolation (or full view for Admins) and `SNAPSHOT_UNAVAILABLE` protection for legacy records.
  - `src/backend/api/routes/alerts.py` (`GET /api/v1/alerts`, `GET /api/v1/alerts/{alert_id}`, `PATCH /api/v1/alerts/{alert_id}`) — Enforces `require_viewer_or_above` on reads, `require_analyst_or_admin` on mutations, owner verification, valid status transitions (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`), and `SystemLogModel` `ALERT_STATUS_UPDATED` audit logging. Verified `FraudAlertModel` uses `owner_user_id` isolation without a separate `assigned_analyst` display column.

---

## 2. Features Improved

1. **Investigations Workspace (`/investigations`, `/investigations/:transactionId`):**
   - Added 5 PostgreSQL-backed investigation KPI `StatCard`s: **Total Investigations**, **Open Investigations**, **Under Investigation**, **Resolved Investigations**, and **Critical Investigations**.
   - Replaced the basic left sidebar rail with a full-width, searchable, filterable, paginated **Active Cases & Recent Evaluations** `DataTable` (`Transaction ID`, `Sender`, `Receiver`, `Amount`, `Risk Score`, `Severity`, `Investigation Status`, `Created Date`, `Inspect`) plus exact TxID direct lookup in `PageHeader`.
   - Omitted an invented `Assigned Analyst` column because PostgreSQL stores `owner_user_id` isolation metadata rather than an assignee user directory.
   - Wired row selection smoothly into the comprehensive **Incident Dossier** below.
2. **Comprehensive Incident Dossier (`IncidentDossier.tsx`):**
   - **Section A — Transaction Overview:** Displays verified ledger fields (`Transaction ID`, `Amount`, `Timestamp`, `Sender`, `Receiver`, `Channel / Type`, `Transaction Status`) and non-sensitive UPI Payment Rail classification (`Zero PIN/CVV/OTP Stored`).
   - **Section B — Risk Assessment:** Presents Platt-calibrated Fraud Probability (`%`), Risk Classification (`RiskBadge`), Model Name & Configuration, and Decision Threshold (`t* = 0.1600` / `0.9500`), explicitly separated from Raw Margin (`log-odds`).
   - **Section C — Explainable AI Evidence:** Model switcher (`LightGBM App` vs `CatBoost Combined`), `<HumanExplanationCard />` preserving `SNAPSHOT_UNAVAILABLE` handling cleanly without fabricating legacy snapshots, and an expandable **Technical Model Explanation (TreeSHAP Log-Odds)** panel showing exact additivity (`f(x) = φ₀ + ∑φᵢ`), horizontal bar chart, **Positive Risk Drivers (`+φ`)**, and **Negative Trust Anchors (`-φ`)**.
   - **Section D — Related Entities:** Derives actual **Related Sender**, **Related Receiver**, and **Related Merchants** summaries via `buildLiveNetworkGraph`, renders the interactive ego-network (`TransactionNetworkContainer`), provides a clickable **Other Connected Transactions** `DataTable`, and offers direct links to `/network` and `/dashboard#transaction-network`.
   - **Section E — Investigation Timeline:** Constructs an authentic chronological timeline from actual PostgreSQL timestamps (`Transaction Recorded`, `ML Risk Evaluation`, `Fraud Alert Triggered`, and `Alert Status Transitions`) with a clean empty state when no events exist.
   - **Alert Disposition Workflow:** Audit notes + status transition controls (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`), requiring `<ConfirmDialog />` for final closures (`RESOLVED`, `FALSE_POSITIVE`), `ToastProvider` feedback, and read-only gating for `Viewer` accounts.
3. **Fraud Alerts Management (`/alerts`):**
   - Added 5 PostgreSQL KPI cards (**Critical Alerts**, **High-Risk Alerts**, **Medium-Risk Alerts**, **Open Alerts**, **Resolved Alerts**), showing actual PostgreSQL counts (`0` when no Medium alerts exist).
   - Upgraded alerts table to shared `DataTable` + `Pagination`, adding linked **Risk Score** (`%` from `/predictions`) alongside severity, status, description, logged timestamp, `Investigate`, `Triage / Edit`, and quick `Resolve` actions.
   - Upgraded **Incident Dossier Modal** and quick-resolve triggers with `<ConfirmDialog />` confirmation for `RESOLVED` and `FALSE_POSITIVE` actions (avoiding dual `#root` `inert` collisions by closing/restoring modal focus cleanly around confirmation) and `ToastProvider` notifications.

---

## 3. Components Created & Modified

| Action | File | Summary |
| :--- | :--- | :--- |
| **Created** | `frontend/src/components/investigations/AnalystRecommendations.tsx` | Evidence-linked recommendation engine separating `Observed Fact`, `Model-Generated Inference (Unverified)`, and `Suggested Analyst Action` strictly from actual features/alerts. |
| **Created** | `frontend/src/components/investigations/IncidentDossier.tsx` | Structured Sections A–E Incident Dossier + `<AnalystRecommendations />` + `<ConfirmDialog />`-guarded alert resolution controls. |
| **Modified** | `frontend/src/pages/Investigations.tsx` | Redesigned with `PageHeader`, 5 investigation KPIs, searchable/filterable/paginated case `DataTable`, direct exact TxID lookup, and live `<IncidentDossier />`. |
| **Modified** | `frontend/src/pages/Alerts.tsx` | Redesigned with `PageHeader`, 5 severity/status KPIs, linked prediction Risk Score column, `DataTable` + `Pagination`, `<ConfirmDialog />` resolution guard, and `ToastProvider` notifications. |

---

## 4. API Integration

- Preserved 100% of existing FastAPI endpoints, Pydantic contracts, frozen ML artifacts (`t* = 0.1600`, `t* = 0.9500`), TreeSHAP computations, and database schemas without backend modification:
  - `GET /api/v1/transactions` & `GET /api/v1/transactions/{transaction_id}`
  - `GET /api/v1/transactions/{transaction_id}/explain`
  - `GET /api/v1/predictions`
  - `GET /api/v1/alerts` & `PATCH /api/v1/alerts/{alert_id}`

---

## 5. Evidence & Recommendation Logic

`AnalystRecommendations.tsx` guarantees zero fabricated transaction claims or false accusations:
- When a TreeSHAP `ExplanationResponse` is available, each finding maps strictly from actual `human_readable_reasons` (`raw_field`, `raw_value`, `shap_attribution`, `reason`) and `recommended_actions`, labeled explicitly with:
  1. **Observed Fact** (database `raw_field = raw_value` and amount/transaction ID),
  2. **Model-Generated Inference (Unverified)** (human explanation + signed SHAP `φ` log-odds value),
  3. **Suggested Analyst Action** (e.g., verify amount deviation, inspect velocity burst, review receiver age/fan-in links, inspect timing/device anomalies).
- When `SNAPSHOT_UNAVAILABLE` occurs on legacy transactions lacking a `raw_feature_snapshot`, SHAP recommendations are omitted cleanly with an explicit warning badge, falling back strictly to persisted alert/evaluation metadata (`Alert #id`, probability vs threshold) without inventing feature attributions.

---

## 6. Security & RBAC Validation

- **Multi-User Isolation:** Analysts (`p20analyst`) view and transition only their owned cases (`8` ledger cases, `6` alerts); Viewers (`p20viewer`) see only permitted scoped read-only views (`0` cases/alerts in viewer scope) with all alert transition buttons disabled/hidden; Admins (`p18admin`) access all workspace investigations and alerts (`100` recent ledger cases, `63` alerts).
- **Backend Authorization Preserved:** FastAPI enforces `require_viewer_or_above` on read routes and `require_analyst_or_admin` + ownership verification on `PATCH /api/v1/alerts/{id}`.

---

## 7. Automated Check & Test Results

Executed **after all final code edits**:

- **TypeScript Typecheck (`npx tsc -b` in `frontend/`):** Exited `0` (`0` errors).
- **Frontend Lint (`npm run lint` / `oxlint` in `frontend/`):** Exited `0` (`0` errors overall, and **0 warnings / 0 errors** across `Investigations.tsx`, `Alerts.tsx`, `IncidentDossier.tsx`, and `AnalystRecommendations.tsx`).
- **Frontend Production Build (`npm run build` in `frontend/`):** Exited `0` (`✓ built in 3.90s`).
- **Backend Regression Suite (`python -m pytest tests/test_backend.py tests/test_database.py tests/test_explanations_stage15.py tests/test_rbac_isolation_phase18.py -q`):** `45 passed, 18 warnings in 60.30s` (exit code `0`).

---

## 8. Browser Verification

Verified live against `http://127.0.0.1:5173` (FastAPI `127.0.0.1:8000`) (`BROWSER_HOST_FACTS`: `visited_origins: http://127.0.0.1:5173`, `blocked_origins: none`, `latest_screenshot: .../browser_evidence/2fae9ee7-2571-4404-aa22-a8e7c6c7ce2b/final_step_34.png`):

1. **Analyst (`p20analyst`) E2E Workflow:**
   - Navigated `/dashboard` → `/investigations`; verified 5 KPIs (`Total = 6`, `Open = 6`, `Under Investigation = 0`, `Resolved = 0`, `Critical = 6`), case table columns, severity filter (`CRITICAL` -> `6` rows; reset -> `8` rows), and pagination.
   - Inspected Incident Dossier (`TXN_F02_504482`, `₹19,500.00`, `92.94%`, `t* = 0.1600`, `f(x) = 4.4671 log-odds`, 4 `Analyst Recommendations`, Timeline) and `TXN_F01_488358` Related Entities (`Other Connected Transactions (2)` + ego-network).
   - Updated Alert `#63` (`UNDER_REVIEW` -> `RESOLVED` via `ConfirmDialog`, verified PostgreSQL persistence after full page reload, then restored cleanly to `OPEN` via `PATCH /api/v1/alerts/63` HTTP `200`).
   - Verified `/alerts` (`5` KPIs, status tabs, severity dropdown, `Risk Score` column `92.94%`–`99.99%`), `Triage / Edit` accessible portal modal (`HumanExplanationCard` + `Save Triage Update` -> `ConfirmDialog` -> `PATCH /api/v1/alerts/63` HTTP `200` + `Escape` closure), and quick `Resolve` cancel path leaving status `OPEN`.
2. **Viewer (`p20viewer`) Read-Only Check:**
   - Verified `/investigations` and `/alerts` rendered cleanly with `0` mutation / `Resolve` controls.
3. **Admin (`p18admin`) Administrative Check:**
   - Verified `/investigations` (`Total = 63`, `Open = 55`, `Resolved = 8`, `Critical = 59`, 100 cases across 10 pages) + `TXN_F02_504482` Dossier Sections A–E & Recommendations, and `/alerts` (`63` total alerts across 5 pages).
4. **Responsive Viewports, Console & Network Integrity:**
   - Checked `1440x900`, `1024x768`, and `390x844` on `/investigations` and `/alerts` for Analyst & Admin: `0px` horizontal overflow (`scrollWidth <= innerWidth`), `0` console errors, `0` page errors, and `0` post-login failed HTTP requests (`>= 400`).

---

## 9. Remaining Limitations

1. **Assigned Analyst Column Omitted by Schema Constraint:** Because PostgreSQL `FraudAlertModel` and `TransactionModel` record `owner_user_id` isolation without a public analyst assignee display-name column, the Investigations table does not invent an `Assigned Analyst` column.
2. **Local Page Text Filtering:** In `Alerts.tsx` and `Investigations.tsx` table toolbars, status and severity filters query PostgreSQL/all loaded workspace cases accurately, while quick text search filters loaded records in memory unless using the exact Transaction ID lookup in `Investigations` (`GET /api/v1/transactions/{transaction_id}`).
