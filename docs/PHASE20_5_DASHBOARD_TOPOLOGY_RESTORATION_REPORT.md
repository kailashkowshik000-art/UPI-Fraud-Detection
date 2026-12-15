# Phase 20.5 – Dashboard Topology Restoration Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 9, 2026  
**Scope:** Restoration of the prominent interactive **3D UPI Transaction Network** directly inside the main Dashboard command center alongside a shared network panel and dedicated `/network` route while preserving all Phase 20.4 workflows, APIs, and RBAC guarantees.

---

## 1. Components Reused & Shared Architecture

Zero duplicate WebGL engines or separate graph state managers were introduced. Both Dashboard and standalone network views consume the same graph pipeline and controls:

- **Reused Core Graph Engine & Utilities:**
  - `frontend/src/components/network/TransactionNetworkContainer.tsx` — Live PostgreSQL graph vs. Synthetic Sample Topology switch, edge-status filters (`All Transactions`, `Fraud / High-Risk`, `Medium-Risk`, `Genuine`, `Unscored`), `Prev` / `Next Node` cycling, Entity Risk Profile dossier sidebar with `"Open in Investigation Workspace"` navigation, `2D Fallback` / `3D WebGL` toggle, `Reset Camera`, reduced-motion listener, WebGL error boundary, empty state, loading skeleton/spinner, and retryable error state.
  - `frontend/src/components/network/TransactionNetwork3D.tsx` — Lazy-loaded Three.js WebGL interactive scene (`Sender`, `Receiver`, `Merchant` nodes; directed transaction edges; genuine/fraud risk coloring).
  - `frontend/src/components/network/TransactionNetwork2DFallback.tsx` — Interactive 2D vector topology fallback.
  - `frontend/src/utils/networkGraphBuilder.ts` — Live PostgreSQL graph assembly (`buildLiveNetworkGraph`), entity-level risk aggregation, and sample topology builder (`buildSyntheticSampleNetwork`).
- **Created Shared Wrapper & Dedicated Route View:**
  - `frontend/src/components/network/TransactionNetworkPanel.tsx` — Canonical shared wrapper rendering `TransactionNetworkContainer` with semantic `#transaction-network` anchor support, responsive height sizing, optional `"Full View"` link to `/network`, and error/retry forwarding.
  - `frontend/src/pages/TransactionNetwork.tsx` — Standalone `/network` page rendering `PageHeader` + `TransactionNetworkPanel` over the single PostgreSQL `/transactions` + `/predictions` query.

---

## 2. Files Modified & Created

| Action | File | Purpose |
| :--- | :--- | :--- |
| **Created** | `frontend/src/components/network/TransactionNetworkPanel.tsx` | Shared reusable 3D network panel wrapper consumed by both `Dashboard.tsx` and `TransactionNetwork.tsx`. |
| **Created** | `frontend/src/pages/TransactionNetwork.tsx` | Dedicated standalone `/network` page reusing `TransactionNetworkPanel` and shared PostgreSQL graph APIs. |
| **Modified** | `frontend/src/components/network/TransactionNetworkContainer.tsx` | Updated title/subtitle (`"3D UPI Transaction Network"` / `"Live transaction-level connections, entity relationships and fraud-risk visualization."`), added `error` + `onRetry` handling, added loading skeleton framing, accepted optional `headerAction`, initialized `reducedMotion` cleanly without effect-sync warnings, and hardened mobile HUD pill bounds (`max-w-[calc(100%-1.5rem)]`). |
| **Modified** | `frontend/src/pages/Dashboard.tsx` | Reordered page hierarchy to place KPI cards and Quick Actions directly above the prominent `3D UPI Transaction Network`, followed by Transaction Volume & Fraud Trend, Severity Breakdown & UPI Channels, Recent Transactions & Fraud Alerts, Embedded Scoring, and Benchmarks; added `hasLoadedOnce` to prevent WebGL canvas unmounting when changing Dashboard date filters. |
| **Modified** | `frontend/src/App.tsx` | Registered lazy-loaded `<Route path="/network" element={<TransactionNetwork />} />` alongside all existing routes. |
| **Modified** | `frontend/src/components/layout/navigationConfig.ts` | Updated `isNavItemActive` and `getRouteMeta` so both `/dashboard#transaction-network` and `/network` share active navigation highlight, page title, and breadcrumbs (`Workspace / Transaction Intelligence / Transaction Network`). |

---

## 3. Dashboard Layout Changes

Verified vertical top-to-bottom section hierarchy in `Dashboard.tsx` (`1440x900` measured `getBoundingClientRect().top`):

1. **Dashboard PageHeader & Telemetry** (`y = 148.20px`): Title, workspace sync telemetry, and manual `Refresh Telemetry` button.
2. **KPI Cards** (`y = 286.79px`): All 6 PostgreSQL-backed KPIs (`Total Transactions`, `Genuine Transactions`, `Fraudulent Transactions`, `Fraud Rate`, `High-Risk Transactions`, `Open Fraud Alerts`).
3. **Quick Actions Strip** (`y = 416.25px`): Role-aware navigation (`Run Fraud Detection`, `Upload Dataset`, `Open Investigations`, `View Fraud Alerts`, `Explore 3D Network`).
4. **Large Interactive 3D UPI Transaction Network** (`y = 499.85px`): Full available dashboard width (`1130.40px` container width; responsive height `h-[420px] sm:h-[540px] lg:h-[580px]`, measuring `580.00px` desktop viewport height at `y = 663.45px`), directly visible immediately below KPI cards & Quick Actions.
5. **Transaction Volume & Fraud Trend** (`y = 1302.05px`): Chronological stacked genuine vs. fraudulent bar chart and fraud rate trend line chart.
6. **Severity Breakdown & UPI Channels** (`y = 1700.33px`): Predicted risk severity donut chart paired with stacked UPI channel breakdown.
7. **Recent Transactions & Fraud Alert Queue** (`y = 2114.20px`): Filterable recent activity table (`Suspicious & Flagged` vs `All Recent`) and live Fraud Alert triage queue.
8. **Interactive Scoring Workspace & Benchmarks** (`y = 2721.71px`): Role-gated `TransactionScoringWorkspace` (`Viewer` read-only card for Viewer accounts) and frozen Stage 8 benchmark reference cards.

---

## 4. API Integration & State Details

- **Zero Duplicate Graph Calls on Dashboard:** `Dashboard.tsx` loads PostgreSQL data once via `Promise.all` (`analyticsService.getAnalyticsSummary`, `transactionService.listTransactions({ limit: 100 })`, `predictionHistoryService.listRecentPredictionsPaged(500, { start_date, end_date })`, `alertService.listAlerts({ limit: 25 })`) and passes filtered `visibleTransactions` and `predictions` directly into `<TransactionNetworkPanel />`.
- **No Unnecessary Graph Reinitialization on Filter Changes:** Tracking `hasLoadedOnce` keeps `loading && !hasLoadedOnce` false after initial mount, ensuring switching Dashboard date windows (`Last 24h`, `Last 7 Days`, `30D`, `All History`) or edge filters does not destroy/unmount the Three.js WebGL canvas unless zero transactions exist in range (which smoothly triggers the empty state).
- **Standalone `/network` Consistency:** `TransactionNetwork.tsx` calls the exact same `transactionService.listTransactions({ limit: 100 })` and `predictionHistoryService.listRecentPredictionsPaged(500)` endpoints and feeds them into `TransactionNetworkPanel`.
- **Preserved Backend Contracts & RBAC:** Zero backend routes, database schemas, frozen ML artifacts, thresholds (`t* = 0.1600`, `t* = 0.9500`), or TreeSHAP calculations were modified.

---

## 5. Automated Check & Test Results

Executed **after all final code edits**:

- **TypeScript Typecheck (`npx tsc -b` in `frontend/`):** Exited `0` (`0` errors).
- **Frontend Lint (`npm run lint` / `oxlint` in `frontend/`):** Exited `0` (`0` errors; `0` warnings in `TransactionNetworkContainer.tsx`, `TransactionNetworkPanel.tsx`, `navigationConfig.ts`, and `App.tsx`; pre-existing hook/react-compiler warnings in `Dashboard.tsx` and `TransactionNetwork.tsx` effect dependencies).
- **Frontend Production Build (`npm run build` in `frontend/`):** Exited `0` (`✓ built in 4.87s`).
- **Backend Regression Suite (`python -m pytest tests/test_backend.py tests/test_database.py tests/test_auth_stage16.py tests/test_rbac_isolation_phase18.py -q`):** `43 passed, 12 warnings in 28.15s` (exit code `0`).

---

## 6. Browser Verification Evidence

Verified live against `http://127.0.0.1:5173` (FastAPI `127.0.0.1:8000`) (`BROWSER_HOST_FACTS`: `visited_origins: http://127.0.0.1:5173`, `blocked_origins: none`, `latest_screenshot: .../browser_evidence/47a50742-d907-487d-8ded-ca1bc1467988/final_step_41.png`):

1. **Analyst (`p20analyst`) Topology & Controls:**
   - **Dashboard Topology:** Loaded `LIVE POSTGRESQL GRAPH` with `Live DB (12)` entities (`4` genuine, `8` suspicious) and `8` edges (`2` genuine, `6` fraud); rendered `1128.80 x 580.00px` 3D canvas directly below Quick Actions & KPIs.
   - **Node Inspection & Cycling:** `Next Node` / `Prev` selected entity `VPA_USER_VIKRAM` (`SENDER`, `FRAUD ASSOCIATED`, `0 Genuine / 1 Fraud`, `₹19,500`, `100.0%` Entity Fraud Rate, linked txn `TXN_F02_504482`, `"Open in Investigation Workspace"` link present), then closed cleanly.
   - **Edge Filters & Empty State:** `Fraud / High-Risk Edges` (`8` entities, `6` edges), `Genuine Edges` (`4` entities, `2` edges), and `Medium-Risk Edges` / `Unscored Edges` (`0` entities / `0` edges displaying `"No Network Nodes Match Current Filter"` empty state), followed by clean restoration of `All Transactions`.
   - **Sample Topology, 2D Fallback & Reset Camera:** `Sample Topology` displayed `SYNTHETIC SAMPLE TOPOLOGY` (`11` entities, `11` edges) and selected `dev.m@okhdfc (Sample)`; `2D Fallback` switched to `2D Vector Mode` SVG graph and back to `3D WebGL`; `Reset Camera` reset smoothly; Dashboard date filters (`Last 24h`, `Last 7 Days`, `All History`) updated cleanly without breaking the mounted graph.
   - **Dedicated `/network` & Sidebar Link:** `Full View` opened `/network` (`1440x900` canvas `1128.80 x 640px`, `1024x768` canvas `712.80 x 640px`, `390x844` canvas `351.20 x 460px`); sidebar `"Transaction Network"` navigated cleanly to `/dashboard#transaction-network`.
2. **Viewer (`p20viewer`) Permissions:**
   - Verified `/dashboard` displayed 6 KPIs, read-only Quick Actions (hiding `Run Fraud Detection` & `Upload Dataset`), restored `3D UPI Transaction Network` (`Live DB (0)` empty state for scoped Viewer), charts, recent activity, and `"Interactive Fraud Scoring Disabled for Viewer Accounts"` card.
   - Verified `/network` rendered cleanly and `View Synthetic Sample Topology` displayed the `774.40 x 580px` graph cleanly.
3. **Admin (`p18admin`) Verification:**
   - Verified `/dashboard` (`Live DB (19)` entities, `100` edges, `1128.80 x 580px` 3D canvas, all 5 Quick Actions, embedded scoring) and `/network` (`Live DB (19)` across `1440x900`, `1024x768`, `390x844`).
4. **Responsive Layout, Console & Network Integrity:**
   - Measured `0px` horizontal overflow (`overflowPx = 0`) across `1440x900`, `1024x768`, and `390x844` on both `/dashboard` and `/network` for Analyst, Viewer, and Admin.
   - `0` console errors, `0` page errors, and `0` failed API requests (`>= 400`).

---

## 7. Remaining Limitations

1. **Simulated Network Failure Recovery:** Live API checks all succeeded with `0` failed requests (`>= 400`); the explicit inline graph retry UI (`ErrorBanner` + `Retry PostgreSQL Graph` + `View Sample Topology` inside `TransactionNetworkContainer`) was verified by TypeScript compilation and rendering structure rather than forcing an artificial `/transactions` outage in the running database.
2. **Existing Hook Warnings & Vite Chunk Notice:** Non-blocking React hook/compiler lint warnings remain on `loadDashboardData` / `loadGraphData` `useEffect` patterns (`0` lint errors), and Vite prints its pre-existing `>500 kB` advisory for the Three.js `OrbitControls` bundle chunk.
