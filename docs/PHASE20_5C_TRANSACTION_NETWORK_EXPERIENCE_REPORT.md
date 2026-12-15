# Phase 20.5C – Transaction Network Intelligence Experience Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 10, 2026  
**Scope:** Upgrade of the Standalone Transaction Network (`/network`) and Shared Graph Architecture into an Interactive Financial Crime Network Investigation Workspace while Preserving Dashboard Topology and All ML/RBAC Guarantees.

---

## 1. Existing Implementation Inspected

Before modifying the graph workspace, we audited all existing network modules and downstream integrations:

- **`frontend/src/utils/networkGraphBuilder.ts`:** Deterministic 3D layout (`<= 60` nodes / `<= 120` edges cap), prediction indexing/deduplication (`latestByTxn`), transaction-level edge classification (`GENUINE`, `MEDIUM_RISK`, `HIGH_RISK`, `FRAUD`, `UNSCORED`), entity-level risk aggregation (`GENUINE`, `RISK_ASSOCIATED`, `FRAUD_ASSOCIATED`, `HIGH_RISK`, `UNSCORED`), parallel-edge Bezier curve fan-out, and synthetic sample topology. Verified `GraphEdge` omitted `transactionStatus` and `modelConfiguration`, which were already available on `TransactionResponseItem` / `PredictionResponseItem`.
- **`frontend/src/components/network/TransactionNetwork3D.tsx` & `TransactionNetwork2DFallback.tsx`:** Supported clicking/hovering nodes and resetting the camera, but lacked interactive edge picking, camera focus-on-entity, and zoom in/out controls.
- **`frontend/src/components/network/TransactionNetworkContainer.tsx` & `TransactionNetworkPanel.tsx`:** Supported `Live DB` vs `Sample Topology`, risk-tier dropdown filtering, `Prev` / `Next Node`, `2D Fallback`, and `Reset Camera`, without multi-facet entity/amount/status/search filtering or dedicated Entity & Edge Intelligence panels.
- **`frontend/src/pages/TransactionNetwork.tsx` & `Dashboard.tsx`:** Confirmed both share `TransactionNetworkPanel`, and Dashboard Section 4 renders `#transaction-network` directly beneath Quick Actions.

---

## 2. Features Improved

1. **Interactive Edge Picking & Camera Navigation (3D WebGL & 2D SVG Fallback):**
   - Added clickable transparent tube hit-geometry (`tubeGeometry`) along directed Bezier edges in `TransactionNetwork3D.tsx` and wide transparent `<path>` hit-targets in `TransactionNetwork2DFallback.tsx`, highlighting endpoints and dimming unrelated nodes/edges when inspecting an edge.
   - Added **Zoom In**, **Zoom Out**, **Focus Entity** (centers OrbitControls camera cleanly on the selected 3D node or 2D viewBox), and **Reset Camera** (`resetTrigger`, `zoom2DScale = 1`).
2. **Advanced Multi-Facet Graph Filtering (`TransactionNetworkContainer.tsx`):**
   - Supports filtering live/sample graph data in memory without unmounting WebGL:
     - **Search** by Transaction ID or Entity ID (`transactionId`, node `label` / `id`)
     - **Entity Type**: `ALL`, `SENDER`, `RECEIVER`, `MERCHANT`
     - **Risk Classification**: `ALL`, `FRAUD_HIGH`, `FRAUD`, `HIGH_RISK`, `MEDIUM`, `GENUINE`, `UNSCORED`
     - **Transaction Status**: dynamic statuses observed on active edges (e.g., `COMPLETED`, `FLAGGED`)
     - **Min / Max Amount (₹)** numeric bounds
   - Displays active filter summary chips with count badge and a one-click **Clear All Filters** reset (plus clear empty-state fallback when zero edges match).
3. **Structured Entity Intelligence Panel (`EntityIntelligencePanel.tsx`):**
   - **Entity Overview:** Entity identifier, role (`SENDER`, `RECEIVER`, `MERCHANT`, `MULE_SUSPECT`, `BANK_HUB`), entity risk classification + rule explanation, bank badge, related transaction count, and connected peer count.
   - **Transaction Statistics:** Total Volume, Average Amount, Incoming Volume (`In`), Outgoing Volume (`Out`), and Fraud-Related Transaction Count computed strictly from connected edges in view.
   - **Connected Counterparties & Transactions:** Grouped into clickable **Incoming Senders**, **Outgoing Receivers**, and **Connected Merchants** chips for multi-hop path traversal, plus directional (`Incoming` / `Outgoing`) transaction cards with `Inspect Edge` and `Investigate` actions. Zero PIN/OTP/CVV credentials exposed.
4. **Transaction Edge Intelligence Panel (`EdgeIntelligencePanel.tsx`):**
   - Displays Transaction ID, clickable Sender, clickable Receiver/Merchant, Amount, Timestamp, Transaction Status, Fraud Probability (`%` or `Unscored`), Risk Classification badge, Channel/Type, and Model Information (`modelName`, `modelConfiguration`, `rawRiskLevel`).
   - Provides navigation to **Open Investigation** (`/investigations/:id`), **Open Transaction Details** (`/transactions?search=:id`), and **View Explanation (SHAP)** (`/explain` — hidden cleanly for `Viewer` accounts), while clearly marking illustrative synthetic sample edges without fabricating DB actions.
5. **Upgraded Standalone `/network` Workspace (`TransactionNetwork.tsx`):**
   - Renders `PageHeader`, `<TransactionNetworkPanel workspaceMode />`, an explicit **Transaction Risk vs. Entity Risk vs. Model Probability** legend card, and a synchronized **Filtered Graph Connections** `DataTable` + `Pagination` allowing bidirectional selection between the tabular path ledger and 3D/2D canvas.

---

## 3. Components Modified & Created

| Action | File | Summary |
| :--- | :--- | :--- |
| **Created** | `frontend/src/components/network/EntityIntelligencePanel.tsx` | Structured Entity Overview, In/Out Flow Statistics, Connected Entities, Multi-hop Traversal, and Connected Transactions drawer. |
| **Created** | `frontend/src/components/network/EdgeIntelligencePanel.tsx` | Edge inspection drawer displaying transaction attributes, probability, model metadata, and RBAC-safe investigation/detail links. |
| **Modified** | `frontend/src/utils/networkGraphBuilder.ts` | Populated `transactionStatus` and `modelConfiguration` on `GraphEdge` without altering edge/entity classification rules. |
| **Modified** | `frontend/src/components/network/TransactionNetwork3D.tsx` | Added 3D edge hover/selection (`tubeGeometry`), endpoint highlighting, smooth camera focus on selected node, and Zoom In/Out controls. |
| **Modified** | `frontend/src/components/network/TransactionNetwork2DFallback.tsx` | Added 2D SVG edge hit-paths, edge highlight/dimming states, and responsive viewBox zoom/centering. |
| **Modified** | `frontend/src/components/network/TransactionNetworkContainer.tsx` | Integrated advanced multi-facet filters, active filter chips, Zoom/Focus toolbar controls, and conditional Entity/Edge Intelligence panels while preserving `workspaceMode` toggleability for compact Dashboard usage. |
| **Modified** | `frontend/src/components/network/TransactionNetworkPanel.tsx` | Forwarded `workspaceMode`, `externalSelection`, and `onFilteredDataChange` to `TransactionNetworkContainer`. |
| **Modified** | `frontend/src/pages/TransactionNetwork.tsx` | Upgraded `/network` with single-fetch state management, `Transaction Risk vs Entity Risk vs Model Probability` semantics guide, and interactive **Filtered Graph Connections** ledger table synced with the 3D/2D viewer. |

---

## 4. Data & API Integration

- **Zero New Backend Endpoints Needed:** Reuses existing authenticated `GET /api/v1/transactions?limit=100` and `GET /api/v1/predictions` (via `listRecentPredictionsPaged(500)`) with multi-user owner isolation enforced server-side.
- **Dashboard Topology Preserved:** `Dashboard.tsx` continues rendering `TransactionNetworkPanel` directly below KPI cards and Quick Actions (`/dashboard#transaction-network`), preserving date-filter scoping and `hasLoadedOnce` WebGL stability.

---

## 5. Performance Improvements

- **Zero Canvas Reinitialization on Filter Changes:** All entity-type, risk, status, min/max amount, and text search filters run inside `useMemo` in `TransactionNetworkContainer.tsx` without unmounting `<LazyTransactionNetwork3D />` or triggering redundant backend requests.
- **Single-Fetch Workspace Sync on `/network`:** Transactions and predictions are fetched once on load (or explicit `Refresh Graph`) and shared instantaneously between the 3D/2D graph, KPI summary bar, Entity/Edge drawers, and bottom `DataTable` ledger.
- **Reduced Motion Compliance:** Continues honoring `(prefers-reduced-motion: reduce)` for camera transitions, node rings, edge pulse particles, and scroll-to-graph actions.

---

## 6. Security & RBAC Verification

- **Analyst (`p20analyst`) & Admin (`p18admin`):** View strictly their permitted PostgreSQL scope (`12` entities / `8` edges for Analyst; `19` entities / `100` edges for Admin), with full access to `/investigations/:id`, `/transactions?search=:id`, and `/explain`.
- **Viewer (`p20viewer`):** Restricted strictly to read-only exploration (`Live DB` scoped cleanly, `Sample Topology` interactive with `0` write controls, `0` `Investigate` DB mutation paths on sample edges, and `0` `/explain` buttons rendered).

---

## 7. Automated Check & Test Results

Executed **after all final code edits**:

- **TypeScript Typecheck (`npx tsc -b` in `frontend/`):** Exited `0` (`0` errors).
- **Frontend Lint (`npm run lint` / `oxlint` in `frontend/`):** Exited `0` (`0` errors; across the 8 network files: `0` errors and `2` harmless advisories — pre-existing `getNodeVisualColor` helper export in `TransactionNetwork3D.tsx` and external selection sync in `TransactionNetworkContainer.tsx`).
- **Frontend Production Build (`npm run build` in `frontend/`):** Exited `0` (`✓ built in 3.58s`).
- **Backend Regression Suite (`python -m pytest tests/test_backend.py tests/test_database.py tests/test_rbac_isolation_phase18.py -q`):** `36 passed, 12 warnings in 21.95s` (exit code `0`).

---

## 8. Browser Verification

Verified live against `http://127.0.0.1:5173` (FastAPI `127.0.0.1:8000`) (`BROWSER_HOST_FACTS`: `visited_origins: http://127.0.0.1:5173`, `blocked_origins: none`, `latest_screenshot: .../browser_evidence/16f57621-1743-4a90-bf08-00f2c62b780d/final_step_48.png`):

1. **Analyst (`p20analyst`) Workflows:**
   - **Filtering & Empty State (`/network`):** Verified `Live DB` baseline (`12` entities, `8` edges), `Min ₹ Amount = 10000` (`8` entities, `6` fraud edges), impossible filter `Min ₹ Amount = 999999999` (`0` entities/edges + `"No Network Nodes Match Current Filter"`), `Clear All Filters`, and `Search = TXN_F02` (`2` entities, `1` edge).
   - **Entity & Edge Inspection + Traversal:** Selected `VPA_USER_VIKRAM` (`1 txns · 1 peers`, `₹19,500`, `Out: ₹19,500`, `FRAUD ASSOCIATED`), traversed to `VPA_FAKE_REFUND_04` (`In: ₹19,500`), verified `Focus Entity`, `Zoom In/Out`, `Reset Camera`, inspected edge `TXN_F02_504482` (`92.94%`, `optimized_lightgbm_app`, `CRITICAL`), and navigated cleanly to `/investigations/TXN_F02_504482` and `/transactions?search=TXN_F02_504482`.
   - **2D Fallback & Sample Topology:** Clicked a directed 2D SVG `<path>` edge (`TXN_F02_504482`), tested `Sample Topology` (`SAMPLE_GEN_QR4` notice confirmed), and returned cleanly to `3D WebGL`.
   - **Dashboard Preservation (`/dashboard`):** Confirmed `3D UPI Transaction Network` renders directly below `Quick Actions` (`quickActionsY = 648.58`, `networkY = 801.17`) with `12` entities / `8` edges.
2. **Viewer (`p20viewer`) Read-Only Check:**
   - Confirmed clean scoped `Live DB (0)` empty state and full read-only exploration on `Sample Topology` (`11` entities, `11` edges) with `0` mutation controls and `0` `/explain` links.
3. **Admin (`p18admin`) Verification:**
   - Confirmed `19` entities / `100` edges across `10` ledger pages, `MERCHANT` entity filter (`4` entities, `5` edges), combined `MERCHANT + Min ₹50000` empty state, standalone `Min ₹50000` (`7` entities, `64` edges), `Search TXN_F08` (`2` entities, `2` edges), `Clear All Filters`, 2D/3D edge inspection, and Dashboard preservation (`19` entities / `100` edges).
4. **Responsive Layout, Console & Network Integrity:**
   - Checked `1440x900`, `1024x768`, and `390x844` on `/network` across Analyst & Admin: `bodyXAfterWheelRight = 0` (`0px` page horizontal overflow), `0` console errors, `0` page errors, and `0` failed HTTP requests (`>= 400`).

---

## 9. Remaining Limitations

1. **Graph Bounds Capped at Client Fetch Limit (`100` Transactions):** Consistent with existing `GET /api/v1/transactions` pagination limits (`le=100`) and `networkGraphBuilder.ts` safety caps (`MAX_NODES = 60`, `MAX_EDGES = 120`), `/network` inspects up to the newest 100 permitted transactions and 120 directed edges for smooth interactive frame rates.
2. **Client-Side Filter Coverage:** Because graph filters run over the fetched graph topology (`<= 120` edges), search and amount filters apply across the loaded topology window rather than executing arbitrary PostgreSQL full-history graph queries.
