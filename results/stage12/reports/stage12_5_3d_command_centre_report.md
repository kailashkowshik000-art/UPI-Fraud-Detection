# Stage 12.5: Advanced 3D Command Centre Redesign Report

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Date:** December 1, 2026  
**Application Brand:** `UPI FRAUD INTELLIGENCE — AI-Powered Transaction Risk & Investigation Centre`  
**Frontend Stack:** React 19.3.1, TypeScript, Vite 8.3.8, Tailwind CSS v4, Three.js 0.187.0, `@react-three/fiber` 9.8.2, `@react-three/drei` 10.7.9, Recharts 3.10.1, Lucide React  
**Backend & Persistence Stack:** FastAPI 0.141.1, PostgreSQL 18, SQLAlchemy 2.0.52, Frozen Stage 6/7/9 ML & TreeSHAP Artifacts  

---

## 1. Executive Summary & Design Direction

Stage 12.5 delivers the **Advanced 3D Command Centre Redesign**, uniting three design pillars into a cohesive financial intelligence workspace:

1. **Interactive 3D UPI Transaction Network Centerpiece:** Powered by Three.js + React Three Fiber + Drei, rendering directed UPI payment flows, sender/receiver/merchant/mule entities, animated directional trajectories, neighbor isolation, risk filtering, camera controls, and a vector 2D SVG fallback.
2. **Dense AML Analytical Command Centre:** Strictly calibrated dark navy (`#071321`, `#0B1B2B`, `#102438`, `#142B40`, `#243C52`) and restrained semantic accents (Teal `#00BFA5`, Cyan `#22B8CF`, Amber `#F0A44B`, Fraud Red `#EF5350`).
3. **Interactive Transaction Investigation Workspace (`/investigations`):** A dedicated forensic dossier view uniting PostgreSQL transaction records, non-credential UPI payment rail metadata, ML verdicts, TreeSHAP raw-margin decomposition, entity ego-network visualization, and live alert status transitions.

All Stage 6 trained models, Stage 7 Platt calibrators and decision thresholds ($t^* = 0.1600$ LightGBM App-Only; $t^* = 0.9500$ CatBoost Combined), TreeSHAP calculations, and the 47-feature ML input schema remain strictly unmodified.

---

## 2. Architecture Changes

### 2.1. New & Upgraded Frontend Modules

| File | Purpose |
|---|---|
| `frontend/src/utils/networkGraphBuilder.ts` | Pure TypeScript graph derivation from PostgreSQL `transactions` + `predictions` records, deterministic 3D force layout, and explicitly-labeled synthetic sample topology generator. |
| `frontend/src/components/network/TransactionNetwork3D.tsx` | Three.js / React Three Fiber WebGL scene with directed quadratic Bezier paths, arrowheads, animated pulses (respecting `prefers-reduced-motion`), instanced floor radar anchors, and `OrbitControls`. |
| `frontend/src/components/network/TransactionNetwork2DFallback.tsx` | Interactive SVG 2D graph fallback preserving node selection, neighbor isolation, directional arrows, and risk coloring for non-WebGL devices or manual toggle. |
| `frontend/src/components/network/TransactionNetworkContainer.tsx` | Lazy-loading wrapper with WebGL detection, React `ErrorBoundary`, Live DB vs Sample Topology toggle, risk tier filter, keyboard-accessible node stepper, 2D/3D switcher, Reset Camera, and Selected Entity Node dossier. |
| `frontend/src/components/instruments/PaymentCard3D.tsx` | Interactive 3D illustrative tokenized card preview (zero real credentials) with WebGL fallback. |
| `frontend/src/pages/Investigations.tsx` | New 6-part forensic investigation workspace (`/investigations` & `/investigations/:transactionId`). |
| `frontend/src/context/CommandFilterContext.tsx` | Global date range window context (`ALL`, `24H`, `7D`, `30D`) shared across top bar, dashboard KPIs/charts, and prediction history queries. |
| `frontend/src/services/predictionHistoryService.ts` | Client service querying `GET /api/v1/predictions` to join transactions with actual persisted calibrated probabilities & risk levels (eliminating earlier hardcoded score placeholders). |
| `frontend/src/data/transactionPresets.ts` | Canonical 47-feature scenarios conforming strictly to `dataset/synthetic_2026/processed/feature_mapping.json`. |
| `frontend/src/data/historicalBenchmarks.ts` | Verified Stage 7 (`N=84,000` OOF CV) and Stage 8 (`N=34,000` independent test) evaluation tables, confusion matrices, and threshold sweep curves. |
| `frontend/src/components/layout/AppLayout.tsx` | Updated branding (`UPI FRAUD INTELLIGENCE`), global TxID/VPA search, date range selector, live API/DB/Model availability badges, and 9-item primary sidebar + Batch CSV Scoring link. |
| `frontend/src/pages/Dashboard.tsx` | Redesigned operational cockpit centered around database-backed KPIs, the 3D UPI Transaction Network, collapsible prediction workspace, 4-state verdict card, TreeSHAP decomposition, live risk/channel charts, and PostgreSQL audit tables. |
| `frontend/src/pages/FraudDetection.tsx` | Collapsible 4-group prediction workspace (`/predict`) with tracking metadata, 4-state verdict card, and deep-links to TreeSHAP and Investigation Workspace. |
| `frontend/src/pages/PaymentInstruments.tsx` | UPI bank account, VPA, RuPay credit-on-UPI, and mandate metadata view with interactive 3D illustrative token and zero-credential security standard. |
| `frontend/src/pages/ModelAnalytics.tsx` | Separates historical offline evaluation artifacts (Stage 8 confusion matrices, ROC-AUC/PR-AUC bars, Stage 7 threshold sweep curves) from live monitoring metrics. |
| `frontend/src/pages/Transactions.tsx` | Supports `?search=` query integration, joins persisted predictions, and links directly into `/investigations/:transactionId`. |
| `frontend/src/pages/Explainability.tsx`, `Alerts.tsx`, `BatchAnalysis.tsx` | Aligned presets with canonical Stage 4 categories and added 1-click Investigation routing from alerts. |

### 2.2. Fixes Applied During Audit & Verification
- Removed automatic `POST /api/v1/predict` execution on `Dashboard` mount so page reloads do not insert duplicate unrequested rows into PostgreSQL.
- Replaced hardcoded `0.0142` risk score in the Dashboard recent transactions table with live joined `PredictionResponseItem` probabilities from `/api/v1/predictions`.
- Replaced outdated approximate evaluation figures in `Dashboard.tsx` and `ModelAnalytics.tsx` with verified figures from `results/stage8/metrics/stage8_model_evaluation_comparison.csv` and `results/stage7/metrics/threshold_sweep_results.csv`.
- Replaced `@react-three/drei`'s `<Html>` portal tooltips inside `TransactionNetwork3D.tsx` with a native React HUD overlay inside `TransactionNetworkContainer.tsx`, eliminating React 19 synchronous unmount errors (`0` console errors when toggling 3D WebGL ↔ 2D Fallback).

---

## 3. 3D Implementation Details

- **Node Taxonomy & Shapes:**
  - `SENDER`: Spheres (`#00BFA5` teal when genuine/low-risk; `#F0A44B` amber medium; `#EF5350` red high/critical).
  - `MERCHANT`: Rounded/cube geometries (`BoxGeometry`, `#22B8CF` cyan) for instant visual differentiation.
  - `MULE_SUSPECT`: Octahedron geometries (`OctahedronGeometry`, `#EF5350` fraud red with subtle pulsing halo ring).
  - `RECEIVER` / `BANK_HUB`: Spheres (`#22B8CF` cyan or risk-colored).
- **Directed Edges & Trajectories:**
  - Quadratic Bezier curves (`QuadraticBezierCurve3` + `@react-three/drei`'s `Line`) elevate arcs slightly above the base plane to keep multi-hop paths legible.
  - Directional cones (`ConeGeometry` at 82% curve progress) indicate payment flow (`Sender -> Receiver`).
  - Animated pulse spheres travel along active trajectories, capped at the first 40 edges and automatically disabled when `prefers-reduced-motion: reduce` is active.
- **Controls & Accessibility:**
  - `OrbitControls` with damping, bounded polar angle, zoom range (`4`–`23`), and `Reset Camera` action.
  - Risk filter (`All Risk Tiers`, `High / Critical / Fraud`, `Medium Risk`, `Low / Genuine`).
  - Keyboard-accessible `Prev` / `Next Node` stepper buttons to cycle and inspect nodes without requiring pointer raycasting.

---

## 4. Data Source Integrity

1. **Live PostgreSQL Graph (Default):** `buildLiveNetworkGraph()` derives nodes and directed edges strictly from `GET /api/v1/transactions` and `GET /api/v1/predictions`. Legacy test transactions without explicit `sender_id`/`receiver_id` are transparently grouped by `sender_bank -> receiver_bank` (`isDerivedFromBankFallback: true`) and annotated in the entity inspector. No relationships are ever fabricated.
2. **Synthetic Sample Topology (Optional Toggle):** Explicitly watermarked `SYNTHETIC SAMPLE TOPOLOGY — Illustrative multi-hop attack topology (not persisted banking data)` so users can inspect multi-hop smurfing, phishing collect, and mule sweep rings independently of sparse database records.
3. **Top KPIs & Live Charts:** All 5 overview KPIs (`Total Transactions`, `Predicted Fraud`, `Predicted Genuine`, `High-Risk Transactions`, `Open Fraud Alerts`), Risk Tier Distribution, and Channel Breakdown read strictly from PostgreSQL (`/api/v1/analytics/summary`, `/api/v1/predictions`, `/api/v1/transactions`).
4. **Historical Model Benchmarks:** Stage 7 (`N = 84,000`) and Stage 8 (`N = 34,000`) confusion matrices, ROC-AUC (`0.999961` LGBM App, `1.000000` CatBoost Combined), PR-AUC (`0.998273` LGBM App, `1.000000` CatBoost Combined), and financial loss metrics are explicitly labeled as historical offline evaluation artifacts.
5. **Payment Instrument Security:** No PAN, CVV, UPI PIN, OTP, or banking password is ever requested, stored, or forwarded to ML models.

---

## 5. Performance Optimizations

- **Lazy Loading & Chunk Isolation:** Every page route uses `React.lazy`, and `TransactionNetwork3D` + `PaymentCard3D` are dynamically split into isolated chunks (`TransactionNetwork3D` 24.93 kB, `PaymentCard3D` 119.63 kB, Three/OrbitControls 933.47 kB), ensuring non-3D routes load with zero WebGL initialization cost.
- **Entity & Edge Caps:** `networkGraphBuilder.ts` enforces deterministic layout (`< 2 ms` CPU time) capped at **60 nodes** and **120 edges**, with animated edge pulses capped at **40 trajectories**.
- **Instanced Geometry:** Base telemetry floor markers use a single `InstancedMesh` draw call (`36` markers).
- **2D SVG Fallback & Reduced Motion:** Automatic WebGL capability check + React `ErrorBoundary` fallback to `TransactionNetwork2DFallback`, manual `2D Fallback` toggle, and `prefers-reduced-motion` listener disabling auto-rotation and pulse animations.

---

## 6. Verification & Test Results

### 6.1. Frontend Build & Static Checks
- `npm --prefix frontend run build` (`tsc -b && vite build`): **Passed** in `4.39s`, `0` TypeScript errors, 3,103 modules transformed cleanly.
- `npm --prefix frontend run lint` (`oxlint`): **0 errors** across 37 files.

### 6.2. Backend, Database & End-to-End Regression Suite
Command:
```powershell
python -m pytest tests/test_backend.py tests/test_database.py tests/test_integration_e2e.py -v
```
- **Result:** **42 passed, 0 failed** in `113.86s` (`15` FastAPI backend tests, `16` PostgreSQL 18 database tests, `11` end-to-end integration tests).

### 6.3. Live Browser Verification (`http://localhost:5173/` + `http://127.0.0.1:8000`)
- **All Routes Verified:** `/`, `/predict`, `/transactions`, `/investigations`, `/alerts`, `/instruments`, `/explain`, `/models`, `/status`, `/batch`.
- **Console & Network Errors:** **`0` console errors** and **`0` failed network requests** across fresh load, `Sample Topology`, `2D Fallback` ↔ `3D WebGL` toggle, node selection, live prediction + SHAP + PostgreSQL persistence (`TXN_F01_499667`, calibrated risk `99.93%`, Alert `#29` created and persisted), and Batch CSV template download (`upi_batch_template.csv`).
- **Mobile Responsiveness (`390×844`):** Zero horizontal overflow (`bodyWidth: 385` within `390px` viewport); collapsible hamburger menu drawer opens and closes cleanly.

---

## 7. Host-Verified Screenshots

The following screenshots were captured during live browser verification and stored under `results/stage12/screenshots/`:

1. **Desktop 3D UPI Transaction Network & Selected Entity Node Dossier (`/` at `1440×900`):**  
   `results/stage12/screenshots/final_step_63_3d_network.png`
2. **Batch CSV Auditing Workspace (`/batch`):**  
   `results/stage12/screenshots/final_step_57.png`
3. **Mobile Responsive Overview (`/` at `390×844`):**  
   `results/stage12/screenshots/final_step_35.png`

---

## 8. Known Limitations

1. **Persisted SHAP Feature Snapshots:** PostgreSQL `predictions` records store summary scores (`raw_model_score`, `calibrated_probability`, `decision_threshold`, `risk_level`) rather than all 47 raw transaction features. Accordingly, `/investigations/:transactionId` displays live TreeSHAP explanations directly when navigated from a live scoring session (`location.state.payload`), and otherwise provides a clearly-badged profile-matched 47-feature SHAP analysis selector.
2. **Legacy Test Transactions Without Entity IDs:** Some pre-existing test rows in PostgreSQL have `null` `sender_id`/`receiver_id`; the Live DB graph groups those rows transparently by bank corridor (`BANK_SRC` → `BANK_DST`) and flags them as bank-fallback nodes.
3. **Three.js Bundle Size:** Although isolated into a lazy-loaded async chunk so non-3D pages never download it eagerly, the Three.js / Drei runtime chunk (`OrbitControls-*.js`) is ~933 kB minified (~247 kB gzipped).
4. **Academic Synthetic Scope:** All trained checkpoints, simulated payment instrument tokens, and attack archetypes are strictly for academic research and do not connect to live NPCI or commercial banking rails.
