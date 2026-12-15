# Stage 12: React Frontend Architecture

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. Architectural Overview

The Stage 12 frontend application provides an enterprise-grade, responsive user interface for real-time and batch fraud intelligence in UPI payment networks. Built with **React 19**, **TypeScript**, **Vite**, **Tailwind CSS v4**, **React Router v7**, and **Recharts**, the application connects directly to the Stage 10 FastAPI backend and Stage 11 PostgreSQL relational store.

```
                           +--------------------------------------+
                           |          Browser Client              |
                           |       (React 19 + TypeScript)        |
                           +------------------+-------------------+
                                              |
                          HTTP / JSON REST    | Axios Central Client
                                              v
                           +--------------------------------------+
                           |          FastAPI Microservice        |
                           |            Port 8000 (ASGI)          |
                           +------------------+-------------------+
                                              |
                   +--------------------------+--------------------------+
                   |                                                     |
                   v                                                     v
+--------------------------------------+              +--------------------------------------+
|       Machine Learning Core          |              |       PostgreSQL 18 Database         |
| - LightGBM App Champion (t*=0.16)    |              | - transactions                       |
| - CatBoost Combined (t*=0.95)        |              | - predictions                        |
| - Platt Probability Calibrators      |              | - fraud_alerts                       |
| - TreeSHAP Local Explainer           |              | - model_registry / system_logs       |
+--------------------------------------+              +--------------------------------------+
```

---

## 2. Directory Structure

```
frontend/
├── dist/                      # Production build assets (HTML, CSS, JS)
├── node_modules/              # Project dependencies
├── public/                    # Static favicon and branding assets
├── src/
│   ├── assets/                # Local SVGs and icons
│   ├── components/
│   │   ├── common/            # Reusable UI primitives
│   │   │   ├── Badge.tsx          # Status, risk, and role indicator pills
│   │   │   ├── EmptyState.tsx     # Meaningful empty placeholders
│   │   │   ├── ErrorBanner.tsx    # Dismissible error and alert banners
│   │   │   ├── LoadingSpinner.tsx # High-contrast pulse and spin spinners
│   │   │   └── StatCard.tsx       # KPI stat metrics with glows and trends
│   │   └── layout/            # Application layout and frame
│   │       ├── AppLayout.tsx      # Main frame with persistent academic disclaimer
│   │       ├── Sidebar.tsx        # Collapsible fintech sidebar navigation
│   │       └── TopNavbar.tsx      # Breadcrumbs, quick links, and health badge
│   ├── pages/                 # Route-level view modules (8 Pages)
│   │   ├── Dashboard.tsx          # Risk overview and live telemetry
│   │   ├── FraudDetection.tsx     # Single-transaction scoring & presets
│   │   ├── BatchAnalysis.tsx      # CSV file ingestion, scoring & CSV export
│   │   ├── Transactions.tsx       # Searchable ledger & detail modal
│   │   ├── Alerts.tsx             # Incident triage queue & status transitions
│   │   ├── Explainability.tsx     # TreeSHAP waterfalls & margin log-odds analysis
│   │   ├── ModelAnalytics.tsx     # Model registry catalog & benchmark matrix
│   │   └── SystemStatus.tsx       # Microservice & database health diagnostics
│   ├── services/              # API clients & network services
│   │   ├── api.ts                 # Central Axios instance with error formatting
│   │   ├── alertService.ts        # Incident triage and status endpoints
│   │   ├── analyticsService.ts    # KPI aggregation and health endpoints
│   │   ├── modelService.ts        # Model registry and metadata queries
│   │   ├── predictionService.ts   # /predict, /predict/batch, and /explain
│   │   └── transactionService.ts  # Transaction ledger queries
│   ├── types/
│   │   └── api.ts                 # Full TypeScript mirror of backend Pydantic models
│   ├── App.tsx                # Client-side router configuration
│   ├── index.css              # Tailwind CSS v4 directives & dark tokens
│   └── main.tsx               # DOM root mount
├── .env                       # Local runtime environment (VITE_API_BASE_URL)
├── .env.example               # Template environment configuration
├── package.json               # Dependencies and scripts
├── tsconfig.json              # Solution TypeScript config
├── tsconfig.app.json          # Application TypeScript compiler options
└── vite.config.ts             # Vite build pipeline with Tailwind CSS v4 plugin
```

---

## 3. Component Hierarchy and Routing Design

The client-side router is configured in `frontend/src/App.tsx` using `BrowserRouter` with nested routes enclosed within `AppLayout`:

| Route Path | View Component | Core Purpose |
| :--- | :--- | :--- |
| `/` | `Dashboard.tsx` | Executive risk dashboard with KPI cards, Recharts pie charts, and recent activity streams. |
| `/detect` | `FraudDetection.tsx` | Real-time single transaction scoring with simulation presets, model selector, and instant SHAP deep-link. |
| `/batch` | `BatchAnalysis.tsx` | Drag-and-drop CSV batch analysis up to 1,000 transactions, summary metrics, and CSV export. |
| `/transactions` | `Transactions.tsx` | Searchable transaction ledger with bank/channel filters, pagination, and multi-tab detail modal. |
| `/alerts` | `Alerts.tsx` | Incident triage queue with status tabs (`OPEN`, `UNDER_REVIEW`, `RESOLVED`, `FALSE_POSITIVE`) and audit trail. |
| `/explain` | `Explainability.tsx` | TreeSHAP local explainability with base values, margin log-odds waterfalls, and educational callout. |
| `/models` | `ModelAnalytics.tsx` | Registry comparing Application Champion vs Combined Champion and full benchmark matrix. |
| `/status` | `SystemStatus.tsx` | Infrastructure diagnostics for FastAPI, PostgreSQL 18, and loaded model checkpoints. |

---

## 4. State Management Strategy

1. **Local React Component State (`useState`, `useRef`, `useEffect`):**
   - Chosen for modularity, low memory overhead, and isolation between independent pages.
   - Form state, pagination offsets, filters, and modal toggles are cleanly scoped within individual view components.
2. **Cross-Page State Transfer (`useNavigate`, `useLocation`):**
   - Used to deep-link transactions from `/detect` or `/transactions` into `/explain` with transaction payloads passed via `location.state`.
3. **No Heavy Global Store Overhead:**
   - Avoiding complex Redux/Zustand boilerplate allows maximum responsiveness and instant rendering. All persistent records live directly in the PostgreSQL database.

---

## 5. Security & Academic Integrity

- **Synthetic Data Disclaimer:** Every screen features a persistent footer reminding users that predictions are generated by an academic research model evaluated on synthetic data and do not represent validated production banking decisions.
- **Environment Separation:** API base URLs are configurable via `.env` (`VITE_API_BASE_URL=http://localhost:8000/api/v1`), preventing hardcoded internal endpoints.
- **Defensive Error Handling:** All API invocations handle network timeouts, unprocessable entity errors (422), and database disconnection gracefully with visual error banners.
