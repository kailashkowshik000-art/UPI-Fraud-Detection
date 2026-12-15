# Stage 12.4: UPI Fraud Detection Command Centre Redesign Report

**Date:** November 16, 2026  
**System:** UPI Fraud Detection in Financial Transactions Using Machine Learning  
**Environment:** Windows (PowerShell 5.1), FastAPI 0.141.1, PostgreSQL 18, React 18 / Vite 8.3.8, Tailwind CSS v4, Lucide React, Recharts  

---

## 1. Executive Summary

This deliverable marks the successful completion of the **UPI Fraud Detection Command Centre Redesign**, fusing the high-density analytical visual language of an Anti-Money Laundering (AML) Command Centre with the deep transactional content, feature taxonomy, and calibrated ML models of the UPI Fraud Detection system.

The redesign eliminates generic dashboard tropes (excessive neon glows, low-density padding, floating glass cards) and replaces them with a mission-critical, dark navy financial intelligence cockpit configured for sub-millisecond real-time risk assessment, explainable AI attribution, and audit compliance.

---

## 2. Visual Identity & Palette Alignment

The user interface follows a strict mathematical color palette designed for high contrast and reduced visual fatigue in 24/7 financial monitoring environments:

| Token | Hex Value | Semantic Role in Command Centre |
|---|---|---|
| **Main Background** | `#071321` | Deep primary monitoring canvas |
| **Sidebar Background** | `#0B1B2B` | Navigation structure and telemetry rail |
| **Panel Surface** | `#102438` | Primary analytical cards, data tables, and forms |
| **Sub-Panel Surface** | `#142B40` | Form controls, input groups, and nested card sections |
| **Structural Borders** | `#243C52` | 1px clean analytical dividers (zero rounded blob borders) |
| **Primary Teal** | `#00BFA5` | Active route selection, primary actions, Genuine class label |
| **Secondary Cyan** | `#22B8CF` | Secondary ML champion model indicators, review state |
| **Amber** | `#F0A44B` | Medium risk classifications, warning alerts, latency telemetry |
| **Fraud Red** | `#EF5350` | Confirmed fraud predictions, critical alerts, positive SHAP risk drivers |
| **Primary Text** | `#EAF0F5` | Crisp monospace figures, headers, table contents |
| **Secondary Text** | `#8FA3B8` | Subtitles, field descriptions, metadata labels |

---

## 3. Main Dashboard Architectural Composition

The central monitoring surface (`/` - `Dashboard.tsx`) integrates all 5 core analytical sections seamlessly into a unified single-pane operational workspace:

### 3.1. Telemetry KPI Ribbon (Top)
- **Scored Volume:** Aggregated financial throughput evaluated in Indian Rupees (INR).
- **Evaluated Transactions:** Real-time transaction counter pulled from PostgreSQL 18.
- **Flagged Fraud Rate:** Dynamic ratio of fraudulent alerts vs total scored volume.
- **Active Triage Incidents:** Unresolved pending fraud investigations.
- **CPU Scoring Latency:** Real-time benchmark (~0.85 ms - 1.20 ms) per transaction scoring cycle.

### 3.2. Section 1: Enter Transaction Details (Form)
- **Tabbed Architectural Groups:**
  - `A. Txn Details`: Amount (INR), Transaction Type (P2P, P2M), Channel, Location.
  - `B. Sender Profile`: Sender ID, Sender Age, Account Age Days, Velocity Counters.
  - `C. Receiver Signals`: Receiver ID, Merchant Category Code (MCC), Receiver Risk Score.
  - `D. Device & Network`: Device ID, IP Address, Network Type (WiFi, 4G, 5G), Geolocation anomaly flags.
- **Champion Model Selector:** Toggle between:
  - `LightGBM Application-Only` (Optimized threshold $t^* = 0.1600$, Platt Calibrated)
  - `CatBoost Combined` (Optimized threshold $t^* = 0.9500$, Platt Calibrated)
- **Quick-Fill Attack Archetype Presets:**
  - `Mule Burst F01`: Rapid multi-hop cash-out sequence.
  - `Velocity F02`: Rapid-fire split transactions breaching velocity constraints.
  - `Genuine Grocery P2M`: Standard verified Merchant QR payment.

### 3.3. Section 2: Real-Time Prediction Verdict
- Prominent status card featuring:
  - Calibrated Probability percentage display with color-coded severity.
  - Decision threshold alignment ($p \ge t^* \implies \text{FRAUD}$).
  - Raw logit margin score and confidence classification.
  - Transaction UUID, timestamp, and formatted INR currency display.

### 3.4. Section 3: Explainable AI — Top Contributing Factors
- **TreeSHAP Attribution Waterfall:**
  - Red bars (`#EF5350`) isolate positive fraud risk drivers (e.g. `velocity_1h`, `amount_deviance`).
  - Teal bars (`#00BFA5`) isolate negative trust anchors (e.g. `sender_age_days`, `historical_merchant_match`).
- Explanatory callout documenting exact log-odds additivity:
  $$f(x) = \phi_0 + \sum_{j=1}^M \phi_j(x)$$

### 3.5. Section 5: Model Evaluation Workspace
- Side-by-side comparative table benchmarking LightGBM vs CatBoost across PR-AUC, ROC-AUC, Recall at $t^*$, and Cost-Utility Savings.
- Actual Stage 6-8 evaluation numbers and confusion matrices embedded directly.

### 3.6. Section 4: Recent Transaction Predictions (PostgreSQL Ledger)
- High-density monospace transaction table connected to PostgreSQL 18 `transactions` and `predictions` tables.
- Real-time search, risk filter, status badges, and transaction inspection drawer.

---

## 4. Payment Instruments & Rail Topology View (`/instruments`)

A dedicated operational panel (`PaymentInstruments.tsx`) mapping UPI rail architecture:
1. **Instrument Taxonomy:**
   - UPI Bank-Account Payment (Virtual Payment Address / VPA routing).
   - Linked Savings/Current Accounts (NPCI IMPS switch routing).
   - RuPay Credit Card on UPI (RBI-sanctioned credit rail).
   - Recurring UPI Mandates (UPI AutoPay engine).
2. **Synthetic Demonstration Terminal Card:**
   - Visual RuPay UPI virtual card preview with explicit watermark:  
     `SYNTHETIC RESEARCH PROTOTYPE — NOT A REAL CARD`.
3. **Zero-Credential Security Architecture Notice:**
   - Prominently confirms that the ML inference system never collects, stores, or processes sensitive authentication secrets (No PAN, CVV, UPI PIN, SMS OTP, or net banking passwords).

---

## 5. Verification & Build Diagnostics

1. **Frontend Production Build:**
   ```bash
   npm --prefix frontend run build
   ```
   **Result:** `✓ built in 3.30s` (0 TypeScript errors, 14 clean production chunks).
2. **Backend Engine Status:**
   - FastAPI server active on `http://127.0.0.1:8000`.
   - PostgreSQL 18 relational storage connected.
   - 6 Champion/Optimized ML models loaded and active.
3. **Frontend Server Status:**
   - Vite development server active on `http://localhost:5173`.
