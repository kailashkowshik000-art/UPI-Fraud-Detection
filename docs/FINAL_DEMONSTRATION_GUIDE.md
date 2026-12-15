# Final Demonstration & Academic Evaluation Guide

**Platform:** UPI Fraud Detection and Intelligence Platform  
**Audience:** Project Presenters, Academic Evaluators, and Technical Reviewers

---

## 1. Prerequisites & Environment Startup

Ensure PostgreSQL is running locally and migrations are at Alembic head (`f8a2b3c4d5e6`):

```powershell
# 1. Verify database migrations (from project root)
python -m alembic current

# 2. Start the FastAPI backend (Terminal 1)
python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000

# 3. Start the Vite React frontend (Terminal 2)
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

- **Frontend URL:** `http://127.0.0.1:5173`
- **Backend Health Check:** `http://127.0.0.1:8000/api/v1/health` (confirms PostgreSQL connection + `6` loaded frozen models)

> **First Administrator Setup (New Environments Only):**  
> Public `/register` creates `analyst` accounts only. To provision the first admin on a fresh database, run:  
> `python -m src.backend.cli.bootstrap_admin --full-name "Security Admin" --username admin --email admin@example.com`

---

## 2. Role-Based Demonstration Accounts

Use separate accounts (or demo accounts seeded in your environment) to showcase RBAC and multi-user isolation:

| Role | Capabilities Demonstrated | Restricted Areas |
| :--- | :--- | :--- |
| **Analyst** | Register/verify/login, Dataset Studio cleaning & download, Supervised & Unsupervised ML Labs, Fraud Scoring, SHAP Explainability, Investigations, Alerts triage, 3D Transaction Network | Blocked from `/admin` & `/api/v1/auth/admin/*` (`403` / `/unauthorized`); isolated to own records |
| **Viewer** | Read-only Dashboard telemetry, Transaction Ledger, Investigations dossier inspection, Fraud Alerts inspection, 3D Transaction Network exploration | Blocked from `/predict`, `/batch`, `/datasets`, `/supervised`, `/unsupervised`, `/explain`, `/admin`, and any write/mutation controls |
| **Admin** | Security & Administration Centre (`/admin`: Overview KPIs & feeds, User Directory & confirmation-gated Role/Status controls, Account Recovery queue, Audit Log Viewer), plus global telemetry | Protected by `ConfirmDialog` self-deactivation/demotion and last-admin guards |

---

## 3. Recommended Live Demonstration Script (10–12 Minutes)

### Part A — Authentication & Role Security (2 min)
1. Open `http://127.0.0.1:5173/login`. Show passwordless/account protection links (`Forgot Password?`, `Forgot Username?`, `Recover Account`, `Create Account`).
2. Log in with an **Analyst** account (or register a new account on `/register`, verify using the development verification notice when SMTP is unconfigured, and sign in).

### Part B — Command Centre & 3D UPI Transaction Network (2 min)
1. View `/dashboard`: Highlight the 6 live PostgreSQL KPI cards (`Total Transactions`, `Genuine`, `Fraudulent`, `Fraud Rate`, `High-Risk`, `Open Fraud Alerts`) and the interactive **3D UPI Transaction Network** positioned directly beneath Quick Actions.
2. Rotate/zoom the 3D graph, click a node or use **Next Node**, inspect the entity risk aggregation summary, toggle **2D Fallback**, and show the **Dashboard Date Filter** updating telemetry without destroying the network canvas.

### Part C — Dataset Studio & Isolated ML Labs (3 min)
1. Navigate to **Dataset Studio (`/datasets`)**: Upload a sample CSV (e.g., rows sampled from `custom_80k_20k` or generic transaction CSV), inspect automatic schema classification, cleaning operations (duplicate removal, missing/invalid flags without fabricating values), and download the cleaned CSV.
2. Open **Supervised Learning (`/supervised`)**:
   - Inspect `Custom 80K Pre-Auth Training Dataset` (or your cleaned session).
   - Point out automatic leakage quarantine (`Fraud_Type`, `Transaction_Status`, IDs) and sealed holdout exclusions (`upi_fraud_demo_20k.csv`, `stage8_34k`, `test.csv`).
   - Run a fast comparison (e.g., `Logistic Regression` + `LightGBM`) and show PR-AUC, ROC-AUC, confusion matrix, and plain-language explanations.
3. Open **Unsupervised Learning (`/unsupervised`)**:
   - Point out that `Fraud_Label` is strictly quarantined during fitting across all 4 supported detectors (`LOF`, `DBSCAN`, `PCA Reconstruction Error`, `One-Class SVM`) and anomaly scores remain distinct from fraud probabilities.

### Part D — Real-Time Scoring, Plain-English SHAP & Investigations (3 min)
1. Open **Fraud Detection (`/predict`)**, pick preset `ATO Attack (F01)` (`₹88,000`), and click **Score Transaction & Persist**.
2. Review the calibrated risk verdict alongside the **HumanExplanationCard** (*"Why was this transaction flagged?"*, *"What caught our attention?"*, *"What should you do next?"*).
3. Click **Full Explainability (`/explain`)** and toggle **Technical Model Explanation** to demonstrate exact TreeSHAP additivity ($\phi_0 + \sum \phi_i = f(x)$ in log-odds) preserved beneath the plain-English summary.
4. Navigate to **Investigations (`/investigations`)** -> open the Incident Dossier (`TXN_F01_...`) to walk through **Transaction Overview**, **Risk Assessment**, **Explainable AI Evidence**, **Related Entities**, **Investigation Timeline**, and grounded recommendations; update status / triage the corresponding alert in **Fraud Alerts (`/alerts`)**.

### Part E — RBAC & Administration Console (2 min)
1. Confirm the **Analyst** receives `/unauthorized` when navigating to `/admin`.
2. Sign in as **Admin** and open **Administration (`/admin`)**:
   - Walk through **Overview** (`Role & Verification Posture` + 4 live feeds).
   - Show **User Management** (`User Details` dialog, confirmation-gated Role/Status controls with audit reasons, self/last-admin protection).
   - Inspect **Account Recovery** queue filters and **Audit Logs** (`Security Events` vs `Account Activity`, Event Type/User/Date filters, and Event Detail modal).
3. *(Optional)* Sign in as **Viewer** to demonstrate read-only access and `/unauthorized` enforcement on `/predict`, `/datasets`, `/supervised`, `/alerts` mutations, and `/admin`.

---

## 4. Important Evaluation Caveats for Reviewers

- Present Stage 6–14 metrics accurately as **synthetic simulation evaluations**; never claim live commercial banking accuracy.
- Emphasize that AI alerts and TreeSHAP values identify **statistical warning signs** requiring analyst verification rather than confirmed proof of fraud.
- Refer reviewers to [DEPLOYMENT_READINESS_REPORT.md](docs/DEPLOYMENT_READINESS_REPORT.md) for the list of infrastructure changes required prior to public hosting.
