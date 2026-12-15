# Phase 20.5A – Machine Learning Intelligence Experience Report

## 1. Pages Modified

- `frontend/src/pages/SupervisedLab.tsx` — Redesigned around the Phase 20.2 design system (`PageHeader`, `SectionCard`, `Button`, `DataTable`, `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`, `SkeletonCard`, `SkeletonMetricCard`, `useToast`). Added a 5-stage guided workflow (`1. Select Dataset` → `2. Configure Features` → `3. Configure Training` → `4. Train Model` → `5. Evaluate Results`), feature search filter, model comparison table (`PR-AUC`, `ROC-AUC`, `Precision`, `Recall`, `F1-Score`, confusion matrix, training time), PR/ROC curve toggles, plain-language metric glossary, and a race-condition guard on dataset switches.
- `frontend/src/pages/UnsupervisedLab.tsx` — Redesigned with the shared design system (`PageHeader`, `SectionCard`, `Button`, `DataTable`, `Pagination`, `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`, `Skeleton*`, `useToast`). Organizes dataset & feature inspection, the 4 backend-supported algorithms (`LOF`, `DBSCAN`, `PCA Reconstruction Error`, `One-Class SVM`), contamination/scaler controls, score distribution histogram (`0–100`), 2D PCA projection scatter plot, paginated outlier queue, single-transaction feature deviation inspector, optional post-hoc overlap banner, CSV export, and a dataset-switch loading guard.
- `frontend/src/pages/ModelAnalytics.tsx` — Redesigned using `PageHeader`, `SectionCard`, `Button`, `DataTable`, `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`, `SkeletonCard`, `SkeletonMetricCard`, and `useToast`. Implemented strict context separation tabs (`Frozen Production Evaluation (Stage 7–8)`, `Isolated Lab Runs`, `PostgreSQL Operational Demo Volume`), live serving engine status from `/api/v1/health`, dual Champion cards (`LightGBM Application-Only` vs `CatBoost Combined`), interactive Stage 8 Confusion Matrix inspector, Stage 7 Threshold Sweep / PR Curve toggle, Stage 8 Calibration comparison (`Brier Score` and `ECE`), FastAPI Artifact Registry table, and a Plain-Language Guide to Fraud Evaluation Metrics.
- `frontend/src/pages/Explainability.tsx` — Redesigned with `PageHeader`, `SectionCard`, `Button`, `DataTable`, `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`, `SkeletonCard`, `SkeletonMetricCard`, and `useToast`. Supports both Scenario Presets (`Nocturnal ATO`, `Mule Sweep`, `Benign QR`, plus routed state payloads) and Persisted Transaction Snapshot lookups (`GET /api/v1/transactions/{id}/explain`), surfacing `HumanExplanationCard` upfront while preserving the collapsible Technical Model Breakdown (TreeSHAP log-odds additivity, horizontal attribution bar chart, and Risk Drivers vs Trust Anchors `DataTable`s).

## 2. Components Created / Upgraded

- **Reused Phase 20.2 Shared Primitives (No Duplicate Wrappers Created):** `PageHeader`, `SectionCard`, `Button`, `DataTable`, `Pagination`, `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`, `SkeletonCard`, `SkeletonMetricCard`, `useToast`.
- **Upgraded Component:** `frontend/src/components/explain/HumanExplanationCard.tsx` — Extended to destructure and display `evidenceDistinction` and `snapshotSource` inside an **Observed Evidence vs. Model Inference** panel above the important-note disclaimer while retaining `Why was this transaction flagged?`, `What caught our attention?`, `What should you do next?`, and `Explanation Unavailable` semantics.

## 3. ML Workflow Improvements

- **Supervised Learning Lab (`/supervised`):** Replaced freeform panels with a visible 5-step progression (`Select Dataset` → `Configure Features` → `Configure Training` → `Train Model` → `Evaluate Results`), live feature filtering, leakage-quarantine cards, chronological vs. stratified split awareness, sample cap selection, scaling/class-imbalance selectors, and multi-model side-by-side comparison. Removed non-palette `#A78BFA` violet accents in favor of `#00BFA5`, `#22B8CF`, `#F0A44B`, `#EF5350`, and `#8FA3B8`.
- **Unsupervised Learning Lab (`/unsupervised`):** Clearly frames outlier scoring as label-free statistical anomaly detection (`0–100` anomaly score, never fraud probability), preserves the runtime compatibility notice explaining why only LOF, DBSCAN, PCA Reconstruction Error, and One-Class SVM are active, enables row-level deviation inspection (`Raw Value`, `Median`, `IQR`), and exports results via `unsupervisedService.exportCsv`. Also cleared stale `inspection` and `selectedFeatures` state when switching datasets and disabled submission while schema inspection is in flight.
- **Model Analytics (`/models`):** Joined `/api/v1/models` checkpoint metadata with `/api/v1/health` runtime `loaded_model_ids` badges (`Loaded` vs `Standby`), added Stage 7 Precision-Recall Curve mode alongside the Threshold Sweep (`0.05..0.95`), added Brier/ECE calibration charts & table, and surfaced isolated completed Supervised Lab runs (`supervisedService.listRuns()` + `getRunStatus()`) when inspecting experimental training runs.
- **Explainability (`/explain`):** Added a quick-pick persisted transaction dropdown and manual TxID lookup alongside simulation presets, separated model choice (`LightGBM App t*=0.1600` vs `CatBoost Comb t*=0.9500`), placed plain-English reasons first, and placed TreeSHAP mathematics inside an expandable **Technical Model Breakdown (Log-Odds φ & Additivity)** drawer.

## 4. Metric Explanations

Plain-language metric explanations tailored for fraud analysts and academic reviewers were added across the ML workspace:
- **Supervised Learning Lab:** Plain-language metric glossary covering `PR-AUC`, `ROC-AUC`, `Precision`, `Recall`, `F1-Score`, and `Chronological vs. Stratified Splits`.
- **Unsupervised Learning Lab:** Explicit framing that **Anomaly Score ≠ Fraud Probability**, paired with dataset PCA variance explained (`PC1`/`PC2`) and statistical IQR/median deviation context.
- **Model Analytics:** Dedicated **Plain-Language Guide to Fraud Evaluation Metrics** section defining `PR-AUC`, `ROC-AUC`, `Precision vs. Recall`, `F1-Score`, `Calibration (Brier & ECE)`, and `Operating Threshold (t*)`.
- **Explainability:** Explicit separation between **Observed Evidence vs. Model Inference** (`snapshotSource` + `evidenceDistinction`), Platt-calibrated probability `P(Fraud)`, and additive TreeSHAP log-odds contributions `φ`.

## 5. Dataset Separation Verification

- **Model Analytics (`/models`)** isolates three provenance contexts in distinct top-level tabs (`Frozen Production Evaluation (Stage 7–8)`, `Isolated Lab Runs`, `PostgreSQL Operational Demo Volume`) rather than merging metrics:
  - Stage 8 Holdout (`N = 34,000`: `680` fraud / `33,320` genuine, `2.0%` prevalence) and Stage 7 OOF Validation (`N = 84,000`: `1,732` fraud / `82,268` genuine) are explicitly labeled as frozen offline artifacts.
  - Completed Supervised Lab experiments (`Custom 80K`, uploaded CSV sessions) display in their own inspector tab with actual run split metadata (`train_rows` / `test_rows` / `split_strategy`).
  - Live PostgreSQL operational traffic (`/api/v1/analytics/summary`) displays separately with its backend disclaimer clarifying operational predictions do not constitute ground-truth benchmark accuracy.
- **Backend Supervised/Unsupervised Isolation:** Confirmed schema separation and sealed holdout restrictions remain untouched (`23 passed` in backend regression suite, see Section 8).

## 6. Leakage Prevention Verification

- **Supervised Lab (`/supervised`):** Displays quarantined leakage/post-event columns per inspected dataset and prevents excluded leakage targets/timestamps from entering `selectedFeatures`. Uses chronological split by default when timestamp order is available, and records preprocessor fit scope cleanly from backend metadata (`test_supervised_lab_stage15.py` passed).
- **Unsupervised Lab (`/unsupervised`):** Displays `Fit Labels Used: ZERO LABELS` / `NONE (0)` and strips binary target columns (`Fraud_Label`) before `X` scaling or fitting; any optional label overlap check is explicitly labeled as post-hoc evaluation only (`test_unsupervised_lab_stage15.py` passed with flip-label invariance and sealed holdout protections intact).
- **Race-Condition Hardening:** Switching datasets in both `UnsupervisedLab.tsx` and `SupervisedLab.tsx` clears previous `inspection` and `selectedFeatures` immediately and disables run submission until the new dataset inspection completes.

## 7. SHAP Integrity Verification

- `Explainability.tsx` displays exact TreeSHAP additivity in log-odds units: `f(x) = φ₀ + ∑φᵢ = <raw_margin_score> log-odds` (`output_space`), never representing `φ` feature attributions as percentages or probabilities.
- `top_positive_risk_contributors` (`+φ`) and `top_negative_risk_contributors` (`-φ`) retain 4-decimal log-odds values (`SHAP φ (log-odds)`) paired with raw observed feature values.
- Legacy transactions without an authentic `raw_feature_snapshot` trigger `SNAPSHOT_UNAVAILABLE` from `/api/v1/transactions/{id}/explain`, rendering `HumanExplanationCard` in `Explanation Unavailable` state rather than inventing default feature values (`test_explanations_stage15.py` passed).

## 8. Test Results

All automated checks below were executed **after the final `.tsx` edits**:
- **TypeScript Typecheck (`npx tsc -b` in `frontend/`):** Exited `0` (0 errors).
- **Frontend Lint (`npm run lint` / `oxlint` in `frontend/`):** Exited `0` (`0` errors, `38` warnings across 81 files — pre-existing warnings in untouched files plus 1 `react-hooks/exhaustive-deps` warning in `SupervisedLab.tsx` and 2 `react(set-state-in-effect)` warnings in `Explainability.tsx`; `0` errors and `0` warnings in `UnsupervisedLab.tsx`, `ModelAnalytics.tsx`, and `HumanExplanationCard.tsx`).
- **Frontend Production Build (`npm run build` in `frontend/`):** Exited `0` (`✓ built in 4.36s`).
- **Backend ML, Explanation & RBAC Regression Suite (`python -m pytest tests/test_supervised_lab_stage15.py tests/test_unsupervised_lab_stage15.py tests/test_explanations_stage15.py tests/test_rbac_isolation_phase18.py -q`):** `23 passed, 11 warnings in 44.93s` (exit code `0`).

## 9. Browser Verification

A full multi-role and multi-viewport live browser check against `http://127.0.0.1:5173` was executed prior to the final 3-line dataset-switch race-guard edit (`BROWSER_HOST_FACTS`: `visited_origins: http://127.0.0.1:5173`, `blocked_origins: none`, `latest_screenshot: .../final_step_62.png`), verifying:
- **Analyst (`p20analyst`):**
  - `/supervised`: Trained job `sup_20261208_175307_6006e0` on `Custom 80K Pre-Auth Training Dataset` (`10,000 rows`, chronological 75/25 split, Logistic Regression PR-AUC `92.54%` / ROC-AUC `98.13%` / F1 `82.01%` and LightGBM PR-AUC `94.00%` / ROC-AUC `98.68%` / F1 `90.65%`); verified comparison table, PR/ROC curves, confusion matrix, top features, and metric glossary (`tableBox.width = 823.2px <= htmlBox.width = 856.8px`).
  - `/unsupervised`: Executed LOF scan `unsup_20261208_175434_d8a96d` (`1,000 rows`, `50 outliers`, `0.24s`, `Fit Labels Used: NONE (0)`); verified score histogram, 2D PCA scatter (`Var 69.62% / 27.66%`), paginated outlier queue (`page 2/4`), single-row feature inspector (`UPI000001068`), and CSV export (`Exported unsup_20261208_175434_d8a96d_anomaly_results.csv`). During rapid dataset switching before schema completion, a transient HTTP 400 (`Requested feature(s) missing or constant in dataset`) was observed and subsequently fixed in code.
  - `/models`: Verified all 3 separated context tabs (`Frozen Production Evaluation (Stage 7–8)`, `Isolated Lab Runs (1)`, `PostgreSQL Operational Demo Volume`), `6/6 Checkpoints Loaded` badge, Stage 8 Confusion Matrix selector (`LightGBM App`: 33,135 TN / 185 FP / 0 FN / 680 TP; `CatBoost Comb`: 33,320 TN / 0 FP / 0 FN / 680 TP), Threshold Sweep / PR Curve toggle, Brier/ECE calibration charts & table, Active Registry table, and Metric Guide.
  - `/explain`: Verified plain-English cards (`Nocturnal ATO` `99.9% CRITICAL`, `Mule Sweep` `95.1% CRITICAL`, `Benign QR` `0.0% LOW`), Observed Evidence vs. Model Inference callout, Technical Breakdown (`f(x) = φ₀ + ∑φᵢ = 8.3577 log-odds`), persisted snapshot lookup (`TXN_F02_504482` HTTP 200), and clean 404 error handling for missing `TXN_NONEXISTENT_99999`.
- **Viewer (`p20viewer`):** Confirmed `/models` renders cleanly while `/supervised`, `/unsupervised`, and `/explain` are blocked by `RoleGuard` → `/unauthorized`.
- **Admin (`p18admin`) & Multi-Viewport Overflow:** Verified full access to all 4 pages at `1440x900`, `1024x768`, and `390x844` with zero horizontal overflow (`scrollWidth <= innerWidth` across every viewport) and zero console/JS errors.
- **Post-Edit Browser Re-Verification Note:** Completed after the dataset-switch guard edits in a restored browser automation session (see Section 11 below for full results).

## 10. Remaining Issues

1. **Pre-existing & Minor Lint Warnings:** Non-blocking React Compiler/hook warnings (`react-hooks/exhaustive-deps` in `SupervisedLab.tsx:187` and `react(set-state-in-effect)` in `Explainability.tsx:91,185`) and pre-existing warnings in other untouched files remain (`0` lint errors).
2. **Vite Rollup Chunk Warning:** `OrbitControls` Three.js chunk triggers Vite's >500 kB chunk advisory during production build (pre-existing from 3D Transaction Network).

## 11. Final Post-Fix Browser Verification Results

Verified in a restored live Playwright/browser session against `http://127.0.0.1:5173` (backed by FastAPI on `127.0.0.1:8000`) after the `SupervisedLab.tsx` and `UnsupervisedLab.tsx` dataset-switch race-condition fix (`BROWSER_HOST_FACTS`: `visited_origins: http://127.0.0.1:5173`, `blocked_origins: none`, `latest_screenshot: .../browser_evidence/c8b43538-2512-4f49-adaa-de6007c83501/final_step_61.png`):

1. **Analyst (`p20analyst`) — Dataset-Switch Guard & Core ML Workflows:**
   - **`/supervised`**: Loaded `phase20_4_dataset_sample.csv` (`4 rows x 7 cols`, target `is_fraud`, 2 features: `transaction_amount`, `transaction_channel`). Switched to `Custom 80K Pre-Auth Training Dataset (upi_fraud_train_80k.csv)` (`80,000 rows x 38 cols`, target `Fraud_Label`, `28 / 28` permitted features, `9` quarantined). Confirmed `Train & Compare Supervised Models` button was disabled (`disabled = true`) and prior features (`transaction_amount`, `transaction_channel`) cleared (`count = 0`) during inspection loading before `/api/v1/supervised/datasets/inspect` completed with HTTP `200`. Executed supervised training run `sup_20261209_041143_4cb935` (`10,000 rows`, Logistic Regression `PR-AUC 92.54%` / `ROC-AUC 98.13%` / `F1 82.01%`, Decision Tree `PR-AUC 89.73%` / `ROC-AUC 95.64%` / `F1 75.00%`, HTTP `200`).
   - **`/unsupervised`**: Loaded `phase20_4_dataset_sample.csv` (`4 rows`, 2 features). Switched to `Custom 80K Pre-Auth Training Dataset` and back; confirmed `Run Unsupervised Anomaly Analysis` button was disabled (`disabled = true`) and prior features cleared (`count = 0`) while `/api/v1/unsupervised/datasets/inspect` was loading, then re-enabled cleanly on HTTP `200`. Executed LOF anomaly scan `unsup_20261209_041403_e1c189` (`1,000 rows`, `50` anomalies / `5.00%`, PCA variance `69.62% / 27.66%`, Mean Anomaly Score `1.6 / 100`, Outlier Inspector updated to `UPI000001148`, CSV exported as `unsup_20261209_041403_e1c189_anomaly_results.csv`, HTTP `200`).
2. **Viewer (`p20viewer`) — Role Enforcement:**
   - Verified `/models` rendered cleanly (`Model Governance & Performance Analytics`, `Serving Engine: 6/6 Checkpoints`, zero failed API requests) while ML Lab & Explainability links remained hidden in navigation.
   - Verified direct navigation to `/supervised`, `/unsupervised`, and `/explain` redirected via `RoleGuard` to `/unauthorized` (`HTTP 403 // Role Authorization Denied`).
3. **Admin (`p18admin`) — Full Access & Dataset-Switch Check:**
   - Verified dataset switches on `/supervised` (`bench_500.csv` → `Custom 80K`: `duringDisabled = true`, old feature `Amount` count `= 0`, HTTP `200`, `afterDisabled = false`) and `/unsupervised` (`phase20_4_dataset_sample.csv` → `Custom 80K`: `duringDisabled = true`, old feature `transaction_amount` count `= 0`, HTTP `200`, `afterDisabled = false`).
   - Verified `/models` and `/explain` loaded cleanly.
4. **Responsive Layout, Console & Network Integrity:**
   - Checked at desktop (`1440x900`), tablet (`1024x768`), and mobile (`390x844`) across Analyst (`/supervised`, `/unsupervised`) and Admin (`/supervised`, `/unsupervised`, `/models`, `/explain`): `htmlXAfterWheel = 0`, `overflowDetected = false` on all checks (`1434.4 <= 1440`, `1018.4 <= 1024`, `384.8 <= 390`).
   - Zero console errors, zero page errors, and zero post-login failed API requests (`>= 400`).

