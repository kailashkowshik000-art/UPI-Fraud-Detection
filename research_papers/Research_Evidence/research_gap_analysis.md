# Research Gap Analysis — Supervised & Unsupervised UPI Fraud Detection

## Paper 1: Supervised Imbalance-Aware Learning & Explainable Model Comparison

| Gap ID | Existing Limitation in Literature / Practice | Demonstrated Evidence in Our Platform | Unresolved / Future Scope |
| :--- | :--- | :--- | :--- |
| **G1-1** | **ROC-AUC Illusion Under Severe Class Imbalance**: Standard metrics and `0.50` thresholds obscure false-positive overload at 1–2% fraud prevalence. | Evaluated PR-AUC + threshold sweeping (`Opt F1`, `Opt F2`, `Min Financial Cost`) across 6 GBDTs (`Phase 5–7` & `Stage 7–8`). | Cost ratios (`50:1` ₹1,000/₹20) are parameterized simulations rather than audited bank chargeback ledgers. |
| **G1-2** | **SMOTENC vs. Cost-Sensitive Trade-off Rarely Benchmarked Under Identical Leakage-Free Splits**: Synthetic oversampling can distort calibrated probabilities. | Head-to-head comparison on `70k/15k/15k` (`Phase 5–7`) and Platt-calibrated Stage 7 (`ECE` down to `0.00046` / `0.00002`). | Multi-seed variance across SMOTENC seeds was not run. |
| **G1-3** | **Black-Box Decisions & Technical-Only SHAP**: Raw log-odds SHAP is inaccessible to non-ML AML analysts. | Exact TreeSHAP (`|\Delta| < 10^-13`) paired with plain-English `HumanExplanationCard` & evidence-vs-inference guardrails. | User comprehension study with bank fraud analysts not yet conducted. |
| **G1-4** | **Single-Model Blindness & Unexplained Cross-Model Disagreements**: Switching models (e.g. App-Only 93f vs. Combined 95f) yields silent alert-count shifts. | Persistent `Model Disagreement Investigation` queue (`LIGHTGBM_ONLY_FRAUD`, `CATBOOST_ONLY_FRAUD`, `BOTH_FRAUD`) with dual-model SHAP comparison & audit trail. | Automated meta-learner / active-learning feedback from analyst resolutions not yet trained. |

---

## Paper 2: Unsupervised Anomaly Detection for Emerging UPI Fraud

| Gap ID | Existing Limitation in Literature / Practice | Demonstrated Evidence in Our Platform | Unresolved / Future Scope |
| :--- | :--- | :--- | :--- |
| **G2-1** | **Outlier Masking in Classical Z-Scores**: Heavy-tailed financial amounts inflate sample `std`, masking fraud (`47.46%` amount recall, `0.00%` balance-ratio recall). | `Robust Z-Score (MAD)` with 50% breakdown point raised `amount` recall to `92.09%` and `balance_ratio_org` recall to `100.00%` on `15,000` test rows. | Standalone MAD flags `47.48%` of traffic (`2.49%` precision), requiring downstream filtering. |
| **G2-2** | **Lookahead Leakage in Behavioral Profiling**: Computing user averages across full datasets leaks future transactions. | Causal `cumsum() - current` historical profiling + `TruncatedSVD (k=3)` (`66.28%` variance, `+24.0%` fraud deviation error) fitted strictly on training steps. | Real-time streaming state store (e.g. Redis) needed for sub-10ms online causal updates. |
| **G2-3** | **Label Contamination in Unsupervised Labs**: Analysts inadvertently include `Fraud_Label` or post-outcome fields in unsupervised matrices. | Hard quarantine in `UnsupervisedLabEngine` with verified flip-label invariance (`LOF`, `DBSCAN`, `PCA Reconstruction`, `One-Class SVM`). | `Isolation Forest`, `Deep Autoencoders`, and `K-Means` remain pending experiments. |
| **G2-4** | **Unlabelled Alert Triage & False-Positive Overload**: Unsupervised detectors produce high false-positive rates (`P = 0.048–0.179` on `N=5,000`). | Hybrid positioning: `is_anomaly_composite_30` as a zero-miss pre-filter (`52.5%` fast-path clearance) + post-hoc-only diagnostic evaluation. | End-to-end hybrid GBDT + LOF/OCSVM cascade benchmark on `synthetic_2026` pending. |
