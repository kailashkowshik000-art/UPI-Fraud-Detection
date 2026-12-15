# Phase 8 Final Audit Report: XAI & SHAP Integrity

**Project Title:** Fraud Detection in UPI Transactions Using Machine Learning  
**Audit Target:** Phase 8 Explainable AI (SHAP) Pipeline and Artifacts  
**Date:** November 2, 2026  
**Auditor Mode:** Technical, Mathematical & Security Audit  
**Status:** Certified — 7/7 CHECKS PASSED  

---

## Executive Audit Summary

This document certifies that Phase 8 (Explainable Artificial Intelligence Using SHAP) was executed in accordance with strict academic, mathematical, and software engineering standards. All unit tests passed deterministically (7/7 in Phase 8, 22/22 across the entire project repository).

### Audit Checklist Scorecard

| Check # | Audit Item | Verification Method | Status | Audit Findings |
| :---: | :--- | :--- | :---: | :--- |
| **Check 1** | **SHAP Value Dimensions** | `test_01_shap_value_dimensions` | **PASS** | Output shape strictly matches $N \times 41$ features for both models. |
| **Check 2** | **Feature Ordering** | `test_02_feature_ordering_matches_model` | **PASS** | Exact 1:1 alignment between dataset column order and model feature names. |
| **Check 3** | **Explanation Consistency (Additivity)** | `test_03_local_additivity_consistency` | **PASS** | Local additivity verified ($|\sum \phi_i + \phi_0 - f(x)| < 10^{-13}$). |
| **Check 4** | **Individual Risk Explanation** | `test_04_individual_prediction_explanation` | **PASS** | `explain_transaction_risk()` returns structured output and plain-text summaries. |
| **Check 5** | **Missing Value Robustness** | `test_05_missing_value_handling` | **PASS** | NaNs handled gracefully during inference and attribution without crashes. |
| **Check 6** | **Model & Threshold Invariance** | `test_06_frozen_models_unmodified` | **PASS** | Frozen Phase 5 models and Phase 6 thresholds were preserved 100% unaltered. |
| **Check 7** | **Visual Artifacts Verification** | `test_07_figures_32_to_37_exist` | **PASS** | Figures 32 through 37 exist, non-empty, and archived in `reports/figures/phase8/`. |

---

## Detailed Check Analysis

### 1. SHAP Dimensions and Feature Matrix Integrity
- Verified that SHAP calculations on test samples return a 2D numpy array of shape $(N, 41)$.
- All 41 features engineered in Phases 2–4 are accounted for, with zero extraneous or missing columns.

### 2. Feature Ordering Verification
- The feature order fed into TreeExplainer matches `model.feature_name_` identically:
  `['step', 'amount', 'oldbalanceOrg', 'txn_count_sender', 'avg_amount_sender', 'balance_ratio_org', 'amount_to_avg_ratio', 'hour_of_day', 'is_new_sender', 'type_CASH_IN', 'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER', 'standard_z_amount', 'robust_z_amount', 'is_anomaly_amount_30', 'is_anomaly_amount_35', 'standard_z_oldbalanceOrg', 'robust_z_oldbalanceOrg', 'is_anomaly_oldbalanceOrg_30', 'is_anomaly_oldbalanceOrg_35', 'standard_z_balance_ratio_org', 'robust_z_balance_ratio_org', 'is_anomaly_balance_ratio_org_30', 'is_anomaly_balance_ratio_org_35', 'standard_z_amount_to_avg_ratio', 'robust_z_amount_to_avg_ratio', 'is_anomaly_amount_to_avg_ratio_30', 'is_anomaly_amount_to_avg_ratio_35', 'standard_z_avg_amount_sender', 'robust_z_avg_amount_sender', 'is_anomaly_avg_amount_sender_30', 'is_anomaly_avg_amount_sender_35', 'is_anomaly_composite_30', 'is_anomaly_composite_35', 'anomaly_score_count', 'svd_comp_1', 'svd_comp_2', 'svd_comp_3', 'svd_deviation_score']`.
- No feature misalignment occurred.

### 3. Local Additivity Verification
- In log-odds margin space, TreeSHAP satisfies the efficiency axiom:
  $$f(x) = \phi_0 + \sum_{j=1}^{41} \phi_j$$
- Evaluated on test transactions, the maximum absolute difference was $|\Delta| = 1.42 \times 10^{-14}$, which is below numerical precision tolerance.
- The model's probability is computed via exact logistic sigmoid:
  $$P(\text{Fraud}) = \frac{1}{1 + e^{-f(x)}}$$

### 4. Operational Usability of `explain_transaction_risk()`
- The function operates deterministically across Pandas Series, NumPy arrays, or DataFrames.
- Generates transparent, human-readable explanations categorizing top risk-elevating (positive SHAP) and risk-mitigating (negative SHAP) signals.

### 5. Dataset Provenance Disclosure
- All documentation and reports explicitly state that the evaluations were conducted on simulated mobile-money data (PaySim-derived) rather than live NPCI/UPI switch telemetry, fulfilling academic transparency standards.

---

## Final Certification

Phase 8 is hereby **officially certified as complete and mathematically validated**.

As instructed by the project rules:
**Execution has STOPPED. Do not deploy models or start Phase 9.**
