# Stage 10: Model Integration & Serving Pipeline
## Machine Learning Serving Mechanics, Platt Calibration, and SHAP Integration

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Stage:** 10 — Backend Architecture and FastAPI Development  
**Audience:** Quantitative ML Engineers, Production Architects, Academic Reviewers  

---

## 1. Overview of Integrated Models

The Stage 10 backend serves models previously frozen during Stage 6 (Hyperparameter Optimization) and calibrated during Stage 7 (Threshold Optimization and Probability Calibration).

### Model Catalog & Tier Assignments

| Model Identifier | Algorithm | Tier / Deployment Context | Features | Calibrator | Optimal Threshold $t^*$ | Primary Objective |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `optimized_lightgbm_app` | LightGBM GBDT | **Application Champion (PSP Client)** | 93 | Platt (Logistic) | **0.16** | Minimize financial loss without central network telemetry |
| `optimized_catboost_combined` | CatBoost Oblivious Trees | **Central Champion (NPCI Clearing House)** | 95 | Platt (Logistic) | **0.95** | Maximize precision and network-level money-mule detection |
| `optimized_xgboost_app` | XGBoost GBDT | Secondary Application Benchmark | 93 | Platt (Logistic) | 0.08 | Comparative evaluation benchmark |
| `optimized_catboost_app` | CatBoost Oblivious Trees | Secondary Application Benchmark | 93 | Platt (Logistic) | 0.40 | Comparative evaluation benchmark |
| `optimized_xgboost_combined` | XGBoost GBDT | Secondary Central Benchmark | 95 | Platt (Logistic) | 0.85 | Comparative evaluation benchmark |
| `optimized_lightgbm_combined` | LightGBM GBDT | Secondary Central Benchmark | 95 | Platt (Logistic) | 0.70 | Comparative evaluation benchmark |

---

## 2. Online Preprocessing & Robust Transformation

To guarantee exact numerical consistency with training, online transactions undergo the identical mathematical transformation fitted strictly on $X_{\text{train}}$ (140,000 synthetic records) in Stage 4.

### 2.1. Continuous Robust Scaling
For every continuous numerical feature $x_i$, the online value is scaled using the frozen training median $m_i$ and interquartile range $\text{IQR}_i$:

$$z_i = \frac{x_i - m_i}{\text{IQR}_i} \quad \text{where } \text{IQR}_i = Q_{3,i} - Q_{1,i}$$

If $\text{IQR}_i < 10^{-6}$, the scale divisor defaults to $1.0$ to prevent numerical overflow.

### 2.2. Categorical Dummy Encoding
The 9 raw categorical columns are expanded into 57 binary dummy indicators conforming to `feature_mapping.json`:

$$\mathbf{D}_{\text{cat}} = [\mathbf{d}_{\text{transaction\_type}}, \mathbf{d}_{\text{channel}}, \mathbf{d}_{\text{merchant\_category}}, \mathbf{d}_{\text{sender\_bank}}, \mathbf{d}_{\text{receiver\_bank}}, \mathbf{d}_{\text{device\_os}}, \mathbf{d}_{\text{network\_type}}, \mathbf{d}_{\text{sim\_card\_carrier}}, \mathbf{d}_{\text{sender\_state}}]$$

If an unseen category arrives at inference, all corresponding dummy columns for that categorical group evaluate to 0 (zero-imputation for out-of-vocabulary levels), guaranteeing dimension stability.

### 2.3. Feature Slicing and Ordering
The concatenated feature vector $[z, b, d]$ is aligned to the exact column sequence recorded in:
- `results/stage6/models/feature_names_app.json` (93 columns)
- `results/stage6/models/feature_names_combined.json` (95 columns)

This ordering is validated via continuous automated unit tests.

---

## 3. Mathematical Extraction of Raw Decision Margins

Tree-based gradient boosting ensembles compute predictions in unconstrained real-valued margin space:

$$f(x) = \sum_{k=1}^K \beta_k T_k(x) \in (-\infty, +\infty)$$

Because probability calibration and SHAP explanations both operate directly on $f(x)$, the backend extracts $f(x)$ using library-specific primitives:

```python
# LightGBM: raw_score=True
margin = model.predict(X_df, raw_score=True)

# CatBoost: prediction_type="RawFormulaVal"
margin = model.predict(X_df, prediction_type="RawFormulaVal")

# XGBoost: output_margin=True
margin = model.predict(X_df, output_margin=True)
```

The uncalibrated logistic probability is then:

$$p_{\text{raw}} = \sigma(f(x)) = \frac{1}{1 + e^{-f(x)}}$$

---

## 4. Platt Probability Calibration Pipeline

In severe class imbalance (2% fraud prevalence), raw boosted tree probabilities suffer from distortion and under-confidence due to loss function reweighting (e.g. `scale_pos_weight` or focal loss).

To restore true empirical posterior risk estimates, Stage 7 fitted univariate logistic regression calibrators (Platt Scaling) mapping the raw margin $f(x)$ to well-calibrated probabilities:

$$\hat{p}_{\text{cal}} = \sigma(w \cdot f(x) + b) = \frac{1}{1 + e^{-(w \cdot f(x) + b)}}$$

Where $w$ and $b$ are the learned scaling weight and bias:

```python
# In prediction_service.py
margin_input = np.array([[raw_margin]], dtype=np.float64)
p_cal = float(calibrator.predict_proba(margin_input)[0, 1])
```

Unit testing confirms that $\hat{p}_{\text{cal}}$ maps monotonically with the raw decision margin, reducing Brier scores from $>0.12$ to $<0.008$.

---

## 5. Operational Thresholds and Cost Sensitivity

Rather than applying the arbitrary default threshold of $0.50$, the backend enforces the cost-optimal thresholds $t^*$ discovered in Stage 7 via financial loss minimization:

$$\text{Total Financial Loss} = \sum_{i} \left( FN_i \times \text{Amount}_i + FP_i \times C_{\text{investigation}} \right)$$

Where $C_{\text{investigation}} = \text{INR } 50.00$.

### Threshold Summary

1. **Application Champion (`optimized_lightgbm_app`): $t^* = 0.16$**
   - Because the PSP client lacks central mule telemetry, a lower threshold of $0.16$ is required to capture high-velocity account takeover (ATO) and fast credential theft attacks before funds leave the ecosystem.
2. **Combined Champion (`optimized_catboost_combined`): $t^* = 0.95$**
   - Central clearing house networks evaluate structural multi-sender funneling and liquidation ratios. The presence of network telemetry provides such extreme discriminatory separation that $t^* = 0.95$ eliminates false positives while maintaining over 96% fraud detection recall.

---

## 6. Real-Time Explainability via SHAP TreeExplainer

The backend integrates `shap.TreeExplainer` directly into the REST inference loop.

### 6.1. Additive Efficiency in Margin Space
In raw margin space $f(x)$, Shapley values obey exact local additivity:

$$f(x) = \phi_0 + \sum_{j=1}^M \phi_j$$

Where:
- $\phi_0$ is the base value (`explainer.expected_value`), representing the unconditional average margin across the training population ($\approx -10.18$ for LightGBM).
- $\phi_j$ is the local additive contribution of feature $j$.

Our automated test suite explicitly verifies this additivity condition:

```python
reconstructed_margin = base_val + sum(shap_attributions.values())
assert np.isclose(raw_margin, reconstructed_margin, atol=1e-3)
```

### 6.2. Non-Linear Sigmoid Derivative
Because Platt calibration applies a sigmoid transformation $\hat{p}_{\text{cal}} = \sigma(w \cdot f(x) + b)$, the sensitivity of calibrated probability to an individual feature's attribution $\phi_j$ is non-linear:

$$\frac{\partial \hat{p}_{\text{cal}}}{\partial \phi_j} = w \cdot \hat{p}_{\text{cal}} (1 - \hat{p}_{\text{cal}})$$

As mandated in Stage 9.1, the API documentation explicitly warns users that a SHAP attribution of $+1.5$ in margin space cannot be interpreted as a $+1.5\%$ shift in probability; near the decision threshold ($\hat{p} \approx 0.5$), the gradient is steepest ($\approx 0.25w$), while in extreme tails ($\hat{p} \approx 0.001$), the gradient approaches zero.

---

## 7. Central Network Telemetry Governance

The backend formalizes strict enterprise telemetry governance:

1. **Client PSP Environment (Application Tier):**
   - PSP client applications only have access to device sensors, user behavioral history, and sender-side bank data.
   - The default model is `optimized_lightgbm_app`.
   - The 2 central clearing house features (`receiver_inflow_to_outflow_ratio_24h` and `receiver_distinct_senders_last_24h`) are excluded from model evaluation.
2. **Central Clearing House Environment (Combined Tier):**
   - Central networks (NPCI / RBI) have full visibility across interbank transaction flows.
   - If a client explicitly selects `optimized_catboost_combined`, the backend validates that both central telemetry values are present and not `None`.
   - If missing, the request is rejected with `HTTP 422 Unprocessable Content`.
   - Median imputation is strictly prevented to avoid false confidence in unmonitored networks.
