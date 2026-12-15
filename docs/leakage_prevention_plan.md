# Target & Temporal Leakage Prevention Plan (`docs/leakage_prevention_plan.md`)

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Milestone:** Stage 1 — Architecture and Feature Specification  
**Version:** 2.1 (Research-Grade Simulation Framework)  
**Document:** `docs/leakage_prevention_plan.md`  
**Date:** November 2026  
**Status:** Leakage Prevention Protocol Approved — 8 Expanded Multi-Dimensional Verification Gates

---

## 1. Threat Modeling & The Failure of Univariate Verification Alone

Data leakage in machine learning occurs when information from outside the training dataset or information unavailable at real-time decision time is inadvertently accessible during model training. In payment fraud detection, leakage results in inflated experimental metrics that completely fail when deployed on live banking switches.

> [!WARNING]
> **Methodological Mandate: Univariate ROC-AUC Alone Is Insufficient.**
> Evaluating individual feature AUCs or linear correlations cannot detect:
> 1. **Non-linear bivariate or multivariate cheats** (e.g., pairs of features whose XOR or quotient trivially encodes the target while individual features look balanced).
> 2. **Target leakage through audit strings or scenarios** inadvertently left in categorical encoders.
> 3. **Pipeline state leakage** (e.g., scalers fit on full data, or temporal shuffling across dates).
> 4. **Permutation invariance failures** where models learn noise artifacts that persist even when targets are randomized.
>
> Therefore, this framework enforces a **multi-dimensional leakage verification protocol** combining information theory (Mutual Information), non-linear association statistics (Cramér's $V$), multivariate baseline bounds, target-shuffle permutation tests, and automated boundary tests.

```mermaid
flowchart TD
    subgraph MultiDimensionalDefense ["Expanded Multi-Dimensional Leakage Defense Framework"]
        direction TB
        G1["Gate 1: Explicit Quarantine of Target & Scenario Metadata"]
        G2["Gate 2: Pre-Authorization Information Quarantine"]
        G3["Gate 3: Continuous Causal History (No Partition Resets)"]
        G4["Gate 4: Backward-Looking Rolling Windows"]
        G5["Gate 5: Strict Chronological 70:15:15 Partitioning"]
        G6["Gate 6: Transformer Isolation (Fit on Train Only)"]
        G7["Gate 7: Information-Theoretic & Association Bounds (MI, Cramér's V)"]
        G8["Gate 8: Permutation & Multivariate Sanity Tests (Target Shuffle, LinReg)"]
    end
```

---

## 2. The 8 Mandatory Architectural Safeguards

### Gate 1: Explicit Quarantine of Target & Scenario Metadata
- **The Rule:** No feature in the ML input matrix shall be created by copying, scaling, encoding, or mathematically transforming the ground truth label `is_fraud`.
- **Explicit Scenario Quarantine:** The column `fraud_scenario` (e.g., `"F01_ACCOUNT_TAKEOVER"`, `"F08_MULE_ACCOUNT"`) explicitly identifies the presence and specific taxonomy of fraud. It is **quarantined as a non-ML simulation audit field**. It must never be one-hot encoded, target encoded, or included in feature sets.
- **Forensic Audit Text Isolation:** `fraud_attribution_notes` exists strictly for human audit and explainability benchmarking. It is programmatically dropped prior to ML preprocessing.

### Gate 2: Pre-Authorization Information Quarantine
- **The Rule:** An ML input feature must represent data strictly available to the Remitter Bank at the millisecond the authorization request is received.
- **Strictly Quarantined Post-Authorization Attributes:**
  - `sender_balance_after`: Requires transaction debit execution. **Excluded**.
  - `receiver_balance_after`: Interbank beneficiary state invisible to remitter. **Excluded**.
  - `post_txn_status` (`AUTHORIZED`, `DECLINED`, `INSUFFICIENT_FUNDS`): Settlement clearing outcome. **Excluded**.
  - `chargeback_reported_flag`: Victim reports occur days or weeks later. **Excluded**.
  - `victim_complaint_timestamp`: Post-event timeline metadata. **Excluded**.

### Gate 3: Continuous Causal History Across Boundaries (No Partition Resets)
- **The Rule:** For user $u$ at transaction $i$, any historical aggregation (mean, std, max, count) must strictly include only transactions $j$ where $t_j < t_i$.
  $$\text{hist\_avg}_{u,i} = \frac{1}{i-1} \sum_{j=1}^{i-1} \text{amount}_{u,j}$$
  Enforced programmatically via `.shift(1)` prior to `.expanding()`:
  ```python
  df["sender_historical_avg_amount"] = (
      df.groupby("sender_id")["amount"]
      .transform(lambda s: s.shift(1).expanding().mean())
      .fillna(0.0)
  )
  ```
- **Boundary Continuity Guarantee:** Legitimate user histories are **never reset or wiped at partition boundaries** (Train $\to$ Val or Val $\to$ Test). Entity state evolves continuously across all 180 days ($4,320$ hours, January 1 to June 28, 2024 inclusive). When evaluating a transaction in the Test split (Days 153–180), its rolling history incorporates all previous genuine transactions of that user from Days 0–152. This strictly prevents artificial "cold-start" spikes while guaranteeing zero lookahead ($j < i$).

### Gate 4: Causal Backward-Looking Rolling Windows
- **The Rule:** Short-term velocity windows (10-minute, 1-hour, 24-hour) must be evaluated exclusively looking backwards: $[t_i - \Delta t, t_i)$.
- Transaction $i$ itself is **never counted** in `txn_count_last_10m` or `txn_amount_sum_last_10m`.
- Lookahead windowing (such as centering a window at $t_i \pm 30\text{m}$ or full-day grouping by `date_only`) is **strictly forbidden**.

### Gate 5: Strict Chronological 70:15:15 Partitioning
- **The Rule:** Under no circumstances shall `train_test_split(..., shuffle=True)` or standard random $k$-fold cross-validation be applied across the timeline.
- **Timeline Cutoffs:** The dataset is sorted by `['step', 'timestamp', 'transaction_id']` and split into three non-overlapping chronological segments:
  - **Train Partition (70%):** Transactions $1$ to $140,000$ (Days $0.00$ to $126.00$).
  - **Validation Partition (15%):** Transactions $140,001$ to $170,000$ (Days $126.01$ to $153.00$).
  - **Test Partition (15%):** Transactions $170,001$ to $200,000$ (Days $153.01$ to $180.00$).
- **Boundary Guarantees:**
  $$\max(t_{\text{train}}) \le \min(t_{\text{val}}) \quad \text{and} \quad \max(t_{\text{val}}) \le \min(t_{\text{test}})$$

### Gate 6: Preprocessing Transformer Isolation
- **The Rule:** All numerical scaling (`RobustScaler`, `StandardScaler`), categorical encoders (`OneHotEncoder`), and anomaly detector baselines (`RobustZScoreDetector`, `TruncatedSVD`) must be **fitted exclusively on the training partition**.
- Validation and test partitions must only be transformed via `.transform()` using frozen training parameters.
- If oversampling (`SMOTENC`) is utilized, it must be applied **strictly to the training partition**; validation and test partitions must remain completely un-resampled at their natural 2.0% imbalance.

### Gate 7: Information-Theoretic & Association Bounds
- **Mutual Information (MI) Analysis:** For every continuous and discrete feature $X_k$, the mutual information with target $Y = \text{is\_fraud}$ is computed:
  $$I(X_k; Y) = \sum_{y \in \{0, 1\}} \int p(x, y) \log \left(\frac{p(x, y)}{p(x)p(y)}\right) dx$$
  **Acceptance Threshold:** $I(X_k; Y) \le 0.15 \text{ nats}$ for all $k$. Any feature with $I(X_k; Y) > 0.15$ indicates near-deterministic target encoding and is flagged for immediate review.
- **Non-Linear Categorical Association (Cramér's $V$):** For all categorical features:
  $$V = \sqrt{\frac{\chi^2}{n \cdot \min(k-1, r-1)}} \le 0.65$$
  Ensures no categorical column directly correlates with fraud.

### Gate 8: Permutation & Multivariate Sanity Tests
- **Target-Shuffle Permutation Test:** To prove the absence of structural index leakage or data ordering artifacts, the target vector $Y$ is randomly permuted ($\tilde{Y} = \text{permute}(Y)$). A baseline LightGBM model trained on $\tilde{Y}$ must exhibit:
  $$\text{ROC-AUC}_{\text{shuffled}} \in [0.48, 0.52] \quad \text{and} \quad \text{PR-AUC}_{\text{shuffled}} \in [0.017, 0.023]$$
  If the model achieves AUC $> 0.55$ on shuffled targets, the pipeline contains structural index leakage.
- **Multivariate Linear Baseline Bound:** A simple $L_2$-regularized Logistic Regression model trained on all 47 raw pre-authorization features must exhibit:
  $$\text{ROC-AUC}_{\text{linear\_baseline}} \le 0.85$$
  Ensures that fraud cannot be trivially separated by a simple hyperplane, confirming that complex, multi-feature non-linear interactions are required.
- **Duplicate & Near-Duplicate Detection:** Automated validation verifies:
  1. Exactly $0$ duplicate `transaction_id` values.
  2. Exactly $0$ identical $(timestamp, sender_id, receiver_id, amount)$ tuples.
  3. Near-duplicate distance checking to ensure high-frequency fraud (F03) reflects genuine time displacement rather than copy-pasted rows.

---

## 3. Quarantined Feature Exclusion Table

The following table explicitly codifies which columns from the 57-column raw dataset schema must be excluded when building the $X$ feature matrix for machine learning:

| Column Name | Quarantine Reason | Risk if Included | Enforcement Mechanism |
| :--- | :--- | :--- | :--- |
| `transaction_id` | Unique Primary Key | High-cardinality memorization / tree-split noise | Programmatic drop in `step4_feature_engineering` |
| `timestamp` | Absolute Datetime | Direct temporal memorization across months | Decomposed into cyclical step/hour/dow; raw dropped |
| `sender_id` | Categorical User Key | Overfitting to specific synthetic consumer tokens | Used strictly for causal groupby; raw dropped |
| `receiver_id` | Categorical Recipient Key | Memorization of specific mule/merchant handles | Used strictly for counterparty graph; raw dropped |
| `device_id` | Hardware Hash Key | Memorization of specific device strings | Decomposed into device risk flags; raw dropped |
| `is_fraud` | **Target Variable** | Direct Target Leakage (Infinite Cheating) | Quarantined as prediction target $y$ |
| `fraud_scenario` | Target Taxonomy Tag | Direct Target Leakage (Categorical cheat) | Strictly barred from ML; audit metadata only |
| `fraud_attribution_notes` | Forensic Audit Log | Direct Text Target Leakage | Strictly barred from ML; audit log only |
| `simulation_split` | Split Partition Metadata | Cross-partition leakage / label alignment cheat | Partitioning index only; excluded from $X$ |
| `post_txn_status` | Post-Authorization Settlement | Post-transaction lookahead leakage | Strictly quarantined; excluded from $X$ |

---

## 4. Summary: The 47 Approved Pre-Authorization ML Features

When the above 10 columns (including the target) are quarantined, exactly **47 valid pre-authorization features** remain for machine learning:

$$\begin{aligned}
\text{Transaction Info (5):} &\quad \text{step}, \text{hour\_of\_day}, \text{day\_of\_week}, \text{is\_weekend}, \text{amount} \\
\text{Sender/Receiver Context (4):} &\quad \text{transaction\_type}, \text{channel}, \text{merchant\_category}, \text{receiver\_is\_merchant} \\
\text{Account Information (5):} &\quad \text{sender\_account\_age\_days}, \text{sender\_bank}, \text{receiver\_bank}, \text{is\_interbank}, \text{sender\_balance\_before} \\
\text{Device Telemetry (4):} &\quad \text{device\_os}, \text{is\_device\_rooted}, \text{is\_emulator}, \text{device\_app\_version\_outdated} \\
\text{Network Information (4):} &\quad \text{network\_type}, \text{is\_vpn\_or\_proxy}, \text{ip\_reputation\_score}, \text{sim\_card\_carrier} \\
\text{Geographic Information (5):} &\quad \text{sender\_state}, \text{geo\_distance\_from\_home\_km}, \text{geo\_distance\_from\_last\_txn\_km}, \\
&\quad \text{speed\_from\_last\_txn\_kmh}, \text{is\_unusual\_location} \\
\text{Historical Behaviour (7):} &\quad \text{sender\_historical\_txn\_count}, \text{sender\_historical\_avg\_amount}, \text{sender\_historical\_std\_amount}, \\
&\quad \text{sender\_historical\_max\_amount}, \text{amount\_to\_historical\_avg\_ratio}, \\
&\quad \text{amount\_to\_historical\_max\_ratio}, \text{balance\_utilization\_ratio} \\
\text{Velocity Windows (6):} &\quad \text{txn\_count\_last\_10m}, \text{txn\_amount\_sum\_last\_10m}, \text{txn\_count\_last\_1h}, \\
&\quad \text{txn\_amount\_sum\_last\_1h}, \text{txn\_count\_last\_24h}, \text{txn\_amount\_sum\_last\_24h} \\
\text{Risk Indicators (7):} &\quad \text{is\_first\_interaction\_with\_receiver}, \text{receiver\_age\_days}, \text{receiver\_distinct\_senders\_last\_24h}, \\
&\quad \text{receiver\_inflow\_to\_outflow\_ratio\_24h}, \text{is\_nocturnal\_transaction}, \text{is\_new\_device\_for_user}, \\
&\quad \text{device\_distinct\_users\_count} \\
\hline
\mathbf{Total\ ML\ Features:} &\quad \mathbf{47\ Features\ (All\ Strictly\ Pre-Authorization\ \&\ Causal)}
\end{aligned}$$

---

## 5. Automated Verification Test Specifications (V01 to V08)

Prior to accepting any generated dataset, the automated validation suite executes the following 8 verification tests:

| Test ID | Test Name | Invariant Verified | Passing Threshold |
| :---: | :--- | :--- | :---: |
| **V01** | **Future Perturbation Test** | Modifying transaction amount at $t_{i+1}$ yields exactly zero change in feature vector $\mathbf{x}_i$. | Difference $\equiv 0.0$ across all 47 ML features. |
| **V02** | **Boundary Disjointness** | Partition index sets satisfy $\mathcal{I}_{\text{train}} \cap \mathcal{I}_{\text{val}} = \emptyset$ and $\mathcal{I}_{\text{val}} \cap \mathcal{I}_{\text{test}} = \emptyset$. | $100\%$ disjoint, non-overlapping. |
| **V03** | **Quarantined Column Absence** | No forbidden column (`is_fraud`, `fraud_scenario`, `fraud_attribution_notes`, `post_txn_status`) in $X$. | Zero forbidden columns in ML matrix. |
| **V04** | **Univariate AUC Bound** | No single feature exhibits univariate ROC-AUC $\ge 0.90$. | All univariate AUCs $< 0.90$. |
| **V05** | **Mutual Information Bound** | Mutual information $I(X_k; Y)$ bounded. | $I(X_k; Y) \le 0.15 \text{ nats}$ for all $k$. |
| **V06** | **Target-Shuffle Permutation** | Model trained on permuted labels collapses to random chance. | $\text{ROC-AUC} \in [0.48, 0.52]$, $\text{PR-AUC} \in [0.017, 0.023]$. |
| **V07** | **Multivariate Baseline Bound** | Simple linear model cannot trivially solve the task. | $\text{ROC-AUC}_{\text{logistic}} \le 0.85$. |
| **V08** | **Zero Exact Duplicates** | No duplicate IDs or duplicate feature vectors. | Duplicate row count $\equiv 0$. |
