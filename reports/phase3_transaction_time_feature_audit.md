# Technical Audit: Transaction-Time Feature Availability & Authorization Leakage Analysis

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Phase:** Phase 3 Post-EDA Technical Audit  
**Document:** `reports/phase3_transaction_time_feature_audit.md`  
**Date:** November 2026  
**Status:** Audit Completed — Awaiting User Confirmation Before Remediation  

---

## 1. Executive Summary & Objective

In production real-time banking environments, particularly on the **Unified Payments Interface (UPI)** network managed by the **National Payments Corporation of India (NPCI)** and issuing Payment Service Provider (PSP) banks, fraud scoring must execute **in-flight** (typically within a strict SLA of 50–100 milliseconds) **BEFORE or AT the exact moment of transaction authorization**. 

The fundamental operational constraint of real-time fraud prevention is:
$$\text{Fraud Risk Score } P(\text{Fraud} \mid \mathcal{F}_{\text{auth}}) \quad \text{must be computed using only } \mathcal{F}_{\text{auth}} \subseteq \mathcal{F}_{\le t_{\text{request}}}$$

If a machine-learning model is trained on features that incorporate post-authorization or post-settlement variables (such as final settled balances or post-debit ledger updates), the model suffers from **post-authorization target leakage**. While offline cross-validation scores will appear artificially high, the model will catastrophic fail upon live deployment because those post-transaction variables do not yet exist at the moment authorization is requested.

This technical audit investigates all 16 features currently present in our Phase 2/Phase 3 preprocessed feature matrix, classifies each feature into its true operational availability window, provides mathematical and empirical proofs of leakage, and concludes with unambiguous lists of **Valid Features (List A)** and **Features Requiring Exclusion or Redesign (List B)**.

---

## 2. Operational Timing Categories Defined

To evaluate each feature systematically, we establish four mutually exclusive operational categories based on transaction lifecycle milestones:

```
[ Historical Activity Profile ] ----> [ Transaction Request ] ----> [ Authorization Decision ] ----> [ Settlement & Clearing ]
         (Past Steps < t)                    (Step t)                    (In-Flight ML Scoring)               (Post-Execution)
         
   |-----------------------------|     |-----------------------|      |-------------------------|     |----------------------------|
   | Category 1: BEFORE Auth     |     | Category 2: AT Auth   |      | Model Decides:          |     | Category 3: POST Auth      |
   | Historical profile features |     | Stated payload & pre- |      | APPROVE / DECLINE /     |     | Settled balances, ledger   |
   | accumulated strictly prior  |     | transaction balances  |      | STEP-UP CHALLENGE       |     | changes, clearing results  |
   | to current transaction.     |     | in CBS ledger.        |      |                         |     | (ILLEGAL IN REAL-TIME ML)  |
   |-----------------------------|     |-----------------------|      |-------------------------|     |----------------------------|
```

1. **Category 1: Available BEFORE transaction authorization**  
   Information derived strictly from historical transactions that occurred prior to the current transaction timestamp ($t' < t$). These metrics reside in offline feature stores or customer behavioral profile caches and are fetched via low-latency key-value lookups when the request arrives.
2. **Category 2: Available AT transaction authorization**  
   Information provided in the payment request payload itself (e.g., requested transfer amount, transaction type, timestamp) combined with the pre-transaction state of the accounts as retrieved from the Core Banking System (CBS) balance ledger prior to debit execution.
3. **Category 3: Available ONLY AFTER transaction completion (Post-Authorization Leakage)**  
   Information resulting from transaction execution, clearing, and ledger settlement (e.g., final post-transaction balances, actual balance differences, account zeroing). In real-time decisioning, these values do not exist when the fraud evaluation takes place.
4. **Category 4: Requires future transaction history (Temporal Lookahead Leakage)**  
   Information that aggregates, averages, or normalizes across future events ($t' > t$). (Successfully eliminated in Phase 2 via chronological sorting and strictly causal expanding windows).

---

## 3. Systematic Feature-by-Feature Audit

Below is the exhaustive audit of all 16 features present in the Phase 2/Phase 3 processed dataset (`dataset/processed_train_orig.csv` and `dataset/processed_train_smotenc.csv`).

### Feature 1: `step`
- **Original Column:** `step` (discrete hour offset, integer $1 \le \text{step} \le 743$).
- **Derivation / Transformation:** Preserved from raw dataset; normalized via `RobustScaler`.
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** Represents the wall-clock hour or timestamp at which the payer presses "Pay" and enters their UPI PIN. Fully available in the real-time API request header.
- **Leakage Status:** **VALID (No Leakage).**

---

### Feature 2: `amount`
- **Original Column:** `amount` (float, transaction value in INR).
- **Derivation / Transformation:** Preserved from raw dataset; normalized via `RobustScaler`.
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** The requested payment amount explicitly entered by the user or pulled from the merchant QR code payload.
- **Leakage Status:** **VALID (No Leakage).** Strongest natural pre-authorization predictor ($r = +0.6172$).

---

### Feature 3: `oldbalanceOrg`
- **Original Column:** `oldbalanceOrg` (float, sender initial balance in INR).
- **Derivation / Transformation:** Preserved from raw dataset; normalized via `RobustScaler`.
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** When a UPI debit request reaches the sender's issuing bank (e.g., HDFC, SBI), the bank's Core Banking System (CBS) queries the customer's available ledger balance *before* placing a hold or authorizing the debit. This balance is known at authorization time.
- **Leakage Status:** **VALID (No Leakage).**

---

### Feature 4: `oldbalanceDest`
- **Original Column:** `oldbalanceDest` (float, recipient initial balance in INR).
- **Derivation / Transformation:** Preserved from raw dataset; normalized via `RobustScaler`.
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** 
  - *Within Central Switch (NPCI) / Closed Wallet:* The central switch or closed-loop wallet ecosystem (e.g., internal Paytm-to-Paytm transfer) maintains visibility into both sender and recipient account states prior to execution.
  - *Interbank UPI Note:* In an interbank UPI transfer (e.g., HDFC sender to ICICI recipient), the sender's issuing bank does not query the recipient's balance due to interbank isolation. However, from a temporal simulation perspective, `oldbalanceDest` reflects the pre-existing state of the recipient account prior to funds transfer.
- **Leakage Status:** **VALID (Pre-existing state; no post-transaction dependency).**

---

### Feature 5: `txn_count_sender`
- **Original Columns:** `nameOrig`, `step`, `transaction_id`.
- **Derivation / Transformation:** `df.groupby('nameOrig').cumcount()` calculated after chronological sorting by `['step', 'transaction_id']`.
- **Timing Classification:** **Category 1 — Available BEFORE transaction authorization.**
- **UPI Operational Reality:** In modern banking risk engines, the user's velocity profile (number of transactions performed by this account) is maintained in an operational feature store (e.g., Redis, Feast). When the authorization request arrives, the profile is retrieved with sub-millisecond latency.
- **Temporal Verification:**
  - For brand new users with zero prior transactions, `txn_count_sender = 0`.
  - For returning users, it strictly counts transactions that occurred at prior chronological steps ($t' < t$).
  - Mathematical perturbation testing in Phase 2 verified that changing future transactions has zero influence ($0.0000$) on prior count values.
- **Leakage Status:** **VALID (Strictly causal, zero future leakage).**

---

### Feature 6: `avg_amount_sender`
- **Original Columns:** `nameOrig`, `amount`, `step`, `transaction_id`.
- **Derivation / Transformation:** `df.groupby('nameOrig')['amount'].transform(lambda s: s.shift(1).expanding().mean()).fillna(0.0)`.
- **Timing Classification:** **Category 1 — Available BEFORE transaction authorization.**
- **UPI Operational Reality:** Reflects the historical baseline spending behavior of the customer. In risk engines, a sudden deviation between the current requested `amount` and the historical `avg_amount_sender` is a standard indicator of account takeover (ATO) or coerced fraud.
- **Temporal Verification:**
  - The `shift(1)` operation strictly excludes the current transaction amount.
  - Brand-new senders are initialized with `avg_amount_sender = 0.0`.
  - Perturbation testing in Phase 2 verified zero future leakage.
- **Leakage Status:** **VALID (Strictly causal, zero future leakage).**

---

### Feature 7: `balance_ratio_org`
- **Original Columns:** `amount`, `oldbalanceOrg`.
- **Derivation / Transformation:** $\text{balance\_ratio\_org} = \frac{\text{amount}}{\text{oldbalanceOrg} + 1.0}$, rounded to 4 decimal places.
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** Evaluates what fraction of the sender's available account balance is being requested in this single transaction. Both `amount` (from payload) and `oldbalanceOrg` (from CBS pre-debit check) are known prior to authorization decision.
- **Leakage Status:** **VALID (Pre-authorization ratio).**

---

### Features 8–12: Transaction Type Indicators (`type_CASH_IN`, `type_CASH_OUT`, `type_DEBIT`, `type_PAYMENT`, `type_TRANSFER`)
- **Original Column:** `type` (categorical string).
- **Derivation / Transformation:** One-hot encoded indicators; synthetic samples generated via SMOTENC nominal modal voting, guaranteeing strictly valid binary vectors ($\sum \text{type\_*} = 1$).
- **Timing Classification:** **Category 2 — Available AT transaction authorization.**
- **UPI Operational Reality:** Transaction type (P2P transfer, P2M merchant payment, ATM cash-out, bill debit) is an explicit field in the UPI message format (e.g., ISO 8583 / ISO 20022 payment payload).
- **Leakage Status:** **VALID (No Leakage).**

---

### Feature 13: `balance_change_org` ⚠️
- **Original Columns:** `oldbalanceOrg`, `newbalanceOrig`.
- **Derivation / Transformation:** $\text{balance\_change\_org} = \text{oldbalanceOrg} - \text{newbalanceOrig}$, rounded to 2 decimal places.
- **Timing Classification:** **Category 3 — Available ONLY AFTER transaction completion (Post-Authorization Leakage).**
- **In-Depth Investigation & Mathematical Proof:**
  1. **Post-Settlement Dependency:** This feature directly requires `newbalanceOrig` (the sender's account balance *after* the transaction has completed and settled in the bank ledger).
  2. **Synthetic Data Artifact:** In genuine transactions where debit accounting works correctly, $\text{oldbalanceOrg} - \text{newbalanceOrig} = \text{amount}$ in 84.41% of cases. However, in the synthetic simulation engine, **100% of fraud transactions (1,300 out of 1,300) had `newbalanceOrig` artificially overwritten to `0.00`** regardless of the transaction amount.
  3. **Empirical Evidence:** In our dataset, for every single fraud transaction, $\text{amount} < \text{oldbalanceOrg}$ (mean amount = INR 1,600,835; mean starting balance = INR 2,731,390). In a real banking ledger, the post-transaction balance would be $\text{oldbalanceOrg} - \text{amount} > 0$. But because `newbalanceOrig` was artificially forced to `0.0`, $\text{balance\_change\_org}$ artificially equals $\text{oldbalanceOrg}$ for all frauds!
  4. **Consequence:** This creates an artificial correlation of $+0.6450$ with `isFraud`. At real-time authorization, `newbalanceOrig` does not exist. If the issuing bank attempted to compute this pre-authorization, it would have to assume normal accounting ($\text{balance\_change\_org} = \text{amount}$), causing this feature to collapse to `amount` and losing all artificial predictive power.
- **Leakage Status:** **CRITICAL TARGET LEAKAGE — MUST BE EXCLUDED.**

---

### Feature 14: `balance_change_dest` ⚠️
- **Original Columns:** `oldbalanceDest`, `newbalanceDest`.
- **Derivation / Transformation:** $\text{balance\_change\_dest} = \text{newbalanceDest} - \text{oldbalanceDest}$, rounded to 2 decimal places.
- **Timing Classification:** **Category 3 — Available ONLY AFTER transaction completion (Post-Authorization Leakage).**
- **In-Depth Investigation & Mathematical Proof:**
  1. **Post-Settlement Dependency:** Requires `newbalanceDest`, the recipient's account balance after funds have been credited and settled.
  2. **Asynchronous Settlement in UPI:** In UPI architecture, the sender's bank debits the payer's account during authorization, but credit to the beneficiary's account occurs downstream via the NPCI switch and beneficiary bank core banking system. The beneficiary's post-credit balance cannot physically be known at the moment of authorization.
- **Leakage Status:** **POST-AUTHORIZATION LEAKAGE — MUST BE EXCLUDED.**

---

### Feature 15: `amount_balance_diff` ⚠️
- **Original Columns:** `amount`, `oldbalanceOrg`, `newbalanceOrig`.
- **Derivation / Transformation:** 
  $$\text{amount\_balance\_diff} = \text{amount} - \text{balance\_change\_org} = \text{amount} - (\text{oldbalanceOrg} - \text{newbalanceOrig})$$
- **Timing Classification:** **Category 3 — Available ONLY AFTER transaction completion (Post-Authorization Leakage).**
- **In-Depth Investigation & Mathematical Proof:**
  1. **Direct Post-Transaction Math:** By subtracting the post-transaction balance drop from the requested amount, this feature measures the *settlement accounting discrepancy*.
  2. **Empirical Finding:**
     - For genuine transactions: $\text{amount\_balance\_diff} = 0.00$ in 84.41% of cases (exact debit matching).
     - For fraud transactions: Because `newbalanceOrig = 0.00`, this evaluates to $\text{amount} - \text{oldbalanceOrg}$. Since $\text{amount} < \text{oldbalanceOrg}$ in 100% of frauds, $\text{amount\_balance\_diff}$ is negative in 100% of frauds (mean = INR $-1,130,554.40$).
  3. **Consequence:** This feature is an exact mathematical fingerprint of the synthetic generator's post-transaction account-wiping logic. It cannot be evaluated at authorization time.
- **Leakage Status:** **CRITICAL TARGET LEAKAGE — MUST BE EXCLUDED.**

---

### Feature 16: `account_drained` ⚠️
- **Original Column:** `newbalanceOrig`.
- **Derivation / Transformation:** $\text{account\_drained} = \mathbb{I}(\text{newbalanceOrig} == 0)$.
- **Timing Classification:** **Category 3 — Available ONLY AFTER transaction completion (Post-Authorization Leakage).**
- **In-Depth Investigation & Feasibility of Pre-Auth Redesign:**
  - *Hypothesis Tested:* Can `account_drained` be redesigned into a valid pre-authorization feature by testing whether the requested amount equals or exceeds the available balance:
    $$\text{account\_drained\_preauth} \stackrel{?}{=} \mathbb{I}(\text{amount} \ge \text{oldbalanceOrg})$$
  - *Empirical Test on Dataset:*
    - Total fraud transactions: **1,300**
    - Frauds where `newbalanceOrig == 0.0`: **1,300 (100.0%)**
    - Frauds where `amount >= oldbalanceOrg`: **0 (0.0%)**
    - Frauds where `amount < oldbalanceOrg`: **1,300 (100.0%)**
  - *Mathematical Conclusion:* In this dataset, fraudulent actors did *not* request amounts greater than or equal to the starting balance. Every single fraud transaction requested an amount strictly *less* than the starting balance (average fraud amount: INR 1,600,835 vs average starting balance: INR 2,731,390). The account only ended up with a zero balance because the simulator artificially forced `newbalanceOrig = 0.0` after completion!
  - Therefore, redesigning this feature as a pre-authorization check $(\text{amount} \ge \text{oldbalanceOrg})$ yields an indicator that is `0` for 100% of frauds, providing zero predictive value. The apparent predictive power of `account_drained` was entirely an artifact of post-transaction leakage.
- **Leakage Status:** **CRITICAL POST-TRANSACTION LEAKAGE — MUST BE EXCLUDED.**

---

## 4. Comprehensive Feature Classification Matrix

| Feature Name | Primary Source Columns | Derivation Formula | Availability Window | Operational Category | Correlation with `isFraud` | Status for Real-Time ML |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `step` | `step` | Discrete hour ($1 \dots 743$) | At Transaction Authorization | **Category 2** | $-0.0042$ | **VALID** |
| `amount` | `amount` | Requested transfer amount (INR) | At Transaction Authorization | **Category 2** | $+0.6172$ | **VALID** |
| `oldbalanceOrg` | `oldbalanceOrg` | Payer pre-transaction balance | At Transaction Authorization | **Category 2** | $+0.2108$ | **VALID** |
| `oldbalanceDest` | `oldbalanceDest` | Payee pre-transaction balance | At Transaction Authorization | **Category 2** | $-0.0169$ | **VALID** |
| `txn_count_sender` | `nameOrig`, `step` | Prior transaction count (`cumcount`) | Before Transaction Authorization | **Category 1** | $+0.0173$ | **VALID** |
| `avg_amount_sender` | `nameOrig`, `amount` | Prior expanding mean amount | Before Transaction Authorization | **Category 1** | $+0.1340$ | **VALID** |
| `balance_ratio_org` | `amount`, `oldbalanceOrg` | $\frac{\text{amount}}{\text{oldbalanceOrg} + 1}$ | At Transaction Authorization | **Category 2** | $-0.0046$ | **VALID** |
| `type_CASH_IN` | `type` | One-hot binary indicator | At Transaction Authorization | **Category 2** | $-0.0017$ | **VALID** |
| `type_CASH_OUT` | `type` | One-hot binary indicator | At Transaction Authorization | **Category 2** | $+0.0826$ | **VALID** |
| `type_DEBIT` | `type` | One-hot binary indicator | At Transaction Authorization | **Category 2** | $-0.0011$ | **VALID** |
| `type_PAYMENT` | `type` | One-hot binary indicator | At Transaction Authorization | **Category 2** | $-0.0719$ | **VALID** |
| `type_TRANSFER` | `type` | One-hot binary indicator | At Transaction Authorization | **Category 2** | $+0.0130$ | **VALID** |
| `balance_change_org` | `oldbalanceOrg`, `newbalanceOrig` | $\text{oldbalanceOrg} - \text{newbalanceOrig}$ | After Transaction Completion | **Category 3** | $+0.6450$ | ❌ **EXCLUDE** (Post-Auth Leakage) |
| `balance_change_dest` | `oldbalanceDest`, `newbalanceDest` | $\text{newbalanceDest} - \text{oldbalanceDest}$ | After Transaction Completion | **Category 3** | $+0.0264$ | ❌ **EXCLUDE** (Post-Auth Leakage) |
| `amount_balance_diff` | `amount`, `oldbalanceOrg`, `newbalanceOrig` | $\text{amount} - (\text{old} - \text{new})$ | After Transaction Completion | **Category 3** | $-0.2678$ | ❌ **EXCLUDE** (Post-Auth Leakage) |
| `account_drained` | `newbalanceOrig` | $\mathbb{I}(\text{newbalanceOrig} == 0)$ | After Transaction Completion | **Category 3** | $+0.2458$ | ❌ **EXCLUDE** (Post-Auth Leakage) |

---

## 5. Candidate Real-Time Pre-Authorization Features (Safe Enhancements)

To compensate for the exclusion of post-transaction leakage features, we investigated candidate features that rely **strictly on information available before or at transaction authorization**:

1. **`amount_to_avg_ratio` (Category 1 & 2):**
   $$\text{amount\_to\_avg\_ratio} = \frac{\text{amount}}{\text{avg\_amount\_sender} + 1.0}$$
   - *Operational Meaning:* Measures how many times larger the current transaction is compared to the user's historical average payment.
   - *Timing:* Both `amount` and `avg_amount_sender` are available before authorization.
   - *Empirical Signal:* Natural correlation with fraud is $+0.1214$. Fraudsters frequently initiate high-value transactions on accounts with low historical spending.
2. **`hour_of_day` (Category 2):**
   $$\text{hour\_of\_day} = \text{step} \pmod{24}$$
   - *Operational Meaning:* Captures diurnal cycles (e.g., late-night transactions between 1:00 AM and 5:00 AM vs daytime business hours).
   - *Timing:* Readily computed from the transaction timestamp at authorization.
3. **`is_new_sender` (Category 1):**
   $$\text{is\_new\_sender} = \mathbb{I}(\text{txn\_count\_sender} == 0)$$
   - *Operational Meaning:* Flags first-time transacting accounts, which often exhibit distinct risk profiles compared to established accounts.
4. **`balance_remaining_projected` (Category 2):**
   $$\text{balance\_remaining\_projected} = \text{oldbalanceOrg} - \text{amount}$$
   - *Operational Meaning:* Theoretical expected balance *if* authorized. If negative, an overdraft or insufficient funds condition would trigger.

---

## 6. Concluding Actionable Lists

### List A: Valid Features for Pre-Transaction Fraud Prediction
These **12 features** strictly respect real-time pre-authorization constraints and are certified leak-free:

1. `step` — Transaction time step (hour).
2. `amount` — Requested transaction amount in INR.
3. `oldbalanceOrg` — Payer pre-transaction balance from Core Banking ledger.
4. `oldbalanceDest` — Payee pre-transaction balance.
5. `txn_count_sender` — Number of prior transactions executed by sender (Category 1 historical feature).
6. `avg_amount_sender` — Historical expanding mean amount of prior sender transactions (Category 1 historical feature).
7. `balance_ratio_org` — Ratio of requested amount to payer starting balance $\frac{\text{amount}}{\text{oldbalanceOrg} + 1}$.
8. `type_CASH_IN` — Binary flag for cash-in transaction.
9. `type_CASH_OUT` — Binary flag for cash-out transaction.
10. `type_DEBIT` — Binary flag for debit transaction.
11. `type_PAYMENT` — Binary flag for merchant payment.
12. `type_TRANSFER` — Binary flag for peer-to-peer transfer.

*(Optional Safe Pre-Auth Additions: `amount_to_avg_ratio`, `hour_of_day`, `is_new_sender`)*

---

### List B: Features That Must Be Excluded or Redesigned
These **4 features** depend directly on post-settlement variables (`newbalanceOrig`, `newbalanceDest`) and **MUST BE EXCLUDED** from real-time pre-authorization fraud models:

1. ❌ **`balance_change_org`** (`oldbalanceOrg - newbalanceOrig`):
   - *Reason for Exclusion:* Employs post-settlement balance `newbalanceOrig`. In synthetic data, `newbalanceOrig` was artificially forced to `0.0` for all 1,300 frauds, introducing severe target leakage.
2. ❌ **`balance_change_dest`** (`newbalanceDest - oldbalanceDest`):
   - *Reason for Exclusion:* Employs beneficiary post-settlement balance `newbalanceDest`. In real-time UPI, the beneficiary account credit occurs asynchronously after sender authorization.
3. ❌ **`amount_balance_diff`** (`amount - balance_change_org`):
   - *Reason for Exclusion:* Employs `newbalanceOrig`. Represents post-transaction settlement discrepancy rather than pre-authorization risk.
4. ❌ **`account_drained`** (`newbalanceOrig == 0`):
   - *Reason for Exclusion:* Employs `newbalanceOrig`. Redesigning as $\text{amount} \ge \text{oldbalanceOrg}$ fails because 100% of frauds had $\text{amount} < \text{oldbalanceOrg}$. Must be completely excluded.

---

## 7. Recommended Remediation & Next Steps

1. **Awaiting User Confirmation:**
   - In accordance with project instructions, **no files have been modified**, no models have been trained, and Phase 4 has not been started.
2. **Proposed Remediation Plan (upon approval):**
   - Update `src/preprocessing.py` to remove the 4 Category 3 features (`balance_change_org`, `balance_change_dest`, `amount_balance_diff`, `account_drained`) from the final feature matrix.
   - Add safe pre-authorization features (`amount_to_avg_ratio`, `hour_of_day`, `is_new_sender`) to enrich the pre-authorization feature space.
   - Re-generate `dataset/processed_train_orig.csv`, `dataset/processed_train_smotenc.csv`, `dataset/processed_val.csv`, and `dataset/processed_test.csv` using strictly List A features.
   - Refit `models/scaler.pkl` strictly on the sanitized training feature matrix.
3. **Transition to Phase 4:**
   - With a verified, 100% leak-free pre-authorization dataset, proceed to **Phase 4: Anomaly Detection & User Behaviour Profiling (Robust Z-Score with MAD & SVD)**.
