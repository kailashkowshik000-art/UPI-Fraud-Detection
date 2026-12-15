# Phase 3: Exploratory Data Analysis (EDA) Report

## Academic Machine Learning Project: Fraud Detection in UPI Transactions

---

### 1. Dataset Overview
The Unified Payments Interface (UPI) fraud detection dataset represents simulated and logged transaction records designed to capture characteristic financial behavior and fraudulent anomalies. Following Phase 2 temporal remediation, the data is partitioned chronologically across three non-overlapping operational windows.

| Partition | Sample Count | Timeline Coverage | Fraud Records | Fraud Prevalence |
|---|:---:|:---:|:---:|:---:|
| **Train** | 70,000 | Step sequence | 935 | 1.336% |
| **Validation** | 15,000 | Step sequence | 188 | 1.253% |
| **Test** | 15,000 | Step sequence | 177 | 1.180% |
| **Total Population** | **100,000** | **Steps 1–743 (31 Days)** | **1,300** | **1.300%** |

### 2. Target Variable & Class Imbalance Analysis
- **Genuine Transactions (`isFraud = 0`):** 98,700 (98.70%)
- **Fraudulent Transactions (`isFraud = 1`):** 1,300 (1.30%)
- **Imbalance Ratio:** **75.9 : 1**

![Class Imbalance Profile](figures/01_class_imbalance.png)

#### Why Class Imbalance Matters in Fraud Detection
In extreme class imbalance (1.30% fraud), standard naive classification metrics such as raw Accuracy are completely invalid. A trivial zero-rule classifier predicting every transaction as genuine achieves **98.70% accuracy** while missing 100% of financial crime. Consequently, system optimization must rely on Precision, Recall, PR-AUC, Matthews Correlation Coefficient (MCC), and financial cost matrices rather than accuracy.

### 3. Numerical Feature Properties & Distribution Divergence
| Feature | Median (All) | IQR | Skewness | Median (Genuine) | Median (Fraud) | Separation Ratio |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `amount` | 0.00 | 1.00 | 14.21 | -0.01 | 32.86 | 0.00x |
| `balance_change_org` | 0.00 | 1.00 | 16.29 | -0.01 | 49.30 | 0.00x |
| `balance_change_dest` | 0.00 | 1.00 | 40.88 | -0.01 | 32.72 | 0.00x |
| `balance_ratio_org` | 0.00 | 1.00 | 56.41 | -0.01 | 1.45 | 0.00x |
| `amount_balance_diff` | 0.00 | 0.00 | -6.93 | 0.00 | -13,068.37 | 0.00x |
| `txn_count_sender` | 0.00 | 1.00 | 0.51 | 0.00 | 0.14 | 0.00x |
| `avg_amount_sender` | 0.00 | 1.00 | 13.94 | -0.01 | 1.13 | 0.00x |
| `oldbalanceOrg` | -0.00 | 1.00 | 11.99 | -0.01 | 3.71 | 0.00x |
| `oldbalanceDest` | 0.00 | 1.00 | 24.63 | 0.00 | -0.24 | -51.92x |

![Numerical Feature Distributions](figures/02_numerical_distributions.png)

![Comparative Boxplots](figures/03_numerical_boxplots.png)

### 4. Categorical Transaction Type Vulnerability
| Transaction Type | Volume | Volume % | Fraud Count | Fraud Rate (%) |
|---|:---:|:---:|:---:|:---:|
| `CASH_OUT` | 15,503 | 15.50% | 540 | **3.48%** |
| `TRANSFER` | 29,951 | 29.95% | 457 | **1.53%** |
| `DEBIT` | 10,124 | 10.12% | 128 | **1.26%** |
| `CASH_IN` | 4,942 | 4.94% | 60 | **1.21%** |
| `PAYMENT` | 39,480 | 39.48% | 115 | **0.29%** |

![Transaction Types Analysis](figures/04_categorical_fraud_rates.png)

**Key Finding:** Fraud is disproportionately concentrated in cash-out and transfer operations (`CASH_OUT` and `TRANSFER`). While merchant `PAYMENT` accounts for the largest transaction volume (39.5%), its fraud incidence is low.

### 5. Correlation & Feature Interdependence
![Pearson Correlation Heatmap](figures/05_correlation_heatmap.png)

![Feature Correlations with Target](figures/06_feature_correlations_target.png)

#### Strongest Target Associations:
- `balance_change_org`: Pearson r = **+0.6450**
- `amount`: Pearson r = **+0.6158**
- `balance_change_dest`: Pearson r = **+0.5319**
- `account_drained`: Pearson r = **+0.2599**
- `oldbalanceOrg`: Pearson r = **+0.2164**
- `avg_amount_sender`: Pearson r = **+0.1170**

#### Multicollinearity & Redundancy:
- `step` and `txn_count_sender` exhibit high linear collinearity (r = +0.8334). Tree-based gradient boosters handle collinearity gracefully, but regularized models should monitor feature importance.
- `amount` and `balance_change_org` exhibit high linear collinearity (r = +0.9615). Tree-based gradient boosters handle collinearity gracefully, but regularized models should monitor feature importance.
- `amount` and `balance_change_dest` exhibit high linear collinearity (r = +0.8641). Tree-based gradient boosters handle collinearity gracefully, but regularized models should monitor feature importance.
- `balance_change_org` and `balance_change_dest` exhibit high linear collinearity (r = +0.8310). Tree-based gradient boosters handle collinearity gracefully, but regularized models should monitor feature importance.

### 6. Fraud Signature Patterns
![Fraud Signatures](figures/07_fraud_patterns.png)

1. **Account Draining:** When `account_drained == 1` (sender balance depleted to 0), fraud prevalence surges. Fraudsters systematically attempt complete liquidation of compromised accounts.
2. **Amount Disparity:** In raw currency units (INR), fraudulent transactions exhibit a median amount of **INR 66,114.72** (mean: INR 127,156.24) compared to genuine median of **INR 821.05** (mean: INR 3,154.44), representing an **80.5x higher median value**.
3. **Discrepancy Signature:** In genuine transfers, `amount` strictly equals `balance_change_org`. Large discrepancies between stated amounts and balance adjustments indicate anomalous or malicious transaction behavior.

### 7. Temporal Dynamics & Diurnal Rhythms
![Temporal Dynamics](figures/08_temporal_analysis.png)

- **Volume Peak:** Hour 0 of the daily cycle.
- **Vulnerability Peak:** Hour 23 of the daily cycle.
- **Timeline Stability:** The chronological 70/15/15 split maintains steady baseline fraud activity across all operational periods, verifying that models trained on historical data will not face severe macroeconomic regime shifts.

### 8. Outlier Analysis
| Feature | Outlier Count | Outlier % | Frauds in Outlier Set | Fraud Rate in Outliers |
|---|:---:|:---:|:---:|:---:|
| `amount` | 9,618 | 13.74% | 853 | **8.87%** |
| `balance_change_org` | 8,644 | 12.35% | 885 | **10.24%** |
| `balance_change_dest` | 9,659 | 13.80% | 853 | **8.83%** |
| `balance_ratio_org` | 9,460 | 13.51% | 0 | **0.00%** |
| `amount_balance_diff` | 11,685 | 16.69% | 935 | **8.00%** |
| `oldbalanceOrg` | 7,801 | 11.14% | 561 | **7.19%** |
| `oldbalanceDest` | 8,723 | 12.46% | 46 | **0.53%** |

> **Important:** Outliers must NOT be removed from financial fraud datasets. High-value outliers represent the precise high-consequence incidents our system is engineered to capture.

### 9. Chronological Partition Stability (Train vs. Val vs. Test)
![Partition Stability](figures/09_partition_stability.png)

The distribution of core features across Train (70,000), Validation (15,000), and Test (15,000) shows strong consistency in central tendency and spread, confirming that the chronological split does not introduce artificial feature drift.

### 10. Limitations & Recommendations for Phase 4
#### Limitations of Current Dataset:
1. High skewness in balance features requires robust non-linear scaling.
2. Simulated transaction step resolution is at the hourly level rather than millisecond precision.
3. Senders are sampled from 5,000 unique IDs; real-world UPI networks feature millions of dynamic nodes.

#### Recommendations for Phase 4 (Anomaly Detection & User Profiling):
1. **Robust Z-Score:** Given extreme skewness (skew > 14 in amounts), utilize the **Median Absolute Deviation (MAD)** robust Z-score formulation: $Z_{\text{robust}} = \frac{0.6745 \cdot (x - \text{median})}{\text{MAD}}$.
2. **SVD User Profiling:** Senders possess sufficient historical density (7 to 39 transactions) to construct a high-signal User × Behavior feature matrix.
3. **Threshold Calibration:** Validation data must serve exclusively for operational decision threshold tuning in Phase 6.
