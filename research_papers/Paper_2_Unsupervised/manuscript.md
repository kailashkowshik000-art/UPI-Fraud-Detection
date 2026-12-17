# Unsupervised Anomaly Detection for Identifying Emerging Fraud Patterns in UPI Transactions

**Authors:** Kowshik Kailas  
**Affiliation:** Department of Computer Science & Engineering, UPI Fraud Detection and Intelligence Platform Research Group  
**Status:** Draft Manuscript for External Peer Review (Not Yet Peer-Reviewed)

---

## Abstract
Supervised fraud classifiers rely on historical confirmed labels, leaving instant payment networks vulnerable to zero-day attack archetypes, verification latency, and unlabelled transaction streams. This paper investigates label-free unsupervised anomaly detection for Unified Payments Interface (UPI) transactions across two complementary layers implemented in our platform: (1) high-breakdown Robust Z-Score estimation via Median Absolute Deviation (MAD) combined with causal Truncated Singular Value Decomposition (SVD) behavioral profiling (`Phase 4`), and (2) an isolated Unsupervised Anomaly Lab evaluating Local Outlier Factor (LOF), DBSCAN density clustering, PCA Reconstruction Error, and One-Class SVM (`Phase 15`). On an out-of-time test partition ($N = 15,000$ transactions, $177$ frauds), classical Standard Z-scores suffer severe outlier masking ($\text{Std}/\text{MAD}$ ratios of $34.56\times$ on `amount` and $14,262\times$ on `amount_to_avg_ratio`), capturing $0.00\%$ of frauds on `balance_ratio_org`, whereas Robust Z-Score (MAD) achieves $92.09\%$ recall on `amount` and $100.00\%$ recall on `balance_ratio_org` and on the composite anomaly flag ($52.52\%$ fast-path clearance with zero missed frauds). Causal Truncated SVD ($k=3$, $66.28\%$ explained variance) reveals a $+24.0\%$ elevated reconstruction deviation score for fraudulent accounts ($2.287 \pm 1.25$ vs. $1.845 \pm 0.94$). On a $5,000$-row validation benchmark ($1.94\%$ fraud), One-Class SVM ($F_1 = 0.2611$), LOF ($\text{PR-AUC} = 0.1313$), PCA Reconstruction Error ($\text{ROC-AUC} = 0.8531$), and DBSCAN ($63.92\%$ recall) expose the precision-recall trade-off of purely unsupervised detectors and motivate hybrid supervised–unsupervised cascades. Unimplemented algorithms (Isolation Forest due to host Application Control DLL restrictions, Deep Autoencoders, and K-Means) are explicitly scoped as pending experimental plans without fabricated results.

## Keywords
Unsupervised Anomaly Detection, UPI Fraud, Outlier Masking, Median Absolute Deviation, Truncated SVD, Local Outlier Factor, One-Class SVM, DBSCAN, PCA Reconstruction Error.

---

## 1. Introduction
Digital payment fraud continuously mutates across social engineering, account takeover, mule funnels, and SIM-swap attacks. Because chargeback confirmation introduces weeks of verification latency [11], [12], supervised models trained on historical labels struggle with emerging zero-day patterns or unlabelled operational logs. Unsupervised anomaly detection offers label-free discovery of behavioral, temporal, and frequency deviations [1]. However, deploying unsupervised methods on heavy-tailed financial data introduces critical pitfalls: (1) classical mean/standard-deviation Z-scores suffer *outlier masking* [2], [3]; (2) naive user-history aggregation leaks future transactions; (3) analysts risk contaminating unsupervised matrices with target labels; and (4) standalone anomaly detectors generate high false-positive rates that overwhelm investigators [14].

## 2. Background
In heavy-tailed transaction distributions, sample mean and standard deviation have a $0\%$ breakdown point ($\varepsilon^* = 0$): a few extreme transfers inflate $s$, masking moderate-to-large frauds [2]. Robust estimators such as the Median Absolute Deviation (MAD) maintain a $50\%$ breakdown point ($\varepsilon^* = 0.50$) [3]. Beyond univariate statistics, density-based detectors (LOF [5], DBSCAN [6]), subspace projection (PCA/SVD reconstruction error), and boundary methods (One-Class SVM [7]) capture multivariate deviations without requiring fraud labels during fitting.

## 3. Related Work
Chandola et al. [1] surveyed statistical, proximity-based, clustering, and spectral anomaly detection paradigms. Hampel [2] and Rousseeuw and Croux [3] formalized breakdown points and robust scale estimation via MAD. For multivariate outlier detection, Breunig et al. [5] introduced Local Outlier Factor (LOF), Ester et al. [6] introduced DBSCAN, Schölkopf et al. [7] formulated One-Class SVM, and Liu et al. [4] proposed Isolation Forest ($O(n)$ tree isolation). In financial fraud, Huang et al. [8], Shen [9], and Lin and Jiang [10] demonstrated autoencoder reconstruction error and hybrid autoencoder-tree pipelines. Dal Pozzolo et al. [11], [12] highlighted verification latency and concept drift in real payment streams, while Rani et al. [16] examined ML-driven UPI fraud detection.

## 4. Literature Comparison
| Method / Study | Paradigm | Complexity | Breakdown / Noise Handling | Evaluated in Our Platform? |
| :--- | :--- | :--- | :--- | :--- |
| Standard Z-Score | Parametric Univariate | $O(N)$ | $0\%$ breakdown; fails under masking [2] | **Yes (Phase 4 Baseline)** |
| Robust Z-Score (MAD) [2], [3] | High-Breakdown Univariate | $O(N \log N)$ | $50\%$ breakdown point | **Yes (Phase 4)** |
| Causal SVD Profiling | Subspace Projection | $O(N d k)$ | Zero-lookahead causal history | **Yes (Phase 4)** |
| Local Outlier Factor (LOF) [5] | Local Density ($k$-NN) | $O(N^2)$ / tree-accel. | Captures local density shifts | **Yes (Phase 15 Lab)** |
| DBSCAN [6] | Density Clustering | $O(N \log N)$–$O(N^2)$ | Labels sparse points as `-1` | **Yes (Phase 15 Lab)** |
| PCA Reconstruction Error | Linear Subspace MSE | $O(N d^2)$ | Variance-retaining projection | **Yes (Phase 15 Lab)** |
| One-Class SVM (RBF) [7] | Kernel Boundary | $O(N^2)$–$O(N^3)$ | Controlled by $\nu \in (0,1]$ | **Yes (Phase 15 Lab)** |
| Isolation Forest [4] | Tree Isolation | $O(t \psi \log \psi)$ | Linear-time sub-sampling | **Pending (Host DLL block)** |
| Deep Autoencoders [8], [9] | Non-Linear Reconstruction | Epoch-dependent | Requires neural training | **Pending (Planned)** |
| K-Means Distance Scoring | Centroid Clustering | $O(N k d)$ | Sensitive to $k$ & spherical shape | **Pending (Planned)** |

## 5. Research Gap
1. **G2-1 (Outlier Masking in Financial Telemetry):** Classical Z-scores miss high-value fraud when variance is inflated by extreme legitimate or fraudulent transfers.
2. **G2-2 (Lookahead Leakage in Behavioral Profiling):** Full-dataset user averages leak future spending; causal cumulative profiling is required.
3. **G2-3 (Label Contamination in Unsupervised Workflows):** Unsupervised labs must enforce hard quarantine of `Fraud_Label` and post-outcome fields, using labels strictly post-hoc.
4. **G2-4 (False-Positive Overload):** Standalone unsupervised detectors yield low precision under $1$–$2\%$ prevalence [14], necessitating hybrid pre-filtering rather than standalone blocking.

## 6. Problem Formulation
Given unlabelled pre-authorization feature vectors $\mathbf{x}_i \in \mathbb{R}^d$ (with target labels and post-outcome fields quarantined), an unsupervised detector learns a scoring function $s(\mathbf{x}_i) \in \mathbb{R}$ such that higher scores indicate greater deviation from typical behavior.

**Robust Z-Score (MAD) [2], [3]:**
$$\hat{\sigma}_{\text{MAD}} = \frac{\text{median}\big(|X_i - \text{median}(X)|\big)}{\Phi^{-1}(0.75)} \approx 1.4826 \times \text{MAD}, \quad \text{Robust\_Z}_i = \frac{X_i - \text{median}(X)}{\hat{\sigma}_{\text{MAD}}} \quad \text{(Eq. 1)}$$
When $\text{MAD} = 0$ (e.g., $>50\%$ identical values), our implementation falls back to $1.2533 \cdot \frac{1}{n}\sum |X_i - \text{median}(X)|$ (or $1.0$ if constant).

**Causal SVD Behavioral Deviation:** For sender $S$ at step $t$, causal history $\mathbf{h}_i \in \mathbb{R}^{10}$ aggregates strictly prior transactions via `cumsum() - current`. Truncated SVD ($\mathbf{H}_{\text{train}} \approx \mathbf{U}_k \mathbf{\Sigma}_k \mathbf{V}_k^T$, $k=3$) projects profiles to $\mathbf{z}_i = \mathbf{h}_i \mathbf{V}_k$ and scores reconstruction error:
$$\text{svd\_deviation\_score}_i = \|\mathbf{h}_i - \mathbf{z}_i \mathbf{V}_k^T\|_2 \quad \text{(Eq. 2)}$$

**PCA Reconstruction Error:** Similarly, with $k$ principal components retaining $90\%$ variance on RobustScaled features, anomaly score is $\text{MSE}_i = \frac{1}{d}\|\mathbf{x}_i - \hat{\mathbf{x}}_i\|_2^2$ [1].

## 7. Proposed Methodology
Our methodology separates **unsupervised feature discovery & pre-filtering** (`Phase 4`) from **label-free exploratory anomaly detection** (`Phase 15 Unsupervised Lab`):
1. **Hard Quarantine & Flip-Label Invariance:** `UnsupervisedLabEngine` strips all target labels (`Fraud_Label`, `is_fraud`), post-outcome fields (`Fraud_Type`, `Transaction_Status`), IDs, and raw timestamps prior to fitting; automated tests verify identical anomaly scores even when labels are flipped.
2. **Selected Detector Subset:** We evaluate Robust Z-Score (MAD), Causal SVD, LOF (`n_neighbors=20`), DBSCAN (`min_samples=6`), PCA Reconstruction (`variance_retained=0.90`), and One-Class SVM (RBF, `nu=0.05`). Isolation Forest, Deep Autoencoders, and K-Means are excluded from current empirical claims and documented in Section 14 as pending experiments.
3. **Post-Hoc Evaluation Only:** Ground-truth labels, when present, are used strictly after unsupervised scoring to compute Precision, Recall, $F_1$, PR-AUC, and ROC-AUC.

![Label-Free Unsupervised Anomaly Detection Pipeline](figures/fig1_unsupervised_pipeline.png)
*Figure 1: Label-free unsupervised anomaly detection, causal SVD profiling, and hybrid zero-miss pre-filter architecture.*

## 8. Dataset Description
1. **Phase 4 Corpus (`dataset/upi_transactions.csv`):** $100,000$ synthetic transactions partitioned chronologically into Train ($70,000$, $935$ frauds), Validation ($15,000$, $188$ frauds), and Test ($15,000$, $177$ frauds, $1.180\%$ prevalence).
2. **Phase 15 Unsupervised Benchmark Slice (`dataset/synthetic_2026/processed/validation.csv`):** $N = 5,000$ numeric validation transactions ($97$ frauds, $1.94\%$ prevalence) scaled via `RobustScaler` without label access during fitting.

## 9. Experimental Setup
- **Phase 4 Baseline:** Medians, MADs, means, standard deviations, `StandardScaler`, and `TruncatedSVD(n_components=3)` fitted strictly on the $70,000$-row training split and evaluated on the $15,000$-row test split at Z-threshold $3.0$.
- **Unsupervised Lab Benchmark:** Executed label-free on $5,000$ `validation.csv` rows with `contamination=0.05` (LOF), `95th percentile` threshold (PCA Reconstruction), `nu=0.05` (One-Class SVM), and `eps=5.5, min_samples=6` (DBSCAN).

## 10. Results
### 10.1 Outlier Masking & Robust Z-Score (MAD) on Test Set ($N = 15,000$, $177$ Frauds)
Training-set masking ratios ($\text{Std}/\text{MAD}$) reached **$34.56\times$** on `amount`, **$90.81\times$** on `balance_ratio_org`, and **$14,262\times$** on `amount_to_avg_ratio`. On the unseen test set (`N = 15,000`):

| Feature | Method (`|Z| > 3.0`) | Flagged | Anomaly Rate | Fraud Caught | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `amount` | Standard Z | `95` | `0.63%` | `84 / 177` | `88.42%` | `47.46%` | `61.76%` |
| `amount` | **Robust Z (MAD)** | `3,038` | `20.25%` | **`163 / 177`** | `5.37%` | **`92.09%`** | `10.14%` |
| `balance_ratio_org` | Standard Z | `92` | `0.61%` | `0 / 177` | `0.00%` | `0.00%` | `0.00%` |
| `balance_ratio_org` | **Robust Z (MAD)** | `3,618` | `24.12%` | **`177 / 177`** | `4.89%` | **`100.00%`** | `9.33%` |
| **Composite (Any)** | **Robust Z (MAD)** | `7,122` | `47.48%` | **`177 / 177`** | `2.49%` | **`100.00%`** | `4.85%` |

![Outlier Masking Proof: Standard Z vs Robust MAD](figures/fig2_masking_vs_mad.png)
*Figure 2: Fraud capture recall on the $15,000$-row test set comparing classical Standard Z-Score against Robust Z-Score (MAD).*

### 10.2 Causal Truncated SVD User Profiling ($k = 3$)
Truncated SVD on the $70,000 \times 10$ causal history matrix retained **$66.28\%$** cumulative variance (`32.94%` activity velocity, `17.67%` value scale, `15.68%` transfer/cash-out modality). Fraudulent accounts exhibited $+97.3\%$ higher `svd_comp_1` ($2.038$ vs. $1.033$), $+591.7\%$ shift on `svd_comp_2` ($+1.190$ vs. $-0.242$), $+693.1\%$ shift on `svd_comp_3` ($+0.854$ vs. $-0.144$), and $+24.0\%$ higher reconstruction deviation (`2.287 ± 1.25` vs. `1.845 ± 0.94`).

![Causal SVD Latent Separation](figures/fig3_svd_behavioral_shift.png)
*Figure 3: Genuine vs. fraudulent mean latent projections and reconstruction deviation error from Causal Truncated SVD ($k=3$).*

### 10.3 Unsupervised Lab Detector Benchmark ($N = 5,000$ Validation Rows, $97$ Frauds)
| Algorithm | Configuration | Runtime (s) | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **One-Class SVM** | RBF, `nu=0.05` | `0.581` | **`0.1787`** | `0.4845` | **`0.2611`** | `0.1185` | `0.7505` |
| **LOF** | `n_neighbors=20`, `contam=0.05` | `0.284` | `0.1320` | `0.3402` | `0.1902` | **`0.1313`** | `0.8042` |
| **DBSCAN** | `eps=5.5`, `min_samples=6` | `0.269` | `0.0665` | **`0.6392`** | `0.1204` | — | — |
| **PCA Reconstruction** | `variance=0.90` ($k=3$), 95th pct | `0.109` | `0.0480` | `0.1237` | `0.0692` | `0.0618` | **`0.8531`** |

![Unsupervised Lab Benchmark](figures/fig4_unsupervised_lab_benchmark.png)
*Figure 4: Post-hoc Precision, Recall, and $F_1$-score across four label-free unsupervised detectors ($N = 5,000$, $1.94\%$ fraud).*

## 11. Comparative Analysis
Univariate Robust Z-Score (MAD) achieves $100\%$ recall as a composite pre-filter (`47.48%` flagged, `52.52%` fast-pathed safely) at the cost of `2.49%` precision. Multivariate unsupervised detectors (One-Class SVM, LOF) raise precision to $13.2\%$–$17.9\%$, confirming that **an anomaly is not automatically fraud**: legitimate high-net-worth or atypical payments also appear as statistical outliers. Combining Phase 4 MAD/SVD signals with supervised GBDTs (Paper 1) raises test $F_1$ to $90.91\%$ (`PR-AUC = 0.9623`), validating a hybrid architecture.

## 12. Discussion
The empirical contrast between Standard Z ($0.00\%$ recall on `balance_ratio_org`) and Robust MAD ($100.00\%$ recall) provides a concrete quantitative demonstration of Hampel's [2] breakdown-point theory in payment telemetry. Meanwhile, PCA Reconstruction's high ROC-AUC ($0.8531$) paired with low PR-AUC ($0.0618$) underscores why imbalanced unsupervised benchmarks must report PR-AUC alongside ROC-AUC [14].

## 13. Limitations
1. **High False-Positive Rate Alone:** Standalone unsupervised precision ($2.49\%$–$17.87\%$) is unsuitable for automated transaction blocking without secondary supervised scoring or human review.
2. **Pending Detectors:** `Isolation Forest` (blocked by host Application Control on `sklearn.ensemble._hist_gradient_boosting.histogram`), `Deep Autoencoders`, and `K-Means` were not executed in this environment.
3. **Synthetic Evaluation:** All benchmarks use synthetic UPI datasets rather than live NPCI streams.

## 14. Future Work (Experimental Implementation Plan)
1. **EXP-P2-01 (Isolation Forest):** Execute `IsolationForest(n_estimators=200, contamination=0.05)` in an unrestricted Linux/Docker CI environment across `validation.csv` and `upi_fraud_demo_20k.csv`.
2. **EXP-P2-02 (Deep Autoencoder):** Train a symmetric MLP Autoencoder (`93 -> 48 -> 16 -> 48 -> 93`, MSE loss) strictly on unlabelled training partitions to capture non-linear manifold anomalies [8], [9].
3. **EXP-P2-03 (K-Means Distance Scoring):** Evaluate centroid distance anomaly scoring across $k \in \{5, 10, 20\}$.
4. **EXP-P2-04 (Hybrid Cascade on `synthetic_2026`):** Augment `optimized_lightgbm_app` with LOF/OCSVM/MAD scores on the $34,000$-row Stage 8 holdout.

## 15. Conclusion
Label-free unsupervised anomaly detection—anchored by high-breakdown MAD Z-scores, causal Truncated SVD behavioral profiling, and label-quarantined density/subspace detectors—effectively surfaces emerging deviations and serves as a zero-miss pre-filter (`52.52%` fast-path clearance). Because statistical anomalies include legitimate outlier behavior, unsupervised scoring is best positioned as an investigative triage and hybrid feature-enrichment layer alongside imbalance-aware supervised classifiers.

## References
[1] V. Chandola, A. Banerjee, and V. Kumar, "Anomaly Detection: A Survey," *ACM Comput. Surv.*, vol. 41, no. 3, pp. 1–58, 2009, doi: 10.1145/1541880.1541882.  
[2] F. R. Hampel, "The Influence Curve and Its Role in Robust Estimation," *J. Amer. Statist. Assoc.*, vol. 69, no. 346, pp. 383–393, 1974, doi: 10.1080/01621459.1974.10482962.  
[3] P. J. Rousseeuw and C. Croux, "Alternatives to the Median Absolute Deviation," *J. Amer. Statist. Assoc.*, vol. 88, no. 424, pp. 1273–1283, 1993, doi: 10.1080/01621459.1993.10476408.  
[4] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in *2008 8th IEEE Int. Conf. Data Min. (ICDM)*, 2008, pp. 413–422, doi: 10.1109/ICDM.2008.17.  
[5] M. M. Breunig, H.-P. Kriegel, R. T. Ng, and J. Sander, "LOF: Identifying Density-Based Local Outliers," in *Proc. ACM SIGMOD Int. Conf. Manag. Data*, 2000, pp. 93–104, doi: 10.1145/342009.335388.  
[6] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise," in *Proc. 2nd Int. Conf. Knowl. Discov. Data Min. (KDD)*, 1996, pp. 226–231.  
[7] B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, "Estimating the Support of a High-Dimensional Distribution," *Neural Comput.*, vol. 13, no. 7, pp. 1443–1471, 2001, doi: 10.1162/089976601750264965.  
[8] T. Huang, G. Cheng, and K. Huang, "Using Variational Auto Encoding in Credit Card Fraud Detection," *IEEE Access*, vol. 8, pp. 149841–149853, 2020, doi: 10.1109/ACCESS.2020.3015600.  
[9] J. Shen, "Credit Card Fraud Detection Using Autoencoder-Based Deep Neural Networks," in *2021 IEEE 2nd Int. Conf. Big Data, AI & IoT Eng. (ICBAIE)*, 2021, pp. 673–677, doi: 10.1109/icbaie52039.2021.9389940.  
[10] T.-H. Lin and J.-R. Jiang, "Credit Card Fraud Detection with Autoencoder and Probabilistic Random Forest," *Mathematics*, vol. 9, no. 21, p. 2683, 2021, doi: 10.3390/math9212683.  
[11] A. Dal Pozzolo et al., "Learned Lessons in Credit Card Fraud Detection from a Practitioner Perspective," *Expert Syst. Appl.*, vol. 41, no. 10, pp. 4915–4928, 2014, doi: 10.1016/j.eswa.2014.02.026.  
[12] A. Dal Pozzolo et al., "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 29, no. 8, pp. 3784–3797, 2018, doi: 10.1109/TNNLS.2017.2736643.  
[13] E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, "PaySim: A Financial Mobile Money Simulator for Fraud Detection," in *Proc. 28th Eur. Model. Simul. Symp. (EMSS)*, 2016, pp. 249–255.  
[14] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, vol. 10, no. 3, p. e0118432, 2015, doi: 10.1371/journal.pone.0118432.  
[15] S. M. Lundberg et al., "From Local Explanations to Global Understanding with Explainable AI for Trees," *Nature Mach. Intell.*, vol. 2, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.  
[16] R. Rani, A. Alam, and A. Javed, "Secure UPI: Machine Learning-Driven Fraud Detection System for UPI Transactions," in *2024 2nd Int. Conf. Disruptive Technol. (ICDT)*, 2024, doi: 10.1109/ICDT61202.2024.10489682.
