# Supervised Machine Learning-Based UPI Fraud Detection Using Imbalance-Aware Learning and Explainable Model Comparison

**Authors:** Kowshik Kailas  
**Affiliation:** Department of Computer Science & Engineering, UPI Fraud Detection and Intelligence Platform Research Group  
**Status:** Draft Manuscript for External Peer Review (Not Yet Peer-Reviewed)

---

## Abstract
Real-time digital payment networks such as India's Unified Payments Interface (UPI) exhibit extreme class imbalance, asymmetric misclassification costs, and evolving adversarial patterns that undermine traditional rule-based engines and naive supervised classifiers. This paper presents an end-to-end imbalance-aware supervised fraud detection framework that systematically benchmarks six gradient-boosted decision tree (GBDT) configurations—XGBoost, LightGBM, and CatBoost trained under both SMOTENC minority oversampling and cost-sensitive class weighting—using strict chronological partitioning and zero-leakage pre-authorization feature engineering. On a strictly reserved chronological test corpus ($N = 15,000$ transactions, $177$ fraudulent cases, $1.180\%$ prevalence), LightGBM with cost-sensitive learning achieves a Precision-Recall AUC (PR-AUC) of $0.9623$, ROC-AUC of $0.9994$, and $90.91\%$ $F_1$-score at an optimized operating threshold $\theta = 0.93$ ($94.51\%$ precision, $87.57\%$ recall, $9$ false positives), while reducing simulated banking financial loss to INR $4,780$ at $\theta = 0.10$ ($99.44\%$ recall). To address operational opacity and multi-model deployment variance, we integrate Platt probability calibration, exact TreeSHAP log-odds explainability ($|\Delta| < 10^{-13}$), plain-English narrative synthesis, and a persistent Cross-Model Disagreement Investigation workflow comparing client-layer LightGBM (93 features, $t^* = 0.1600$) and clearing-house CatBoost (95 features, $t^* = 0.9500$) on $N = 30,000$ validation transactions ($99.85\%$ agreement; $46$ disagreements). All evaluations are conducted on synthetic benchmark corpora and require external validation on live NPCI telemetry before production banking deployment.

## Keywords
UPI Fraud Detection, Imbalanced Classification, Cost-Sensitive Learning, SMOTENC, Gradient Boosted Decision Trees, Threshold Optimization, TreeSHAP, Model Disagreement Investigation.

---

## 1. Introduction
Instant peer-to-peer (P2P) and peer-to-merchant (P2M) payment rails such as the Unified Payments Interface (UPI) settle high-velocity retail transactions in sub-second latency windows. Unlike card-present networks with multi-day settlement buffers, irreversible instant transfers leave minimal time for post-authorization intervention. Conventional static rule engines (e.g., velocity caps and fixed amount thresholds) suffer from brittle maintenance, high false-positive friction, and rapid evasion by organized fraud rings [12], [13]. Conversely, standard supervised machine learning pipelines often fail in production due to four compounding challenges: (1) extreme class imbalance ($1$–$2\%$ fraud prevalence) that renders accuracy and ROC-AUC misleading [8]; (2) post-authorization data leakage in feature construction [12]; (3) uncalibrated probabilities paired with naive $\theta = 0.50$ decision cut-offs [5], [6]; and (4) single-model black-box predictions that provide neither human-understandable evidence nor reconciliation when different feature tiers disagree [9], [10].

This work addresses these challenges through an integrated, reproducible supervised fraud intelligence architecture built and experimentally evaluated across two synthetic UPI benchmark generations (`upi_transactions.csv` Phases 1–8 and `synthetic_2026` Stages 1–9). We make clear distinctions between verified synthetic-benchmark findings and real-world banking generalization, and we explicitly separate model predictions from verified ground-truth fraud labels.

## 2. Background
### 2.1 Pre-Authorization Constraints in Instant Payment Rails
At transaction initiation, a payment service provider (PSP) client application observes device posture, session velocity, historical sender spending, and beneficiary metadata, whereas a central clearing house additionally observes cross-bank receiver inflow-to-outflow ratios. Post-settlement fields (e.g., `newbalanceOrig`, `post_txn_status`) are unavailable prior to authorization and must be strictly quarantined to prevent target leakage [12], [13].

### 2.2 Imbalanced Binary Classification & Probability Calibration
When fraud prevalence $\pi = P(Y=1) \ll 0.05$, ROC-AUC remains insensitive to large absolute increases in false positives because $\text{FPR} = \text{FP}/(\text{FP}+\text{TN})$ is diluted by the massive negative denominator $\text{TN}$ [8]. Precision-Recall AUC (PR-AUC) directly penalizes false alarms via $\text{Precision} = \text{TP}/(\text{TP}+\text{FP})$. Furthermore, both synthetic oversampling (SMOTENC) [4] and aggressive class weighting ($w_+ = 80$) distort raw posterior probabilities, necessitating post-hoc Platt scaling [6] and cost-aware threshold selection [5].

## 3. Related Work
Gradient-boosted decision trees—XGBoost [1], LightGBM [2], and CatBoost [3]—remain dominant on tabular financial fraud benchmarks due to second-order gradient splitting, leaf-wise growth, and ordered target encoding. Chawla et al. [4] introduced SMOTE for minority oversampling, while Elkan [5] established Bayes-optimal decision boundaries under asymmetric misclassification costs. Dal Pozzolo et al. [12], [13] demonstrated the necessity of chronological splitting, realistic imbalance handling, and verification-latency awareness in payment fraud systems. Saito and Rehmsmeier [8] proved the superiority of PR plots over ROC plots under skew. For calibration, Platt [6] and Zadrozny and Elkan [7] formalized sigmoid and decision-tree probability calibration. Lundberg and Lee [9] and Lundberg et al. [10] introduced SHAP and polynomial-time TreeSHAP for exact additive feature attributions. Recent UPI-specific studies such as Rani et al. [15] apply XGBoost to UPI anomaly patterns, while hybrid autoencoder-tree pipelines [18] combine representation learning with ensemble scoring.

## 4. Literature Comparison
| Study | Domain | Imbalance Strategy | Calibration / Thresholding | Explainability | Multi-Model Disagreement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chawla et al. [4] (2002) | General Imbalanced Tabular | SMOTE oversampling | Fixed `0.50` | None | No |
| Elkan [5] (2001) | Cost-Sensitive Learning | Cost matrix weighting | Bayes-optimal threshold | None | No |
| Dal Pozzolo et al. [12], [13] (2014, 2018) | Credit Card Fraud | Undersampling / streaming | Time-aware evaluation | None | No |
| Saito & Rehmsmeier [8] (2015) | Imbalanced Evaluation | PR-AUC metric analysis | Threshold-agnostic | None | No |
| Chen & Guestrin [1] / Ke et al. [2] / Prokhorenkova et al. [3] | Tabular GBDTs | `scale_pos_weight` | Raw log-odds / sigmoid | Tree importance | No |
| Lundberg et al. [10] (2020) | Tree XAI | Post-hoc attribution | Margin-space additivity | TreeSHAP | No |
| Rani et al. [15] (2024) | UPI Fraud | Ensemble / XGBoost | Standard cut-off | Limited | No |
| **Proposed Platform** | **UPI Fraud (Synthetic)** | **SMOTENC vs. Cost-Sensitive (Optuna PR-AUC)** | **Platt Scaling + 4 Cost Scenarios + GD** | **TreeSHAP + Plain-English Mapper** | **Yes (93f vs. 95f Triage Queue)** |

## 5. Research Gap
1. **G1-1 (ROC-AUC Illusion & Fixed Thresholds):** Many studies report ROC-AUC $> 0.99$ at $\theta = 0.50$ without evaluating false-positive friction or financial cost curves [8], [5].
2. **G1-2 (Uncontrolled SMOTENC vs. Cost-Sensitive Comparison):** Oversampling and class weighting are rarely benchmarked side-by-side under identical chronological zero-leakage splits with Bayesian hyperparameter tuning [11].
3. **G1-3 (Technical-Only XAI):** Raw log-odds SHAP values $\phi_j$ are opaque to non-ML investigators, risking misinterpretation as causal proof rather than statistical attribution [10].
4. **G1-4 (Silent Cross-Model Disagreement):** Multi-tier deployments (PSP app-only vs. central clearing house) produce divergent alert counts without structured disagreement triage or audit trails.

## 6. Problem Formulation
Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N$ denote a chronologically ordered stream of pre-authorization UPI transactions with $\mathbf{x}_i \in \mathbb{R}^d$ and binary label $y_i \in \{0, 1\}$, where $\pi = \frac{1}{N}\sum_{i=1}^N y_i \ll 0.05$. A tree ensemble outputs raw log-odds margin $f(\mathbf{x}_i) = \sum_{k=1}^K t_k(\mathbf{x}_i)$. Platt calibration [6] maps margins to calibrated probabilities:
$$p_{\text{cal}}(\mathbf{x}_i) = \sigma\big(w f(\mathbf{x}_i) + b\big) = \frac{1}{1 + \exp\big(-(w f(\mathbf{x}_i) + b)\big)} \quad \text{(Eq. 1)}$$
Given asymmetric false-negative cost $C_{\text{FN}}$ and false-positive cost $C_{\text{FP}}$, the optimal operating threshold $\theta^*$ minimizes expected financial loss:
$$\theta^* = \arg\min_{\theta \in (0,1)} \Big[ C_{\text{FN}} \cdot \text{FN}(\theta) + C_{\text{FP}} \cdot \text{FP}(\theta) \Big] \quad \text{(Eq. 2)}$$
For local explainability, TreeSHAP [10] decomposes the margin exactly as:
$$f(\mathbf{x}_i) = \phi_0 + \sum_{j=1}^d \phi_j(\mathbf{x}_i) \quad \text{(Eq. 3)}$$
and cross-model disagreement between app-only model $M_{\text{app}}$ ($d=93$) and combined model $M_{\text{comb}}$ ($d=95$) is defined by $\mathbb{I}(p_{\text{app}} \ge \theta_{\text{app}}) \neq \mathbb{I}(p_{\text{comb}} \ge \theta_{\text{comb}})$.

## 7. Proposed Methodology
### 7.1 Research Questions & Objectives
- **RQ1:** How do SMOTENC oversampling and cost-sensitive weighting compare across XGBoost, LightGBM, and CatBoost under strict chronological splits?
- **RQ2:** Can Platt calibration and cost-sensitive threshold optimization minimize simulated banking loss without excessive false-positive friction?
- **RQ3:** How can exact TreeSHAP attributions and cross-model disagreement tracking be operationalized for non-technical fraud analysts?

### 7.2 Dual-Regime Imbalance-Aware Training & Calibration
We evaluate six model configurations across three GBDT families: XGBoost [1], LightGBM [2], and CatBoost [3], under **Approach A (SMOTENC, `scale_pos_weight = 1.0`)** and **Approach B (Cost-Sensitive, `scale_pos_weight` $\in [70, 80]$)**. Hyperparameters are tuned via 15 Optuna TPE trials [11] maximizing validation PR-AUC. Decision boundaries are optimized via dense grid search ($\theta \in [0.01, 0.99]$) and verified with a differentiable sigmoid surrogate relaxation ($\tau = 0.03$) across $F_1$, $F_2$, and four financial cost ratios ($10:1$, $50:1$, $100:1$, $200:1$).

### 7.3 TreeSHAP Narrative Mapping & Model Disagreement Investigation
To bridge technical attributions and analyst triage, `explanation_mapper.py` translates top positive and negative log-odds drivers into plain-English findings accompanied by an explicit evidence-versus-inference disclaimer. When comparing `optimized_lightgbm_app` (93 features, $t^* = 0.1600$) against `optimized_catboost_combined` (95 features, $t^* = 0.9500$), disagreements are persisted in PostgreSQL (`model_disagreement_investigations`) with configurable priority tiers (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) and an immutable analyst review audit log.

![End-to-End Imbalance-Aware Supervised Architecture](figures/fig1_system_architecture.png)
*Figure 1: End-to-end supervised UPI fraud detection, calibration, TreeSHAP explanation, and cross-model disagreement architecture.*

## 8. Dataset Description
To maintain complete scientific transparency (`DATASET_AUTHENTICITY_AUDIT.md`), we document both synthetic corpora separately without mixing metrics:
1. **Primary Phase 1–8 Benchmark Corpus (`dataset/upi_transactions.csv`):** $100,000$ synthetic transactions (`seed=42`, `1.30%` fraud) partitioned chronologically into Train (`70,000` rows, `935` frauds, `73.87:1` imbalance; `phase4_train_smotenc.csv`: `89,784` rows, `23.08%` fraud), Validation (`15,000` rows, `188` frauds, `1.253%`), and untouched Test (`15,000` rows, `177` frauds, `1.180%`, `14,823` genuine). Feature engineering yields $41$ pre-authorization features ($14$ base, $5$ Robust Z-Score [16], [17], $1$–$5$ Standard Z-Score, $13$ anomaly flags, $4$ causal SVD components).
2. **Production Deployment Corpus (`dataset/synthetic_2026/`):** $200,000$ synthetic transactions (`140k`/`30k`/`30k`, `2.0%` fraud across scenarios `F01`–`F08`) plus a $34,000$-row Stage 8 independent holdout (`680` frauds), yielding $93$ application-only and $95$ combined one-hot features.

## 9. Experimental Setup
All preprocessing scalers (`RobustScaler`), MAD baselines, SVD projections, Optuna trials, Platt calibrators, and threshold selections were fitted strictly on training/validation partitions. Test partitions (`15,000`-row `phase4_test.csv` and `34,000`-row Stage 8 holdout) remained completely isolated until final evaluation.

## 10. Results
### 10.1 Phase 7 Chronological Test Evaluation ($N = 15,000$, $177$ Frauds, $1.180\%$ Prevalence)
| Model Configuration | Operating $\theta$ | PR-AUC | ROC-AUC | F1-Score | Recall | Precision | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (SMOTENC) | `0.71` (`Opt F1`) | `0.9539` | `0.9992` | `88.37%` | `85.88%` | `91.02%` | `15` | `25` |
| LightGBM (SMOTENC) | `0.66` (`Opt F1`) | `0.9533` | `0.9991` | `87.32%` | `83.62%` | `91.36%` | `14` | `29` |
| CatBoost (SMOTENC) | `0.82` (`Opt F1`) | `0.9552` | `0.9991` | `87.88%` | `81.92%` | `94.77%` | `8` | `32` |
| XGBoost (Cost-Sensitive) | `0.80` (`Opt F1`) | `0.9574` | `0.9992` | `88.70%` | `86.44%` | `91.07%` | `15` | `24` |
| **LightGBM (Cost-Sensitive)** | **`0.93` (`Opt F1`)** | **`0.9623`** | **`0.9994`** | **`90.91%`** | `87.57%` | **`94.51%`** | `9` | `22` |
| LightGBM (Cost-Sensitive) | `0.75` (`Opt F2`) | `0.9623` | `0.9994` | `87.57%` | `91.53%` | `83.94%` | `31` | `15` |
| LightGBM (Cost-Sensitive) | `0.10` (`Opt Cost`) | `0.9623` | `0.9994` | `64.94%` | **`99.44%`** | `48.22%` | `189` | **`1`** |
| CatBoost (Cost-Sensitive) | `0.92` (`Opt F1`) | `0.9442` | `0.9989` | `88.17%` | `84.18%` | `92.55%` | `12` | `28` |

Under the Standard Banking Cost model ($C_{\text{FN}} = \text{INR } 1,000, C_{\text{FP}} = \text{INR } 20$), LightGBM (Cost-Sensitive) at $\theta = 0.10$ achieves the lowest simulated loss of **INR 4,780** (`176/177` frauds intercepted, `1` FN).

![Phase 7 Test Set PR-AUC and F1 Comparison](figures/fig2_model_pr_f1_comparison.png)
*Figure 2: Phase 7 test set PR-AUC and optimized $F_1$-score across all six GBDT configurations ($N = 15,000$).*

### 10.2 Phase 8 TreeSHAP Explainability & Stage 8 / Cross-Model Comparison
Phase 8 TreeSHAP verification confirmed exact margin-space additivity ($|\Delta| = 1.42 \times 10^{-14}$ for LightGBM, $0.00$ for CatBoost) and a Spearman rank correlation of $0.5685$ between LightGBM and CatBoost attributions. On the `synthetic_2026` Stage 8 holdout ($N = 34,000$, $680$ frauds), `optimized_lightgbm_app` ($93$ features, $t^* = 0.16$) achieved $\text{PR-AUC} = 0.998273$, $\text{ROC-AUC} = 0.999961$, and $100\%$ recall (`Brier = 0.000620`), while `optimized_catboost_combined` ($95$ features, $t^* = 0.95$) achieved $\text{PR-AUC} = 1.0000$ (`Brier = 0.0`). On `validation.csv` ($N = 30,000$, $602$ frauds), the two models agreed on $29,954$ transactions ($99.85\%$) and disagreed on $46$ ($40$ LightGBM-only, $6$ CatBoost-only), demonstrating that divergent alert counts stem from asymmetric Stage 7 cost optimization ($0.16$ vs. $0.95$) and the two clearing-house network features.

![Top Global TreeSHAP Drivers](figures/fig3_shap_global_drivers.png)
*Figure 3: Top global TreeSHAP feature drivers (mean $|\phi_j|$) for LightGBM Cost-Sensitive in Phase 8.*

![Cross-Model Agreement Breakdown](figures/fig4_cross_model_disagreement.png)
*Figure 4: Cross-model agreement and disagreement breakdown between LightGBM App-Only ($t^*=0.16$) and CatBoost Combined ($t^*=0.95$) on `validation.csv` ($N=30,000$).*

## 11. Comparative Analysis
Cost-sensitive weighting outperformed SMOTENC oversampling across both XGBoost ($0.9574$ vs. $0.9539$ PR-AUC) and LightGBM ($0.9623$ vs. $0.9533$ PR-AUC) without generating $19,784$ synthetic minority interpolations that can shift posterior calibration. Furthermore, comparing LightGBM App-Only against CatBoost Combined exposes a principled two-tier operational pattern: high-recall PSP screening (`t* = 0.16`) paired with high-precision clearing-house confirmation (`t* = 0.95`).

## 12. Discussion
Our results confirm Saito and Rehmsmeier's [8] warning: on `phase4_test.csv`, even the lowest-performing model scored $\text{ROC-AUC} = 0.9989$, whereas PR-AUC ($0.9442$–$0.9623$) and $F_1$ ($87.32\%$–$90.91\%$) meaningfully differentiated models. Similarly, threshold tuning shifted LightGBM Cost-Sensitive $F_1$ from $82.29\%$ (at $\theta = 0.50$) to $90.91\%$ (at $\theta = 0.93$), demonstrating that default $0.50$ cut-offs are suboptimal under asymmetric costs [5].

## 13. Limitations
1. **Synthetic Data Provenance:** All evaluated corpora (`upi_transactions.csv`, `synthetic_2026`, `custom_80k_20k`) are synthetic simulations; structural separability (especially in clearing-house features) does not establish real-world NPCI accuracy.
2. **Single-Seed Runs:** Stage 5–7 and Phase 5–7 used fixed `random_state=42` without multi-seed confidence intervals.
3. **Simulated Financial Costs:** INR $1,000$ FN and INR $20$ FP weights are parameterized assumptions rather than audited bank chargeback figures.

## 14. Future Work
Future work includes (1) NDA-backed validation on anonymized live UPI traffic, (2) 5-seed bootstrap confidence intervals and DeLong significance tests, (3) analyst user studies evaluating plain-English SHAP comprehension, and (4) feedback-driven threshold adaptation from resolved `Model Disagreement Investigation` outcomes.

## 15. Conclusion
Imbalance-aware gradient boosting—specifically cost-sensitive LightGBM paired with Platt probability calibration, cost-optimal thresholding, exact TreeSHAP explanations, and cross-model disagreement triage—provides a transparent, mathematically grounded framework for UPI fraud intelligence. While demonstrated on synthetic benchmarks, the modular architecture establishes a rigorous foundation for future real-world validation.

## References
[1] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD)*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.  
[2] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.  
[3] L. Prokhorenkova et al., "CatBoost: Unbiased Boosting with Categorical Features," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 31, 2018.  
[4] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002, doi: 10.1613/jair.953.  
[5] C. Elkan, "The Foundations of Cost-Sensitive Learning," in *Proc. 17th Int. Joint Conf. Artif. Intell. (IJCAI)*, 2001, pp. 973–978.  
[6] J. C. Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods," in *Adv. Large Margin Classifiers*, MIT Press, 2000, pp. 61–74.  
[7] B. Zadrozny and C. Elkan, "Obtaining Calibrated Probability Estimates from Decision Trees and Naive Bayesian Classifiers," in *Proc. 18th Int. Conf. Mach. Learn. (ICML)*, 2001, pp. 609–616.  
[8] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, vol. 10, no. 3, p. e0118432, 2015, doi: 10.1371/journal.pone.0118432.  
[9] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.  
[10] S. M. Lundberg et al., "From Local Explanations to Global Understanding with Explainable AI for Trees," *Nature Mach. Intell.*, vol. 2, pp. 56–67, 2020, doi: 10.1038/s42256-019-0138-9.  
[11] T. Akiba et al., "Optuna: A Next-generation Hyperparameter Optimization Framework," in *Proc. 25th ACM SIGKDD (KDD)*, 2019, pp. 2623–2631, doi: 10.1145/3292500.3330701.  
[12] A. Dal Pozzolo et al., "Learned Lessons in Credit Card Fraud Detection from a Practitioner Perspective," *Expert Syst. Appl.*, vol. 41, no. 10, pp. 4915–4928, 2014, doi: 10.1016/j.eswa.2014.02.026.  
[13] A. Dal Pozzolo et al., "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 29, no. 8, pp. 3784–3797, 2018, doi: 10.1109/TNNLS.2017.2736643.  
[14] E. A. Lopez-Rojas, A. Elmir, and S. Axelsson, "PaySim: A Financial Mobile Money Simulator for Fraud Detection," in *Proc. 28th Eur. Model. Simul. Symp. (EMSS)*, 2016, pp. 249–255.  
[15] R. Rani, A. Alam, and A. Javed, "Secure UPI: Machine Learning-Driven Fraud Detection System for UPI Transactions," in *2024 2nd Int. Conf. Disruptive Technol. (ICDT)*, 2024, doi: 10.1109/ICDT61202.2024.10489682.  
[16] F. R. Hampel, "The Influence Curve and Its Role in Robust Estimation," *J. Amer. Statist. Assoc.*, vol. 69, no. 346, pp. 383–393, 1974, doi: 10.1080/01621459.1974.10482962.  
[17] P. J. Rousseeuw and C. Croux, "Alternatives to the Median Absolute Deviation," *J. Amer. Statist. Assoc.*, vol. 88, no. 424, pp. 1273–1283, 1993, doi: 10.1080/01621459.1993.10476408.  
[18] T.-H. Lin and J.-R. Jiang, "Credit Card Fraud Detection with Autoencoder and Probabilistic Random Forest," *Mathematics*, vol. 9, no. 21, p. 2683, 2021, doi: 10.3390/math9212683.
