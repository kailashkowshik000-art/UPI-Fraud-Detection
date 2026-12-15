# Test-Set Usage and Protocol Integrity Audit

**Project:** Fraud Detection in UPI Transactions Using Machine Learning  
**Audit Target:** Stage 5 Model Evaluation & Selection Protocol  
**Audit Date:** 2026-11-15 17:45:05  
**Status:** AUDITED & CLASSIFIED  

---

## 1. Chronology of Test Dataset Access

An inspection of the experiment source code (`simulation/train_stage5_models.py`), script logs, and file timestamps reveals the exact sequence of data access:

1. **Initial Load (`train_stage5_models.py` lines 145–158):**
   - The test set (`dataset/synthetic_2026/processed/test.csv`, $N = 30,000$, Days 153–180) was loaded into memory simultaneously with `train_original.csv`, `train_smotenc.csv`, and `validation.csv` at execution startup.
2. **Model Training & Benchmarking (`train_stage5_models.py` lines 246–275):**
   - During the training loop, each of the 10 models was fitted on the training split, and then immediately evaluated on **both** the validation set and the test set to generate comparative benchmarking metrics in a single batch.
3. **Threshold Selection Protocol (`train_stage5_models.py` lines 264–268):**
   - **Confirmed Fact:** The decision threshold $t^* = 0.9500$ was computed strictly from the **Validation Set** (`val_metrics = self._evaluate_predictions(val_y, val_prob)`), where precision-recall curve maximization was performed.
   - The resulting threshold `opt_thresh` was then passed into `test_metrics = self._evaluate_predictions(test_y, test_prob, optimal_thresh=opt_thresh)`.
   - **Confirmed Fact:** Test targets ($y_{test}$) were **not** used to search or tune the decision threshold $t^*$.
4. **Champion Selection Protocol (`train_stage5_models.py` lines 548–557):**
   - **Confirmed Fact:** The champion model was sorted and selected strictly using `val_pr_auc`, `val_f1_tuned`, `val_financial_cost_inr`, approach priority, and training time.
   - Held-out test performance did **not** determine champion selection (LightGBM Approach B, XGBoost Approach B, and CatBoost Approach B all tied at 1.0000 on validation PR-AUC; LightGBM won based on efficiency and prior preservation).

---

## 2. Test Dataset Classification

Because `test.csv` was scored across 10 configurations during Stage 5 and its predictions were written to `models/synthetic_2026/stage5_test_predictions.csv`, the test dataset must formally be classified as:

> **Formal Classification: PREVIOUSLY EVALUATED HELD-OUT DATASET**  
> *It must NEVER be described as an "untouched" or "blind" partition in future research.*

### Established Facts vs. Unverifiable Claims:
- **[Confirmed Fact]** No test set data entered training gradient updates or tree-splitting steps (zero data leakage into model weights).
- **[Confirmed Fact]** Preprocessing statistics (RobustScaler medians/IQRs and one-hot encodings) were fit strictly on `train_original.csv` and frozen during Stage 4.
- **[Confirmed Fact]** Optimal threshold $t^* = 0.9500$ was derived on `validation.csv`.
- **[Confirmed Fact]** Hyperparameters (e.g. `n_estimators=150`, `max_depth=6`, `num_leaves=31`, `scale_pos_weight=48.8575`) were fixed standard configurations and were not iteratively grid-searched against test loss.
- **[Limitation]** Because test evaluation was performed in the same automated script as validation, researchers had full visibility into test scores when documenting Stage 5.

---

## 3. Recommended Independent Evaluation Protocol for Future Stages

To eliminate any ambiguity of test-set exposure prior to Stage 6 or academic publication, the following protocol is recommended:
1. **Fresh Simulation Batch (Out-of-Distribution Temporal Test):**
   - Generate a secondary 50,000-transaction simulation partition covering **Days 181–210** (July 2024) using new random seeds and adversarial concept drifts.
2. **Double-Blind Scoring Script:**
   - Score the frozen `models/synthetic_2026/approach_b/lightgbm.pkl` against the blind July 2024 partition without any access to the ground-truth target until predictions are hashed and locked.
