/**
 * data/historicalBenchmarks.ts — Verified Stage 6–8 Offline Evaluation Artifacts
 * ==============================================================================
 * Strictly reflects historical offline evaluation results recorded in:
 * - results/stage6/metrics/optimized_model_comparison.csv
 * - results/stage7/metrics/threshold_sweep_results.csv (N = 84,000 OOF Temporal CV)
 * - results/stage8/metrics/stage8_model_evaluation_comparison.csv (N = 34,000 Independent Test)
 *
 * Clearly distinguished from live PostgreSQL transaction telemetry.
 */

export interface Stage8ModelMetric {
  model_id: string;
  model_configuration: string;
  feature_group: string;
  feature_count: number;
  operating_threshold: number;
  operating_note: string;
  pr_auc: number;
  roc_auc: number;
  precision: number;
  recall: number;
  f1_score: number;
  f2_score: number;
  specificity: number;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  brier_score_calibrated: number;
  ece_calibrated: number;
  financial_loss_inr: number;
  latency_per_txn_ms: number;
}

export const STAGE8_DATASET_META = {
  datasetLabel: 'Stage 8 Independent Future-Period Evaluation Cohort',
  totalSamples: 34000,
  fraudCount: 680,
  genuineCount: 33320,
  prevalencePct: 2.0,
  oofValidationTotal: 84000,
  oofFraudCount: 1732,
  oofGenuineCount: 82268,
};

export const STAGE8_EVALUATION_METRICS: Stage8ModelMetric[] = [
  {
    model_id: 'optimized_lightgbm_app',
    model_configuration: 'Optimized LightGBM (Application-Only)',
    feature_group: 'Application-Only (93)',
    feature_count: 93,
    operating_threshold: 0.16,
    operating_note: 'Stage 7 Cost-Minimized Champion (t* = 0.16)',
    pr_auc: 0.998273,
    roc_auc: 0.999961,
    precision: 0.7861,
    recall: 1.0,
    f1_score: 0.8803,
    f2_score: 0.9484,
    specificity: 0.9944,
    tp: 680,
    tn: 33135,
    fp: 185,
    fn: 0,
    brier_score_calibrated: 0.00062,
    ece_calibrated: 0.00053,
    financial_loss_inr: 3700.0,
    latency_per_txn_ms: 0.0028,
  },
  {
    model_id: 'optimized_catboost_combined',
    model_configuration: 'Optimized CatBoost (Combined)',
    feature_group: 'Combined (95)',
    feature_count: 95,
    operating_threshold: 0.95,
    operating_note: 'Stage 7 Cost-Minimized Champion (t* = 0.95)',
    pr_auc: 1.0,
    roc_auc: 1.0,
    precision: 1.0,
    recall: 1.0,
    f1_score: 1.0,
    f2_score: 1.0,
    specificity: 1.0,
    tp: 680,
    tn: 33320,
    fp: 0,
    fn: 0,
    brier_score_calibrated: 0.0,
    ece_calibrated: 0.00001,
    financial_loss_inr: 0.0,
    latency_per_txn_ms: 0.0003,
  },
  {
    model_id: 'optimized_xgboost_app',
    model_configuration: 'Optimized XGBoost (Application-Only)',
    feature_group: 'Application-Only (93)',
    feature_count: 93,
    operating_threshold: 0.5,
    operating_note: 'Standard Baseline (t = 0.50)',
    pr_auc: 0.998117,
    roc_auc: 0.999957,
    precision: 0.8827,
    recall: 0.9956,
    f1_score: 0.9357,
    f2_score: 0.9707,
    specificity: 0.9973,
    tp: 677,
    tn: 33230,
    fp: 90,
    fn: 3,
    brier_score_calibrated: 0.000562,
    ece_calibrated: 0.00035,
    financial_loss_inr: 4800.0,
    latency_per_txn_ms: 0.0017,
  },
  {
    model_id: 'optimized_catboost_app',
    model_configuration: 'Optimized CatBoost (Application-Only)',
    feature_group: 'Application-Only (93)',
    feature_count: 93,
    operating_threshold: 0.5,
    operating_note: 'Standard Baseline (t = 0.50)',
    pr_auc: 0.997677,
    roc_auc: 0.999946,
    precision: 0.8246,
    recall: 0.9956,
    f1_score: 0.9021,
    f2_score: 0.9559,
    specificity: 0.9957,
    tp: 677,
    tn: 33176,
    fp: 144,
    fn: 3,
    brier_score_calibrated: 0.000624,
    ece_calibrated: 0.0004,
    financial_loss_inr: 5880.0,
    latency_per_txn_ms: 0.0006,
  },
  {
    model_id: 'optimized_xgboost_combined',
    model_configuration: 'Optimized XGBoost (Combined)',
    feature_group: 'Combined (95)',
    feature_count: 95,
    operating_threshold: 0.5,
    operating_note: 'Standard Baseline (t = 0.50)',
    pr_auc: 1.0,
    roc_auc: 1.0,
    precision: 1.0,
    recall: 1.0,
    f1_score: 1.0,
    f2_score: 1.0,
    specificity: 1.0,
    tp: 680,
    tn: 33320,
    fp: 0,
    fn: 0,
    brier_score_calibrated: 0.0,
    ece_calibrated: 0.00001,
    financial_loss_inr: 0.0,
    latency_per_txn_ms: 0.0009,
  },
  {
    model_id: 'optimized_lightgbm_combined',
    model_configuration: 'Optimized LightGBM (Combined)',
    feature_group: 'Combined (95)',
    feature_count: 95,
    operating_threshold: 0.5,
    operating_note: 'Standard Baseline (t = 0.50)',
    pr_auc: 1.0,
    roc_auc: 1.0,
    precision: 1.0,
    recall: 1.0,
    f1_score: 1.0,
    f2_score: 1.0,
    specificity: 1.0,
    tp: 680,
    tn: 33320,
    fp: 0,
    fn: 0,
    brier_score_calibrated: 0.0,
    ece_calibrated: 0.00001,
    financial_loss_inr: 0.0,
    latency_per_txn_ms: 0.001,
  },
];

export interface ThresholdSweepPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  loss: number;
}

// Verified Stage 7 Out-of-Fold Temporal CV (N = 84,000) Threshold Sweep Points
export const STAGE7_SWEEP_CURVES: {
  lgb_app: ThresholdSweepPoint[];
  cat_comb: ThresholdSweepPoint[];
} = {
  lgb_app: [
    { threshold: 0.05, precision: 0.7093, recall: 1.0, f1: 0.8299, loss: 14200 },
    { threshold: 0.1, precision: 0.7896, recall: 0.9988, f1: 0.882, loss: 11220 },
    { threshold: 0.15, precision: 0.8207, recall: 0.9988, f1: 0.901, loss: 9560 },
    { threshold: 0.16, precision: 0.823, recall: 0.9988, f1: 0.9025, loss: 9440 },
    { threshold: 0.2, precision: 0.8367, recall: 0.9971, f1: 0.9099, loss: 11740 },
    { threshold: 0.25, precision: 0.855, recall: 0.9971, f1: 0.9206, loss: 10860 },
    { threshold: 0.3, precision: 0.8674, recall: 0.9971, f1: 0.9277, loss: 10280 },
    { threshold: 0.35, precision: 0.8824, recall: 0.9965, f1: 0.936, loss: 10600 },
    { threshold: 0.4, precision: 0.8923, recall: 0.9954, f1: 0.941, loss: 12160 },
    { threshold: 0.45, precision: 0.9003, recall: 0.9954, f1: 0.9454, loss: 11820 },
    { threshold: 0.5, precision: 0.9067, recall: 0.9936, f1: 0.9482, loss: 14540 },
    { threshold: 0.55, precision: 0.9125, recall: 0.9936, f1: 0.9514, loss: 14300 },
    { threshold: 0.6, precision: 0.9212, recall: 0.9925, f1: 0.9555, loss: 15940 },
    { threshold: 0.65, precision: 0.9311, recall: 0.9902, f1: 0.9597, loss: 19540 },
    { threshold: 0.7, precision: 0.9381, recall: 0.9885, f1: 0.9626, loss: 22260 },
    { threshold: 0.75, precision: 0.9463, recall: 0.9873, f1: 0.9664, loss: 23940 },
    { threshold: 0.8, precision: 0.9563, recall: 0.9861, f1: 0.971, loss: 25560 },
    { threshold: 0.85, precision: 0.9637, recall: 0.9821, f1: 0.9728, loss: 32280 },
    { threshold: 0.9, precision: 0.9774, recall: 0.9758, f1: 0.9766, loss: 42780 },
    { threshold: 0.95, precision: 0.9894, recall: 0.9665, f1: 0.9778, loss: 58360 },
  ],
  cat_comb: [
    { threshold: 0.05, precision: 0.9398, recall: 1.0, f1: 0.969, loss: 2220 },
    { threshold: 0.1, precision: 0.9665, recall: 1.0, f1: 0.983, loss: 1200 },
    { threshold: 0.15, precision: 0.9747, recall: 1.0, f1: 0.9872, loss: 900 },
    { threshold: 0.2, precision: 0.9802, recall: 1.0, f1: 0.99, loss: 700 },
    { threshold: 0.25, precision: 0.9824, recall: 1.0, f1: 0.9911, loss: 620 },
    { threshold: 0.3, precision: 0.9852, recall: 1.0, f1: 0.9926, loss: 520 },
    { threshold: 0.35, precision: 0.9858, recall: 1.0, f1: 0.9928, loss: 500 },
    { threshold: 0.4, precision: 0.9869, recall: 1.0, f1: 0.9934, loss: 460 },
    { threshold: 0.45, precision: 0.9897, recall: 1.0, f1: 0.9948, loss: 360 },
    { threshold: 0.5, precision: 0.9897, recall: 1.0, f1: 0.9948, loss: 360 },
    { threshold: 0.55, precision: 0.9903, recall: 1.0, f1: 0.9951, loss: 340 },
    { threshold: 0.6, precision: 0.9931, recall: 1.0, f1: 0.9965, loss: 240 },
    { threshold: 0.65, precision: 0.9943, recall: 1.0, f1: 0.9971, loss: 200 },
    { threshold: 0.7, precision: 0.996, recall: 1.0, f1: 0.998, loss: 140 },
    { threshold: 0.75, precision: 0.9965, recall: 1.0, f1: 0.9983, loss: 120 },
    { threshold: 0.8, precision: 0.9971, recall: 1.0, f1: 0.9986, loss: 100 },
    { threshold: 0.85, precision: 0.9977, recall: 1.0, f1: 0.9988, loss: 80 },
    { threshold: 0.9, precision: 0.9983, recall: 1.0, f1: 0.9991, loss: 60 },
    { threshold: 0.95, precision: 0.9988, recall: 1.0, f1: 0.9994, loss: 40 },
  ],
};
