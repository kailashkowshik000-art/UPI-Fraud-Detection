/**
 * types/api.ts — Comprehensive TypeScript Interfaces for Backend API Contracts
 * ===========================================================================
 * Strictly aligns with Stage 10 and Stage 11 FastAPI and PostgreSQL Pydantic models.
 */

// -------------------------------------------------------------
// Transaction Payload (47 Raw ML Features + 5 Tracking Metadata)
// -------------------------------------------------------------
export interface TransactionPayload {
  transaction_id?: string | null;
  timestamp?: string | null;
  sender_id?: string | null;
  receiver_id?: string | null;
  device_id?: string | null;

  // 27 Numerical Features
  step: number;
  hour_of_day: number;
  day_of_week: number;
  amount: number;
  sender_account_age_days: number;
  sender_balance_before: number;
  ip_reputation_score: number;
  geo_distance_from_home_km: number;
  geo_distance_from_last_txn_km: number;
  speed_from_last_txn_kmh: number;
  sender_historical_txn_count: number;
  sender_historical_avg_amount: number;
  sender_historical_std_amount: number;
  sender_historical_max_amount: number;
  amount_to_historical_avg_ratio: number;
  amount_to_historical_max_ratio: number;
  balance_utilization_ratio: number;
  txn_count_last_10m: number;
  txn_amount_sum_last_10m: number;
  txn_count_last_1h: number;
  txn_amount_sum_last_1h: number;
  txn_count_last_24h: number;
  txn_amount_sum_last_24h: number;
  receiver_age_days: number;
  device_distinct_users_count: number;
  receiver_distinct_senders_last_24h?: number | null;
  receiver_inflow_to_outflow_ratio_24h?: number | null;

  // 11 Binary Markers [0 or 1]
  is_weekend: number;
  receiver_is_merchant: number;
  is_interbank: number;
  is_device_rooted: number;
  is_emulator: number;
  device_app_version_outdated: number;
  is_vpn_or_proxy: number;
  is_unusual_location: number;
  is_first_interaction_with_receiver: number;
  is_nocturnal_transaction: number;
  is_new_device_for_user: number;

  // 9 Categoricals
  transaction_type: string;
  channel: string;
  merchant_category: string;
  sender_bank: string;
  receiver_bank: string;
  device_os: string;
  network_type: string;
  sim_card_carrier: string;
  sender_state: string;
}

// -------------------------------------------------------------
// Inference Request & Response
// -------------------------------------------------------------
export interface SinglePredictionRequest {
  transaction: TransactionPayload;
  model_id?: string;
}

export interface HumanReasonItem {
  feature_name: string;
  raw_field: string;
  raw_value: string | number | boolean | null;
  shap_attribution: number;
  direction: 'INCREASES_FRAUD_RISK' | 'DECREASES_FRAUD_RISK';
  category: string;
  title?: string | null;
  reason: string;
}

export interface PersistedExplanationSnapshot {
  human_summary?: string | null;
  top_risk_reasons?: HumanReasonItem[];
  top_mitigating_reasons?: HumanReasonItem[];
  recommended_actions?: string[];
  evidence_distinction?: string | null;
}

export interface SinglePredictionResponse {
  transaction_id?: string | null;
  model_id: string;
  model_name: string;
  feature_group: string;
  features_used_count: number;
  raw_margin_score: number;
  raw_probability: number;
  calibrated_probability: number;
  operating_threshold: number;
  predicted_class: number;
  predicted_label: 'FRAUD' | 'GENUINE';
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  inference_time_ms: number;
  disclaimer: string;
  explanation_summary?: string | null;
  top_risk_reasons?: HumanReasonItem[];
  top_mitigating_reasons?: HumanReasonItem[];
  recommended_actions?: string[];
  evidence_distinction?: string | null;
}

export interface BatchPredictionRequest {
  transactions: TransactionPayload[];
  model_id?: string;
  workspace_id?: 'private' | 'shared_demo';
  visibility?: 'PRIVATE' | 'SHARED_DEMO';
  filename?: string;
}

export interface BatchSummary {
  total_transactions: number;
  predicted_fraud_count: number;
  predicted_genuine_count: number;
  fraud_prevalence_pct: number;
  average_calibrated_probability: number;
  high_or_critical_risk_count: number;
  high_risk_count?: number;
  critical_risk_count?: number;
  operating_threshold: number;
}

export interface CsvMissingFieldInfo {
  field: string;
  reason: string;
  resolution: string;
}

export interface CsvInspectionResponse {
  filename?: string | null;
  model_id: string;
  feature_group: string;
  total_rows_detected: number;
  total_columns_detected: number;
  valid_rows_count: number;
  invalid_rows_count: number;
  mapped_columns: Record<string, string>;
  mapped_count: number;
  derived_features: string[];
  derived_count: number;
  ignored_columns: string[];
  ignored_count: number;
  ambiguous_columns: Record<string, string[]>;
  missing_essential_fields: CsvMissingFieldInfo[];
  missing_count: number;
  duplicate_transaction_ids: string[];
  row_issues: Array<{ row_number: number; transaction_id?: string | null; reason: string }>;
  status_messages: string[];
  can_score: boolean;
}

export interface BatchPredictionResponse {
  batch_id?: string | null;
  workspace_id?: string;
  visibility?: string;
  model_id: string;
  summary: BatchSummary;
  predictions: SinglePredictionResponse[];
  total_batch_latency_ms: number;
  disclaimer: string;
  mapping_summary?: CsvInspectionResponse | null;
}

export interface ModelComparisonSummary {
  model_id: string;
  model_name: string;
  feature_group: string;
  feature_count: number;
  operating_threshold: number;
  fraud_count: number;
  genuine_count: number;
  average_probability: number;
  high_or_critical_risk_count: number;
  latency_ms: number;
  precision?: number | null;
  recall?: number | null;
  f1_score?: number | null;
  pr_auc?: number | null;
  roc_auc?: number | null;
  confusion_matrix?: number[][] | null;
}

export interface BatchComparisonRow {
  transaction_id: string;
  actual_label?: number | null;
  primary_probability: number;
  primary_prediction: string;
  primary_risk_level: string;
  secondary_probability: number;
  secondary_prediction: string;
  secondary_risk_level: string;
  disagreement: boolean;
}

export interface BatchComparisonResponse {
  batch_id?: string | null;
  filename?: string | null;
  total_transactions: number;
  has_ground_truth: boolean;
  primary_model: ModelComparisonSummary;
  secondary_model: ModelComparisonSummary;
  agreement_count: number;
  agreement_pct: number;
  disagreement_count: number;
  disagreement_pct: number;
  primary_only_fraud_count: number;
  secondary_only_fraud_count: number;
  both_fraud_count?: number;
  both_genuine_count?: number;
  investigations_created?: number;
  rows: BatchComparisonRow[];
  disclaimer: string;
}

export interface DisagreementHistoryItem {
  id: number;
  investigation_id: string;
  actor_user_id?: number | null;
  actor_username?: string | null;
  action_type: string;
  previous_status?: string | null;
  new_status?: string | null;
  previous_priority?: string | null;
  new_priority?: string | null;
  notes?: string | null;
  created_at: string;
}

export interface DisagreementInvestigationItem {
  id: number;
  investigation_id: string;
  transaction_id: string;
  batch_id: string;
  owner_user_id: number;
  workspace_id: string;
  visibility: string;
  lightgbm_probability: number;
  lightgbm_prediction: string;
  lightgbm_threshold: number;
  catboost_probability: number;
  catboost_prediction: string;
  catboost_threshold: number;
  probability_delta: number;
  disagreement_category: 'LIGHTGBM_ONLY_FRAUD' | 'CATBOOST_ONLY_FRAUD' | 'BOTH_FRAUD' | string;
  investigation_priority: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | string;
  review_status: 'PENDING' | 'UNDER_REVIEW' | 'CONFIRMED_FRAUD' | 'FALSE_POSITIVE' | 'INCONCLUSIVE' | string;
  analyst_notes?: string | null;
  reviewer_id?: number | null;
  reviewed_at?: string | null;
  ground_truth_label?: number | null;
  transaction_amount?: number | null;
  transaction_type?: string | null;
  channel?: string | null;
  sender_id?: string | null;
  receiver_id?: string | null;
  transaction_timestamp?: string | null;
  created_at: string;
  updated_at: string;
}

export interface DisagreementSummaryResponse {
  total_disagreements: number;
  lightgbm_only_fraud: number;
  catboost_only_fraud: number;
  both_fraud: number;
  both_genuine: number;
  unreviewed_count: number;
  confirmed_fraud_count: number;
  false_positive_count: number;
}

export interface DisagreementListResponse {
  total: number;
  limit: number;
  offset: number;
  summary: DisagreementSummaryResponse;
  items: DisagreementInvestigationItem[];
}

export interface DisagreementAnalysisBlock {
  flagged_model: string;
  cleared_model: string;
  probability_delta: number;
  lightgbm_threshold_margin: number;
  catboost_threshold_margin: number;
  near_threshold_flag: boolean;
  additional_features_only_in_combined: string[];
  additional_feature_values: Record<string, unknown>;
  objective_summary: string;
}

export interface DisagreementDetailResponse {
  investigation: DisagreementInvestigationItem;
  transaction_metadata: Record<string, unknown>;
  analysis: DisagreementAnalysisBlock;
  history: DisagreementHistoryItem[];
}

export interface ModelShapFeatureItem {
  feature_name: string;
  raw_value?: string | number | boolean | null;
  shap_value: number;
  direction: 'INCREASES_FRAUD_RISK' | 'DECREASES_FRAUD_RISK' | string;
}

export interface ModelExplainabilityBlock {
  model_id: string;
  model_name: string;
  available: boolean;
  unavailable_reason?: string | null;
  calibrated_probability?: number | null;
  operating_threshold?: number | null;
  predicted_label?: string | null;
  top_positive_contributors: ModelShapFeatureItem[];
  top_negative_contributors: ModelShapFeatureItem[];
}

export interface FeatureImportanceComparisonItem {
  feature_name: string;
  lightgbm_shap?: number | null;
  catboost_shap?: number | null;
  raw_value?: string | number | boolean | null;
}

export interface DisagreementExplainabilityResponse {
  investigation_id: string;
  transaction_id: string;
  lightgbm_explanation: ModelExplainabilityBlock;
  catboost_explanation: ModelExplainabilityBlock;
  feature_importance_comparison: FeatureImportanceComparisonItem[];
  evidence_note: string;
}

// -------------------------------------------------------------
// Explainability (SHAP)
// -------------------------------------------------------------
export interface FeatureAttribution {
  feature_name: string;
  feature_value: string | number;
  raw_value?: string | number | boolean | null;
  shap_attribution: number;
  direction: 'INCREASES_FRAUD_RISK' | 'DECREASES_FRAUD_RISK';
}

export interface ExplanationRequest {
  transaction: TransactionPayload;
  model_id?: string;
  top_n?: number;
}

export interface ExplanationResponse {
  transaction_id?: string | null;
  model_id: string;
  model_name: string;
  feature_group: string;
  feature_count: number;
  base_value: number;
  raw_margin_score: number;
  calibrated_probability: number;
  operating_threshold: number;
  predicted_label: string;
  risk_level?: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL' | null;
  top_positive_risk_contributors: FeatureAttribution[];
  top_negative_risk_contributors: FeatureAttribution[];
  all_feature_attributions: Record<string, number>;
  human_summary?: string | null;
  human_readable_reasons?: HumanReasonItem[];
  mitigating_reasons?: HumanReasonItem[];
  recommended_actions?: string[];
  evidence_distinction?: string | null;
  snapshot_source?: string | null;
  output_space: string;
  explanation_note: string;
  disclaimer: string;
}

// -------------------------------------------------------------
// Model Registry & Health
// -------------------------------------------------------------
export interface ModelInfoItem {
  model_id: string;
  name: string;
  tier: string;
  feature_group: string;
  feature_count: number;
  operating_threshold: number;
  calibrator: string;
  requires_network_telemetry: boolean;
  is_default: boolean;
  description: string;
}

export interface ModelListResponse {
  total_models_available: number;
  default_model: string;
  models: ModelInfoItem[];
  disclaimer: string;
}

export interface HealthResponse {
  status: 'healthy' | 'degraded';
  version: string;
  models_loaded: number;
  loaded_model_ids: string[];
  database_connected: boolean;
  disclaimer: string;
}

// -------------------------------------------------------------
// Relational Entities (PostgreSQL Stage 11)
// -------------------------------------------------------------
export interface TransactionResponseItem {
  id: number;
  transaction_id: string;
  transaction_timestamp: string;
  transaction_amount: number;
  sender_id?: string | null;
  receiver_id?: string | null;
  transaction_channel?: string | null;
  transaction_type?: string | null;
  sender_bank?: string | null;
  receiver_bank?: string | null;
  transaction_status: string;
  raw_feature_snapshot?: TransactionPayload | null;
  has_feature_snapshot?: boolean;
  created_at: string;
}

export interface PredictionResponseItem {
  id: number;
  transaction_id: string;
  model_name: string;
  model_configuration: string;
  raw_model_score: number;
  calibrated_probability: number;
  decision_threshold: number;
  predicted_class: number;
  risk_level: string;
  prediction_timestamp: string;
  inference_duration_ms: number;
  explanation_json?: PersistedExplanationSnapshot | null;
}

export interface AlertResponseItem {
  id: number;
  prediction_id: number;
  transaction_id: string;
  alert_level: 'HIGH' | 'CRITICAL';
  alert_status: 'OPEN' | 'UNDER_REVIEW' | 'RESOLVED' | 'FALSE_POSITIVE';
  alert_description: string;
  created_at: string;
  updated_at: string;
}

export interface TransactionDetailResponse {
  transaction: TransactionResponseItem;
  predictions: PredictionResponseItem[];
  alerts: AlertResponseItem[];
}

export interface TransactionListResponse {
  total: number;
  limit: number;
  offset: number;
  transactions: TransactionResponseItem[];
}

export interface PredictionListResponse {
  total: number;
  limit: number;
  offset: number;
  predictions: PredictionResponseItem[];
}

export interface AlertListResponse {
  total: number;
  limit: number;
  offset: number;
  alerts: AlertResponseItem[];
}

export interface AlertStatusUpdate {
  alert_status: 'OPEN' | 'UNDER_REVIEW' | 'RESOLVED' | 'FALSE_POSITIVE';
  notes?: string | null;
}

export interface AnalyticsSummaryResponse {
  total_transactions_analyzed: number;
  total_predictions: number;
  predicted_fraud_count: number;
  predicted_genuine_count: number;
  fraud_prediction_percentage: number;
  open_alerts: number;
  resolved_alerts: number;
  high_risk_transactions: number;
  disclaimer: string;
}

// -------------------------------------------------------------
// Stage 15 Step 1: Dataset Studio (Cleaning, Preview & Download)
// -------------------------------------------------------------
export interface CleaningOperationItem {
  operation_code: string;
  title: string;
  description: string;
  records_affected: number;
  fields_affected: string[];
  severity: 'INFO' | 'CLEANED' | 'FLAGGED' | 'PRESERVED';
}

export interface ColumnProfileItem {
  column_name: string;
  raw_dtype: string;
  cleaned_dtype: string;
  semantic_role:
    | 'ml_input'
    | 'target'
    | 'quarantined_metadata'
    | 'identifier'
    | 'temporal_source'
    | 'unclassified';
  missing_before: number;
  missing_after: number;
  unique_before: number;
  unique_after: number;
  min_before?: string | null;
  max_before?: string | null;
  mean_before?: string | null;
  min_after?: string | null;
  max_after?: string | null;
  mean_after?: string | null;
  sample_values: string[];
}

export interface SchemaClassificationInfo {
  detected_schema: 'synthetic_2026_47_features' | 'custom_80k_20k_38_columns' | 'generic_csv';
  schema_label: string;
  schema_match_pct: number;
  candidate_target_columns: string[];
  detected_target_column?: string | null;
  target_validation_status: 'VALID_BINARY_SUPERVISED' | 'INVALID_OR_UNUSABLE' | 'NONE_DETECTED';
  target_validation_reason: string;
  recommended_learning_mode: 'supervised' | 'unsupervised';
  quarantined_columns: string[];
  ml_input_columns: string[];
}

export interface DatasetOverview {
  session_id: string;
  dataset_name: string;
  file_size_bytes: number;
  raw_rows: number;
  raw_columns: number;
  cleaned_rows: number;
  cleaned_columns: number;
  total_cells_modified: number;
  total_missing_before: number;
  total_missing_after: number;
  structural_nulls_count: number;
  critical_missing_count: number;
  exact_duplicates_removed: number;
  duplicate_id_conflicts: number;
  chronological_timestamps?: boolean | null;
  timestamp_column_detected?: string | null;
  created_at: string;
}

export interface PreviewRowItem {
  original_row_number: number;
  status: 'UNCHANGED' | 'MODIFIED' | 'FLAGGED' | 'REMOVED_DUPLICATE';
  modified_columns: string[];
  flagged_columns: string[];
  flags_detail: string[];
  data: Record<string, any>;
}

export interface DatasetPreviewResponse {
  session_id: string;
  dataset_name: string;
  page: number;
  page_size: number;
  total_raw_rows: number;
  total_cleaned_rows: number;
  total_pages: number;
  filter_mode: 'all' | 'modified_only' | 'flagged_only';
  columns: string[];
  column_dtypes: Record<string, string>;
  raw_rows: PreviewRowItem[];
  cleaned_rows: PreviewRowItem[];
}

export interface CriticalMissingAlert {
  column: string;
  missing_count: number;
  sample_row_numbers: number[];
  policy: string;
}

export interface DatasetUploadResponse {
  overview: DatasetOverview;
  schema_classification: SchemaClassificationInfo;
  cleaning_operations: CleaningOperationItem[];
  column_stats: ColumnProfileItem[];
  removed_duplicate_rows: number[];
  duplicate_conflict_ids: string[];
  critical_missing_alerts: CriticalMissingAlert[];
  validation_warnings: string[];
  initial_preview: DatasetPreviewResponse;
}

export interface DatasetSessionSummary {
  session_id: string;
  dataset_name: string;
  cleaned_rows: number;
  cleaned_columns: number;
  detected_schema: string;
  detected_target_column?: string | null;
  target_validation_status: string;
  recommended_learning_mode: string;
  timestamp_column_detected?: string | null;
  created_at: string;
}

export interface DatasetSessionListResponse {
  total: number;
  sessions: DatasetSessionSummary[];
}

// -------------------------------------------------------------
// Supervised Learning Lab (Phase 15 Step 3)
// -------------------------------------------------------------
export interface SupervisedModelCatalogItem {
  model_id: string;
  display_name: string;
  family: string;
  supports_class_weight: boolean;
  description: string;
}

export interface SupervisedDatasetOption {
  dataset_ref: string;
  name: string;
  source_type: string;
  rows: number;
  columns: number;
  detected_schema: string;
  detected_target_column?: string | null;
  target_validation_status: string;
  recommended_learning_mode: string;
  timestamp_column?: string | null;
  created_at?: string | null;
  description?: string | null;
}

export interface SupervisedCatalogResponse {
  datasets: SupervisedDatasetOption[];
  models: SupervisedModelCatalogItem[];
  sealed_holdout_policy: string;
  disclaimer: string;
}

export interface SupervisedClassDistribution {
  genuine_count: number;
  fraud_count: number;
  total_labelled: number;
  fraud_prevalence_pct: number;
  imbalance_ratio?: string | null;
}

export interface SupervisedColumnInfo {
  column_name: string;
  role: 'target' | 'quarantined_leakage' | 'identifier' | 'temporal_source' | 'ml_input';
  dtype_kind: 'numeric' | 'categorical';
  missing_count: number;
  unique_count: number;
  rationale: string;
}

export interface SupervisedQuarantinedColumn {
  column_name: string;
  role?: string | null;
  reason: string;
}

export interface SupervisedDatasetInspectResponse {
  dataset_ref: string;
  dataset_name: string;
  source_type: string;
  total_rows: number;
  total_columns: number;
  timestamp_column?: string | null;
  chronological_split_available: boolean;
  candidate_target_columns: string[];
  valid_binary_targets: string[];
  selected_target_column?: string | null;
  target_is_valid: boolean;
  target_validation_message: string;
  class_distribution: SupervisedClassDistribution;
  allowed_feature_columns: string[];
  quarantined_columns: SupervisedQuarantinedColumn[];
  columns: SupervisedColumnInfo[];
  sealed_holdouts_excluded_note: string;
}

export interface SupervisedTrainRequest {
  dataset_ref: string;
  target_column: string;
  model_ids: string[];
  selected_features?: string[];
  split_strategy: 'chronological' | 'stratified_random';
  train_ratio: number;
  max_rows?: number | null;
  scaler_type: 'robust' | 'standard';
  imbalance_strategy: 'balanced_weights' | 'none';
  decision_threshold: number;
  random_seed: number;
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface FeatureImportanceItem {
  feature_name: string;
  importance: number;
  normalized_pct: number;
}

export interface ConfusionMatrixCounts {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface SupervisedModelMetrics {
  pr_auc: number;
  roc_auc: number;
  f1_score: number;
  precision: number;
  recall: number;
  accuracy: number;
  specificity: number;
  best_f1_threshold: number;
  best_f1_score: number;
}

export interface SupervisedModelResult {
  model_id: string;
  display_name: string;
  family: string;
  training_time_sec: number;
  metrics: SupervisedModelMetrics;
  confusion_matrix: ConfusionMatrixCounts;
  roc_curve: CurvePoint[];
  pr_curve: CurvePoint[];
  top_features: FeatureImportanceItem[];
  plain_english_summary: string;
  artifact_path: string;
  experimental_model: boolean;
  production_registered: boolean;
}

export interface SupervisedRunResult {
  run_id: string;
  status: string;
  progress_pct: number;
  current_stage: string;
  completed_models: string[];
  dataset_ref: string;
  dataset_name: string;
  source_type: string;
  target_column: string;
  rows_loaded: number;
  rows_used: number;
  train_rows: number;
  test_rows: number;
  train_class_counts: { genuine: number; fraud: number };
  test_class_counts: { genuine: number; fraud: number };
  split_strategy: string;
  split_note: string;
  preprocessor_fit_scope: string;
  scaler_type: string;
  imbalance_strategy: string;
  decision_threshold: number;
  random_seed: number;
  selected_raw_features: string[];
  derived_causal_features: string[];
  quarantined_columns: SupervisedQuarantinedColumn[];
  best_model_id: string;
  best_model_name: string;
  comparison_narrative: string;
  models: SupervisedModelResult[];
  experimental_only: boolean;
  production_registered: boolean;
  disclaimer: string;
}

export interface SupervisedRunStatusResponse {
  run_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_pct: number;
  current_stage: string;
  completed_models: string[];
  created_at: string;
  error_message?: string | null;
  result?: SupervisedRunResult | null;
}

export interface SupervisedRunSummaryItem {
  run_id: string;
  dataset_name: string;
  target_column: string;
  split_strategy: string;
  train_rows: number;
  test_rows: number;
  best_model_name: string;
  best_pr_auc: number;
  model_count: number;
  created_at: string;
}

export interface SupervisedRunListResponse {
  total: number;
  runs: SupervisedRunSummaryItem[];
}

// -------------------------------------------------------------
// Unsupervised Learning Lab (Phase 15 Step 4)
// -------------------------------------------------------------
export interface UnsupervisedAlgorithmItem {
  algo_id: string;
  display_name: string;
  family: string;
  description: string;
  default_params: Record<string, any>;
}

export interface SkippedAlgorithmNote {
  algo_id: string;
  display_name: string;
  reason: string;
}

export interface UnsupervisedDatasetOption {
  dataset_ref: string;
  name: string;
  source_type: string;
  rows: number;
  columns: number;
  detected_schema: string;
  has_binary_label: boolean;
  detected_label_column?: string | null;
  recommended_learning_mode: string;
  created_at?: string | null;
  description?: string | null;
}

export interface UnsupervisedCatalogResponse {
  datasets: UnsupervisedDatasetOption[];
  algorithms: UnsupervisedAlgorithmItem[];
  skipped_algorithms: SkippedAlgorithmNote[];
  sealed_holdout_policy: string;
  disclaimer: string;
}

export interface UnsupervisedColumnInfo {
  column_name: string;
  role: 'quarantined_label' | 'quarantined_leakage' | 'identifier' | 'temporal_source' | 'ml_input';
  dtype_kind: 'numeric' | 'categorical';
  missing_count: number;
  unique_count: number;
  mean_value?: string | null;
  std_value?: string | null;
  rationale: string;
}

export interface UnsupervisedQuarantinedColumn {
  column_name: string;
  role?: string | null;
  reason: string;
}

export interface UnsupervisedDatasetInspectResponse {
  dataset_ref: string;
  dataset_name: string;
  source_type: string;
  total_rows: number;
  total_columns: number;
  total_missing_cells: number;
  has_binary_label: boolean;
  detected_label_column?: string | null;
  allowed_feature_columns: string[];
  quarantined_columns: UnsupervisedQuarantinedColumn[];
  columns: UnsupervisedColumnInfo[];
  label_policy_note: string;
}

export interface UnsupervisedAnalyzeRequest {
  dataset_ref: string;
  algo_id: string;
  selected_features?: string[];
  contamination: number;
  max_rows: number;
  scaler_type: 'robust' | 'standard';
  n_neighbors?: number;
  dbscan_min_samples?: number;
  dbscan_eps?: number | null;
  include_post_hoc_evaluation: boolean;
}

export interface AnomalyDeviationItem {
  feature_name: string;
  observed_value: string | number;
  baseline_reference: string;
  deviation_score: number;
  direction: string;
  reason: string;
}

export interface AnomalyTransactionItem {
  row_number: number;
  transaction_id: string;
  sender_id?: string | null;
  receiver_id?: string | null;
  timestamp?: string | null;
  amount?: number | null;
  anomaly_score: number;
  raw_anomaly_score: number;
  is_anomaly: boolean;
  primary_reason: string;
  explanation_summary: string;
  top_deviations: AnomalyDeviationItem[];
  feature_values: Record<string, any>;
}

export interface ScoreHistogramBin {
  bin_label: string;
  normal_count: number;
  anomaly_count: number;
}

export interface ScatterPointItem {
  pc1: number;
  pc2: number;
  anomaly_score: number;
  is_anomaly: boolean;
  transaction_id: string;
}

export interface PostHocOverlapSummary {
  label_column: string;
  flagged_total: number;
  flagged_true_fraud_overlap: number;
  flagged_genuine_outliers: number;
  fraud_capture_rate_pct: number;
  anomaly_precision_vs_label_pct: number;
  genuine_false_alarm_rate_pct: number;
  note: string;
}

export interface UnsupervisedRunResult {
  run_id: string;
  status: string;
  progress_pct: number;
  current_stage: string;
  dataset_ref: string;
  dataset_name: string;
  source_type: string;
  algo_id: string;
  algo_name: string;
  algo_family: string;
  runtime_sec: number;
  rows_available: number;
  rows_analyzed: number;
  anomaly_count: number;
  normal_count: number;
  anomaly_rate_pct: number;
  mean_anomaly_score: number;
  max_anomaly_score: number;
  contamination: number;
  scaler_type: string;
  params_used: Record<string, any>;
  used_labels_during_fit: boolean;
  selected_features: string[];
  quarantined_columns: UnsupervisedQuarantinedColumn[];
  pca_variance_explained_pct: number[];
  score_histogram: ScoreHistogramBin[];
  scatter_points: ScatterPointItem[];
  transactions: AnomalyTransactionItem[];
  post_hoc_overlap?: PostHocOverlapSummary | null;
  summary_narrative: string;
  export_csv_path: string;
  experimental_only: boolean;
  production_registered: boolean;
  disclaimer: string;
}

export interface UnsupervisedRunStatusResponse {
  run_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress_pct: number;
  current_stage: string;
  created_at: string;
  error_message?: string | null;
  result?: UnsupervisedRunResult | null;
}

export interface UnsupervisedRunSummaryItem {
  run_id: string;
  dataset_name: string;
  algo_id: string;
  algo_name: string;
  rows_analyzed: number;
  anomaly_count: number;
  anomaly_rate_pct: number;
  created_at: string;
}

export interface UnsupervisedRunListResponse {
  total: number;
  runs: UnsupervisedRunSummaryItem[];
}
