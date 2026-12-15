import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  Crosshair,
  ExternalLink,
  Info,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { extractErrorMessage } from '../../services/api';
import { predictionService } from '../../services/predictionService';
import { CATEGORICAL_OPTIONS, TRANSACTION_PRESETS } from '../../data/transactionPresets';
import type {
  ExplanationResponse,
  SinglePredictionResponse,
  TransactionPayload,
} from '../../types/api';
import { Button } from '../common/Button';
import { RiskBadge } from '../common/Badge';
import { EmptyState } from '../common/EmptyState';
import { ErrorBanner } from '../common/ErrorBanner';
import { LoadingSpinner } from '../common/LoadingSpinner';
import { SectionCard } from '../common/SectionCard';
import { useToast } from '../common/ToastProvider';
import { HumanExplanationCard } from '../explain/HumanExplanationCard';

export type ScoringModelId = 'optimized_lightgbm_app' | 'optimized_catboost_combined';

interface TransactionScoringWorkspaceProps {
  mode?: 'standalone' | 'embedded';
  defaultPresetKey?: string;
  onScored?: (
    prediction: SinglePredictionResponse,
    explanation: ExplanationResponse | null,
    payload: TransactionPayload,
    modelId: ScoringModelId
  ) => void | Promise<void>;
  externalError?: string | null;
}

function getVerdictTheme(result: SinglePredictionResponse) {
  if (result.risk_level === 'CRITICAL') {
    return {
      border: 'border-fraud/50',
      bg: 'bg-fraud/10',
      text: 'text-fraud',
      label: 'FRAUD — CRITICAL RISK (p_cal ≥ 0.80 & p_cal ≥ t*)',
    };
  }
  if (result.risk_level === 'HIGH' || result.predicted_class === 1) {
    return {
      border: 'border-fraud/45',
      bg: 'bg-fraud/10',
      text: 'text-[#FF8583]',
      label: 'FRAUD — HIGH RISK (t* ≤ p_cal < 0.80)',
    };
  }
  if (result.risk_level === 'MEDIUM') {
    return {
      border: 'border-amber/50',
      bg: 'bg-amber/10',
      text: 'text-amber',
      label: 'SUSPICIOUS — MEDIUM RISK (0.05 ≤ p_cal < t*, Predicted GENUINE)',
    };
  }
  return {
    border: 'border-teal/45',
    bg: 'bg-teal/10',
    text: 'text-teal',
    label: 'GENUINE — LOW RISK (p_cal < 0.05)',
  };
}

export const TransactionScoringWorkspace: React.FC<TransactionScoringWorkspaceProps> = ({
  mode = 'standalone',
  defaultPresetKey = 'benign_qr',
  onScored,
  externalError,
}) => {
  const navigate = useNavigate();
  const toast = useToast();

  const initialPreset =
    TRANSACTION_PRESETS[defaultPresetKey] || TRANSACTION_PRESETS.benign_qr;

  const [modelId, setModelId] = useState<ScoringModelId>('optimized_lightgbm_app');
  const [formData, setFormData] = useState<TransactionPayload>({
    ...initialPreset.data,
    transaction_id: `TXN_${mode === 'embedded' ? 'CMD' : 'EVAL'}_${Date.now().toString().slice(-6)}`,
  });

  const [expanded, setExpanded] = useState<{
    sender: boolean;
    receiver: boolean;
    device: boolean;
  }>({
    sender: mode === 'standalone',
    receiver: false,
    device: false,
  });

  const [validationError, setValidationError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SinglePredictionResponse | null>(null);
  const [scoredSnapshot, setScoredSnapshot] = useState<{
    amount: number;
    timestamp: string;
  } | null>(null);

  const handleFieldChange = (field: keyof TransactionPayload, value: string | number) => {
    setValidationError(null);
    setFormData((prev) => ({
      ...prev,
      [field]: value,
    }));
  };

  const handleApplyPreset = (presetKey: string) => {
    const preset = TRANSACTION_PRESETS[presetKey];
    if (!preset) return;
    setModelId(preset.recommendedModel);
    setFormData({
      ...preset.data,
      transaction_id: `TXN_${preset.scenarioCode}_${Date.now().toString().slice(-6)}`,
      timestamp: new Date().toISOString(),
    });
    setValidationError(null);
    setError(null);
    setResult(null);
    toast.info(`Loaded scenario preset: ${preset.shortLabel}`);
  };

  const validateForm = (): string | null => {
    if (!Number.isFinite(formData.amount) || formData.amount < 1 || formData.amount > 1000000) {
      return 'Transaction amount must be between ₹1 and ₹1,000,000.';
    }
    if (!Number.isFinite(formData.hour_of_day) || formData.hour_of_day < 0 || formData.hour_of_day > 23) {
      return 'Hour of day must be an integer between 0 and 23.';
    }
    if (
      !Number.isFinite(formData.balance_utilization_ratio) ||
      formData.balance_utilization_ratio < 0 ||
      formData.balance_utilization_ratio > 1
    ) {
      return 'Balance utilization ratio must be between 0.00 and 1.00.';
    }
    if (
      !Number.isFinite(formData.ip_reputation_score) ||
      formData.ip_reputation_score < 0 ||
      formData.ip_reputation_score > 1
    ) {
      return 'IP risk score must be between 0.00 (clean ISP) and 1.00 (high-risk IP).';
    }
    return null;
  };

  const handleScore = async (e: React.FormEvent) => {
    e.preventDefault();
    const clientIssue = validateForm();
    if (clientIssue) {
      setValidationError(clientIssue);
      return;
    }

    try {
      setLoading(true);
      setError(null);
      setValidationError(null);
      const ts = formData.timestamp || new Date().toISOString();
      const payloadToScore: TransactionPayload = {
        ...formData,
        transaction_id:
          formData.transaction_id?.trim() ||
          `TXN_${mode === 'embedded' ? 'CMD' : 'EVAL'}_${Date.now().toString().slice(-6)}`,
        timestamp: ts,
      };

      const pred = await predictionService.predictSingle({
        transaction: payloadToScore,
        model_id: modelId,
      });

      let explanation: ExplanationResponse | null = null;
      if (onScored) {
        try {
          explanation = await predictionService.getExplanation({
            transaction: payloadToScore,
            model_id: modelId,
            top_n: 5,
          });
        } catch {
          explanation = null;
        }
      }

      setResult(pred);
      setScoredSnapshot({ amount: payloadToScore.amount, timestamp: ts });

      if (pred.predicted_class === 1) {
        toast.warning(
          `${pred.transaction_id || 'Transaction'} flagged as ${pred.risk_level} FRAUD (${(pred.calibrated_probability * 100).toFixed(2)}%).`
        );
      } else {
        toast.success(
          `${pred.transaction_id || 'Transaction'} scored GENUINE (${pred.risk_level}, ${(pred.calibrated_probability * 100).toFixed(2)}%).`
        );
      }

      await onScored?.(pred, explanation, payloadToScore, modelId);
    } catch (err: unknown) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const displayError = externalError || error || validationError;

  return (
    <div className="space-y-5">
      {/* Model Selector & Scenario Bar */}
      <SectionCard
        eyebrow="Model & Scenario Configuration"
        title="Select Frozen Inference Engine & Scenario Preset"
        description="Switch between App-Only LightGBM (93 features, t* = 0.1600) and Combined CatBoost (95 features with clearing-house telemetry, t* = 0.9500)."
        actions={
          <div className="flex flex-wrap items-center gap-1.5">
            {Object.values(TRANSACTION_PRESETS).map((preset) => (
              <Button
                key={preset.key}
                size="sm"
                variant={preset.tone === 'red' ? 'danger' : 'outline'}
                onClick={() => handleApplyPreset(preset.key)}
                title={preset.shortLabel}
              >
                {preset.shortLabel}
              </Button>
            ))}
          </div>
        }
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <button
            type="button"
            onClick={() => setModelId('optimized_lightgbm_app')}
            aria-pressed={modelId === 'optimized_lightgbm_app'}
            className={`text-left p-3.5 rounded-sm border transition-colors ${
              modelId === 'optimized_lightgbm_app'
                ? 'border-teal bg-teal/12'
                : 'border-border bg-surface-elevated hover:border-teal/50'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-heading text-xs font-semibold text-text-primary flex items-center gap-2">
                <Cpu className="w-4 h-4 text-teal shrink-0" aria-hidden="true" />
                Application-Only LightGBM
              </span>
              <span className="font-mono text-[10px] px-2 py-0.5 rounded-sm bg-teal/20 text-teal border border-teal/35">
                t* = 0.1600
              </span>
            </div>
            <p className="mt-1 text-[11px] text-text-secondary">
              93 engineered features using pre-clearing application telemetry. Ideal for instant real-time initiation checks.
            </p>
          </button>

          <button
            type="button"
            onClick={() => setModelId('optimized_catboost_combined')}
            aria-pressed={modelId === 'optimized_catboost_combined'}
            className={`text-left p-3.5 rounded-sm border transition-colors ${
              modelId === 'optimized_catboost_combined'
                ? 'border-cyan bg-cyan/12'
                : 'border-border bg-surface-elevated hover:border-cyan/50'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="font-heading text-xs font-semibold text-text-primary flex items-center gap-2">
                <Cpu className="w-4 h-4 text-cyan shrink-0" aria-hidden="true" />
                Combined CatBoost
              </span>
              <span className="font-mono text-[10px] px-2 py-0.5 rounded-sm bg-cyan/20 text-cyan border border-cyan/35">
                t* = 0.9500
              </span>
            </div>
            <p className="mt-1 text-[11px] text-text-secondary">
              95 features incorporating NPCI-style clearing-house receiver fan-in and inflow/outflow ratio signals.
            </p>
          </button>
        </div>
      </SectionCard>

      {displayError && (
        <ErrorBanner
          message={displayError}
          onDismiss={() => {
            setError(null);
            setValidationError(null);
          }}
        />
      )}

      {/* Main Split: Form (7 cols) + Verdict & Explanation (5 cols) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <form onSubmit={handleScore} className="lg:col-span-7 space-y-4">
          {/* Group 1: Core Transaction & Entity Tracking */}
          <SectionCard
            eyebrow="Group 01 // Always Required"
            title="Core Transaction & Entity Tracking"
            description="Primary payment details, entity VPAs, channel metadata, and temporal context."
          >
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5 text-xs">
              <div>
                <label
                  htmlFor="score-txn-id"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Transaction ID
                </label>
                <input
                  id="score-txn-id"
                  type="text"
                  value={formData.transaction_id || ''}
                  onChange={(e) => handleFieldChange('transaction_id', e.target.value)}
                  className="aml-input font-mono"
                />
                <p className="mt-1 text-[10px] text-text-muted">Auto-generated if left blank.</p>
              </div>

              <div>
                <label
                  htmlFor="score-sender-id"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Sender ID / VPA
                </label>
                <input
                  id="score-sender-id"
                  type="text"
                  value={formData.sender_id || ''}
                  onChange={(e) => handleFieldChange('sender_id', e.target.value)}
                  className="aml-input font-mono"
                />
                <p className="mt-1 text-[10px] text-text-muted">Payer account handle for graph links.</p>
              </div>

              <div>
                <label
                  htmlFor="score-receiver-id"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Receiver ID / VPA
                </label>
                <input
                  id="score-receiver-id"
                  type="text"
                  value={formData.receiver_id || ''}
                  onChange={(e) => handleFieldChange('receiver_id', e.target.value)}
                  className="aml-input font-mono"
                />
                <p className="mt-1 text-[10px] text-text-muted">Beneficiary UPI handle or merchant VPA.</p>
              </div>

              <div>
                <label
                  htmlFor="score-amount"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Amount (INR ₹)
                </label>
                <input
                  id="score-amount"
                  type="number"
                  step="0.01"
                  min="1"
                  max="1000000"
                  required
                  value={formData.amount}
                  onChange={(e) => handleFieldChange('amount', parseFloat(e.target.value) || 0)}
                  className="aml-input font-mono"
                />
                <p className="mt-1 text-[10px] text-text-muted">Valid range: ₹1 to ₹1,000,000.</p>
              </div>

              <div>
                <label
                  htmlFor="score-channel"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Channel
                </label>
                <select
                  id="score-channel"
                  value={formData.channel}
                  onChange={(e) => handleFieldChange('channel', e.target.value)}
                  className="aml-input font-mono"
                >
                  {CATEGORICAL_OPTIONS.channel.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[10px] text-text-muted">Initiation flow (QR, App, Intent).</p>
              </div>

              <div>
                <label
                  htmlFor="score-type"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Transaction Type
                </label>
                <select
                  id="score-type"
                  value={formData.transaction_type}
                  onChange={(e) => handleFieldChange('transaction_type', e.target.value)}
                  className="aml-input font-mono"
                >
                  {CATEGORICAL_OPTIONS.transaction_type.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[10px] text-text-muted">Push payment vs collect request.</p>
              </div>

              <div>
                <label
                  htmlFor="score-hour"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Hour of Day (0–23)
                </label>
                <input
                  id="score-hour"
                  type="number"
                  min="0"
                  max="23"
                  value={formData.hour_of_day}
                  onChange={(e) => {
                    const h = Math.max(0, Math.min(23, parseInt(e.target.value, 10) || 0));
                    setValidationError(null);
                    setFormData((prev) => ({
                      ...prev,
                      hour_of_day: h,
                      is_nocturnal_transaction: h >= 23 || h <= 5 ? 1 : 0,
                    }));
                  }}
                  className="aml-input font-mono"
                />
                <p className="mt-1 text-[10px] text-text-muted">
                  Hours 23–5 automatically set nocturnal risk marker.
                </p>
              </div>

              <div>
                <label
                  htmlFor="score-merchant-cat"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Merchant Category
                </label>
                <select
                  id="score-merchant-cat"
                  value={formData.merchant_category}
                  onChange={(e) => handleFieldChange('merchant_category', e.target.value)}
                  className="aml-input font-mono"
                >
                  {CATEGORICAL_OPTIONS.merchant_category.map((mc) => (
                    <option key={mc} value={mc}>
                      {mc}
                    </option>
                  ))}
                </select>
                <p className="mt-1 text-[10px] text-text-muted">P2P transfer or merchant sector.</p>
              </div>

              <div>
                <label
                  htmlFor="score-interbank"
                  className="block text-[10px] font-mono uppercase text-text-secondary mb-1"
                >
                  Interbank Switch
                </label>
                <select
                  id="score-interbank"
                  value={formData.is_interbank}
                  onChange={(e) => handleFieldChange('is_interbank', parseInt(e.target.value, 10))}
                  className="aml-input font-mono"
                >
                  <option value={1}>1 (Interbank)</option>
                  <option value={0}>0 (Intra-bank)</option>
                </select>
                <p className="mt-1 text-[10px] text-text-muted">Cross-bank clearing indicator.</p>
              </div>
            </div>
          </SectionCard>

          {/* Group 2: Collapsible Sender Behavior */}
          <div className="aml-panel overflow-hidden">
            <button
              type="button"
              aria-expanded={expanded.sender}
              onClick={() => setExpanded((s) => ({ ...s, sender: !s.sender }))}
              className="w-full min-h-[44px] px-5 py-3 flex items-center justify-between font-mono text-xs font-semibold text-teal uppercase tracking-wider bg-surface-elevated/70 hover:bg-surface-elevated transition-colors"
            >
              <span>Group 02 // Sender Account, Balance &amp; Velocity</span>
              {expanded.sender ? (
                <ChevronUp className="w-4 h-4 shrink-0" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
              )}
            </button>
            {expanded.sender && (
              <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-3.5 text-xs border-t border-border">
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Balance Before (₹)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.sender_balance_before}
                    onChange={(e) =>
                      handleFieldChange('sender_balance_before', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Available funds pre-debit.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Balance Utilization (0–1)
                  </label>
                  <input
                    type="number"
                    step="any"
                    min="0"
                    max="1"
                    value={formData.balance_utilization_ratio}
                    onChange={(e) =>
                      handleFieldChange('balance_utilization_ratio', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Share of balance drained (near 1.0 = sweep).</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Amount / Hist Avg Ratio
                  </label>
                  <input
                    type="number"
                    step="any"
                    min="0"
                    value={formData.amount_to_historical_avg_ratio}
                    onChange={(e) =>
                      handleFieldChange(
                        'amount_to_historical_avg_ratio',
                        parseFloat(e.target.value) || 0
                      )
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Multiplier vs sender historical mean.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Tx Count (Last 10m)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.txn_count_last_10m}
                    onChange={(e) =>
                      handleFieldChange('txn_count_last_10m', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Short-window burst frequency.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Sender Account Age (Days)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.sender_account_age_days}
                    onChange={(e) =>
                      handleFieldChange('sender_account_age_days', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Account tenure in days.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Sender Bank
                  </label>
                  <select
                    value={formData.sender_bank}
                    onChange={(e) => handleFieldChange('sender_bank', e.target.value)}
                    className="aml-input font-mono"
                  >
                    {CATEGORICAL_OPTIONS.sender_bank.map((b) => (
                      <option key={b} value={b}>
                        {b}
                      </option>
                    ))}
                  </select>
                  <p className="mt-1 text-[10px] text-text-muted">Originating PSP bank.</p>
                </div>
              </div>
            )}
          </div>

          {/* Group 3: Collapsible Receiver & Clearing House */}
          <div className="aml-panel overflow-hidden">
            <button
              type="button"
              aria-expanded={expanded.receiver}
              onClick={() => setExpanded((s) => ({ ...s, receiver: !s.receiver }))}
              className="w-full min-h-[44px] px-5 py-3 flex items-center justify-between font-mono text-xs font-semibold text-cyan uppercase tracking-wider bg-surface-elevated/70 hover:bg-surface-elevated transition-colors"
            >
              <span>Group 03 // Receiver &amp; Clearing-House Telemetry (Combined Model)</span>
              {expanded.receiver ? (
                <ChevronUp className="w-4 h-4 shrink-0" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
              )}
            </button>
            {expanded.receiver && (
              <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-3.5 text-xs border-t border-border">
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Receiver Bank
                  </label>
                  <select
                    value={formData.receiver_bank}
                    onChange={(e) => handleFieldChange('receiver_bank', e.target.value)}
                    className="aml-input font-mono"
                  >
                    {CATEGORICAL_OPTIONS.receiver_bank.map((b) => (
                      <option key={b} value={b}>
                        {b}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Distinct Senders (24h)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.receiver_distinct_senders_last_24h ?? 0}
                    onChange={(e) =>
                      handleFieldChange(
                        'receiver_distinct_senders_last_24h',
                        parseFloat(e.target.value) || 0
                      )
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Unique inbound payers (fan-in mule flag).</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Inflow/Outflow Ratio (24h)
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min="0"
                    value={formData.receiver_inflow_to_outflow_ratio_24h ?? 0}
                    onChange={(e) =>
                      handleFieldChange(
                        'receiver_inflow_to_outflow_ratio_24h',
                        parseFloat(e.target.value) || 0
                      )
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Asymmetric funnel accumulation signal.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Receiver Age (Days)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.receiver_age_days}
                    onChange={(e) =>
                      handleFieldChange('receiver_age_days', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    First Interaction
                  </label>
                  <select
                    value={formData.is_first_interaction_with_receiver}
                    onChange={(e) =>
                      handleFieldChange(
                        'is_first_interaction_with_receiver',
                        parseInt(e.target.value, 10)
                      )
                    }
                    className="aml-input font-mono"
                  >
                    <option value={0}>0 (Known Peer)</option>
                    <option value={1}>1 (First-Time Payee)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Receiver Is Merchant
                  </label>
                  <select
                    value={formData.receiver_is_merchant}
                    onChange={(e) =>
                      handleFieldChange('receiver_is_merchant', parseInt(e.target.value, 10))
                    }
                    className="aml-input font-mono"
                  >
                    <option value={0}>0 (P2P Individual)</option>
                    <option value={1}>1 (Verified Merchant)</option>
                  </select>
                </div>
              </div>
            )}
          </div>

          {/* Group 4: Collapsible Device & Location */}
          <div className="aml-panel overflow-hidden">
            <button
              type="button"
              aria-expanded={expanded.device}
              onClick={() => setExpanded((s) => ({ ...s, device: !s.device }))}
              className="w-full min-h-[44px] px-5 py-3 flex items-center justify-between font-mono text-xs font-semibold text-amber uppercase tracking-wider bg-surface-elevated/70 hover:bg-surface-elevated transition-colors"
            >
              <span>Group 04 // Device Trust, Network &amp; Geographic Velocity</span>
              {expanded.device ? (
                <ChevronUp className="w-4 h-4 shrink-0" aria-hidden="true" />
              ) : (
                <ChevronDown className="w-4 h-4 shrink-0" aria-hidden="true" />
              )}
            </button>
            {expanded.device && (
              <div className="p-5 grid grid-cols-1 sm:grid-cols-3 gap-3.5 text-xs border-t border-border">
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    IP Risk Score (0–1)
                  </label>
                  <input
                    type="number"
                    step="any"
                    min="0"
                    max="1"
                    value={formData.ip_reputation_score}
                    onChange={(e) =>
                      handleFieldChange('ip_reputation_score', parseFloat(e.target.value) || 0)
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">0 = trusted ISP, 1 = flagged exit node.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    VPN / Proxy Flag
                  </label>
                  <select
                    value={formData.is_vpn_or_proxy}
                    onChange={(e) =>
                      handleFieldChange('is_vpn_or_proxy', parseInt(e.target.value, 10))
                    }
                    className="aml-input font-mono"
                  >
                    <option value={0}>0 (Clean ISP)</option>
                    <option value={1}>1 (VPN / Proxy)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Rooted / Emulator
                  </label>
                  <select
                    value={formData.is_device_rooted}
                    onChange={(e) => {
                      const v = parseInt(e.target.value, 10);
                      setValidationError(null);
                      setFormData((prev) => ({ ...prev, is_device_rooted: v, is_emulator: v }));
                    }}
                    className="aml-input font-mono"
                  >
                    <option value={0}>0 (Standard Hardware)</option>
                    <option value={1}>1 (Rooted / Emulator)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Geo Distance Home (km)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.geo_distance_from_home_km}
                    onChange={(e) =>
                      handleFieldChange(
                        'geo_distance_from_home_km',
                        parseFloat(e.target.value) || 0
                      )
                    }
                    className="aml-input font-mono"
                  />
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Transit Speed (km/h)
                  </label>
                  <input
                    type="number"
                    min="0"
                    value={formData.speed_from_last_txn_kmh}
                    onChange={(e) =>
                      handleFieldChange(
                        'speed_from_last_txn_kmh',
                        parseFloat(e.target.value) || 0
                      )
                    }
                    className="aml-input font-mono"
                  />
                  <p className="mt-1 text-[10px] text-text-muted">Implied travel velocity since last txn.</p>
                </div>
                <div>
                  <label className="block text-[10px] font-mono uppercase text-text-secondary mb-1">
                    Sender State
                  </label>
                  <select
                    value={formData.sender_state}
                    onChange={(e) => handleFieldChange('sender_state', e.target.value)}
                    className="aml-input font-mono"
                  >
                    {CATEGORICAL_OPTIONS.sender_state.map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
          </div>

          <div className="aml-panel p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <span className="font-mono text-[11px] text-text-secondary">
              Frozen 47-feature raw input schema • Persists verdict &amp; alerts to PostgreSQL 18
            </span>
            <Button
              type="submit"
              variant="primary"
              size="md"
              loading={loading}
              loadingText="Scoring & Explaining..."
              leftIcon={<Crosshair className="w-4 h-4" aria-hidden="true" />}
            >
              Score Transaction &amp; Persist
            </Button>
          </div>
        </form>

        {/* Right Column: Prediction Verdict + Plain-English SHAP + Classification Guide */}
        <div className="lg:col-span-5 space-y-4">
          <SectionCard
            eyebrow="Diagnostic Verdict"
            title="Prediction Result Panel"
            actions={result ? <RiskBadge level={result.risk_level} /> : undefined}
          >
            {loading ? (
              <div className="py-12 flex justify-center">
                <LoadingSpinner message="Executing Platt-calibrated inference..." />
              </div>
            ) : result ? (
              (() => {
                const theme = getVerdictTheme(result);
                return (
                  <div className="space-y-4">
                    <div
                      className={`p-5 rounded-sm border text-center ${theme.border} ${theme.bg} ${theme.text}`}
                    >
                      <span className="font-mono text-[10px] uppercase tracking-widest block mb-1">
                        Calibrated Fraud Probability
                      </span>
                      <div className="text-4xl font-bold font-mono tracking-tight tabular-nums">
                        {(result.calibrated_probability * 100).toFixed(2)}%
                      </div>
                      <div className="mt-2 text-[11px] font-mono font-semibold">{theme.label}</div>
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Transaction ID
                        </span>
                        <span className="text-text-primary font-semibold text-[11px] truncate block mt-0.5">
                          {result.transaction_id}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Evaluated Amount
                        </span>
                        <span className="text-text-primary font-semibold text-[11px] block mt-0.5 tabular-nums">
                          ₹{(scoredSnapshot?.amount ?? formData.amount).toLocaleString()}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Model Checkpoint
                        </span>
                        <span className="text-text-primary font-semibold text-[11px] truncate block mt-0.5">
                          {result.model_name}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Operating Threshold (t*)
                        </span>
                        <span className="text-text-primary font-semibold text-[11px] block mt-0.5 tabular-nums">
                          {result.operating_threshold.toFixed(4)}
                        </span>
                      </div>
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Raw Margin Score f(x)
                        </span>
                        <span className="text-text-primary font-semibold text-[11px] block mt-0.5 tabular-nums">
                          {result.raw_margin_score.toFixed(4)} log-odds
                        </span>
                      </div>
                      <div className="p-2.5 rounded-sm bg-surface-elevated border border-border">
                        <span className="text-text-secondary text-[9px] uppercase block">
                          Binary Verdict
                        </span>
                        <span className={`font-bold text-[11px] block mt-0.5 ${theme.text}`}>
                          {result.predicted_label} (Class {result.predicted_class})
                        </span>
                      </div>
                    </div>

                    <div className="text-[11px] font-mono text-text-secondary flex items-center justify-between pt-2 border-t border-border-subtle">
                      <span>
                        {scoredSnapshot
                          ? new Date(scoredSnapshot.timestamp).toLocaleTimeString()
                          : ''}
                      </span>
                      <span className="tabular-nums">{result.inference_time_ms.toFixed(2)} ms</span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <Button
                        variant="secondary"
                        size="sm"
                        leftIcon={<Sparkles className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
                        onClick={() =>
                          navigate('/explain', { state: { transaction: formData, model: modelId } })
                        }
                      >
                        Full Explainability
                      </Button>
                      {result.transaction_id && (
                        <Button
                          variant="outline"
                          size="sm"
                          leftIcon={<ExternalLink className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
                          onClick={() =>
                            navigate(
                              `/investigations/${encodeURIComponent(result.transaction_id!)}`,
                              { state: { payload: formData, model: modelId } }
                            )
                          }
                        >
                          Investigate Case
                        </Button>
                      )}
                    </div>
                  </div>
                );
              })()
            ) : (
              <EmptyState
                title="Ready for Live Scoring"
                message="Select a preset or edit transaction telemetry, then click 'Score Transaction & Persist' to view calibrated risk and SHAP explanations."
              />
            )}
          </SectionCard>

          {!loading &&
            result &&
            (result.explanation_summary ||
              (result.top_risk_reasons && result.top_risk_reasons.length > 0)) && (
              <HumanExplanationCard
                transactionId={result.transaction_id}
                verdict={result.predicted_label}
                probability={result.calibrated_probability}
                riskLevel={result.risk_level}
                summary={result.explanation_summary}
                riskReasons={result.top_risk_reasons}
                mitigatingReasons={result.top_mitigating_reasons}
                recommendedActions={result.recommended_actions}
                evidenceDistinction={result.evidence_distinction}
                snapshotSource="live_inference"
                compact
              />
            )}

          {/* Classification & SHAP Separation Guide */}
          <SectionCard
            eyebrow="Decision Policy & Interpretability"
            title="Classification Rules & SHAP Margin Separation"
          >
            <div className="space-y-3 text-[11px] text-text-secondary leading-relaxed">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 font-mono">
                <div className="p-2.5 rounded-sm bg-teal/10 border border-teal/30">
                  <span className="font-semibold text-teal block">GENUINE (LOW RISK)</span>
                  <span className="text-[10px]">p_cal &lt; 5.0% — Normal baseline behavior.</span>
                </div>
                <div className="p-2.5 rounded-sm bg-amber/10 border border-amber/30">
                  <span className="font-semibold text-amber block">SUSPICIOUS (MEDIUM RISK)</span>
                  <span className="text-[10px]">
                    5.0% ≤ p_cal &lt; t* — Elevated watch; stays GENUINE.
                  </span>
                </div>
                <div className="p-2.5 rounded-sm bg-fraud/10 border border-fraud/30">
                  <span className="font-semibold text-[#FF8583] block">HIGH RISK (FRAUD)</span>
                  <span className="text-[10px]">
                    t* ≤ p_cal &lt; 80.0% — Threshold exceeded; alert flagged.
                  </span>
                </div>
                <div className="p-2.5 rounded-sm bg-fraud/15 border border-fraud/45">
                  <span className="font-semibold text-fraud block">FRAUD (CRITICAL)</span>
                  <span className="text-[10px]">
                    p_cal ≥ 80.0% (and ≥ t*) — Severe multi-signal attack.
                  </span>
                </div>
              </div>

              <div className="p-2.5 rounded-sm bg-surface-elevated border border-border flex items-start gap-2">
                <Info className="w-4 h-4 text-cyan shrink-0 mt-0.5" aria-hidden="true" />
                <span>
                  <strong className="text-text-primary">Probability vs. SHAP:</strong> Calibrated probabilities (%) measure final transaction fraud likelihood after Platt scaling, whereas SHAP attributions (φ) represent raw log-odds margin contributions (<code className="font-mono text-text-primary">f(x) = φ₀ + ∑φⱼ</code>) and are never equivalent to percentage points.
                </span>
              </div>

              {mode === 'standalone' && (
                <div className="flex items-center gap-1.5 text-[10px] font-mono text-text-muted">
                  <ShieldAlert className="w-3.5 h-3.5 text-teal shrink-0" aria-hidden="true" />
                  <span>Frozen thresholds: LightGBM t* = 0.1600 • CatBoost t* = 0.9500</span>
                </div>
              )}
            </div>
          </SectionCard>
        </div>
      </div>
    </div>
  );
};
