import React, { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  CreditCard,
  Lock,
  Network,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Users,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

import type {
  AlertResponseItem,
  AlertStatusUpdate,
  ExplanationResponse,
  FeatureAttribution,
  PredictionResponseItem,
  TransactionDetailResponse,
  TransactionResponseItem,
} from '../../types/api';
import { buildLiveNetworkGraph, type GraphNode } from '../../utils/networkGraphBuilder';
import { AlertStatusBadge, Badge, RiskBadge } from '../common/Badge';
import { Button } from '../common/Button';
import { ConfirmDialog } from '../common/ConfirmDialog';
import { DataTable, type DataTableColumn } from '../common/DataTable';
import { EmptyState } from '../common/EmptyState';
import { SectionCard } from '../common/SectionCard';
import { SkeletonCard } from '../common/Skeleton';
import { HumanExplanationCard } from '../explain/HumanExplanationCard';
import { TransactionNetworkContainer } from '../network/TransactionNetworkContainer';
import { AnalystRecommendations } from './AnalystRecommendations';

export interface IncidentDossierProps {
  detail: TransactionDetailResponse;
  recentTxns: TransactionResponseItem[];
  allPredictions: PredictionResponseItem[];
  explanation: ExplanationResponse | null;
  shapLoading: boolean;
  shapModel: 'optimized_lightgbm_app' | 'optimized_catboost_combined';
  shapUsingForwardedPayload: boolean;
  shapUnavailableReason: string | null;
  onModelSwitch: (model: 'optimized_lightgbm_app' | 'optimized_catboost_combined') => void;
  onSelectRelatedTransaction: (transactionId: string) => void;
  onTransitionAlert: (
    alertId: number,
    newStatus: AlertStatusUpdate['alert_status'],
    notes: string
  ) => Promise<void>;
  updatingAlertId: number | null;
  isViewer: boolean;
}

interface TimelineEvent {
  id: string;
  timestamp: string;
  title: string;
  detail: string;
  kind: 'TRANSACTION' | 'PREDICTION' | 'ALERT_OPENED' | 'ALERT_UPDATED';
  badgeVariant:
    | 'LOW'
    | 'MEDIUM'
    | 'HIGH'
    | 'CRITICAL'
    | 'OPEN'
    | 'UNDER_REVIEW'
    | 'RESOLVED'
    | 'FALSE_POSITIVE'
    | 'default';
  badgeLabel: string;
}

function derivePaymentInstrumentMetadata(txn: TransactionResponseItem) {
  const channel = (txn.transaction_channel || 'APP_PAY').toUpperCase();
  const type = (txn.transaction_type || 'TRANSFER').toUpperCase();
  let railLabel = 'UPI Bank-Account Direct (IMPS Switch)';
  if (channel === 'QR_CODE') railLabel = 'UPI Merchant Dynamic/Static QR (P2M)';
  else if (channel === 'COLLECT_MANDATE' || type === 'COLLECT_REQUEST') {
    railLabel = 'UPI Collect Request / AutoPay Mandate Rail';
  } else if (channel === 'INTENT') {
    railLabel = 'UPI Deep-Link App Intent';
  }

  return {
    railLabel,
    senderVpaMasked: txn.sender_id
      ? `${txn.sender_id.toLowerCase()}@${(txn.sender_bank || 'upi').toLowerCase()}`
      : 'Not supplied in record',
    receiverVpaMasked: txn.receiver_id
      ? `${txn.receiver_id.toLowerCase()}@${(txn.receiver_bank || 'upi').toLowerCase()}`
      : 'Not supplied in record',
    interbank: Boolean(txn.sender_bank && txn.receiver_bank && txn.sender_bank !== txn.receiver_bank),
  };
}

export const IncidentDossier: React.FC<IncidentDossierProps> = ({
  detail,
  recentTxns,
  allPredictions,
  explanation,
  shapLoading,
  shapModel,
  shapUsingForwardedPayload,
  shapUnavailableReason,
  onModelSwitch,
  onSelectRelatedTransaction,
  onTransitionAlert,
  updatingAlertId,
  isViewer,
}) => {
  const navigate = useNavigate();
  const [showTechnicalDetails, setShowTechnicalDetails] = useState<boolean>(false);
  const [notesByAlert, setNotesByAlert] = useState<Record<number, string>>({});
  const [pendingConfirm, setPendingConfirm] = useState<{
    alert: AlertResponseItem;
    nextStatus: AlertStatusUpdate['alert_status'];
    notes: string;
  } | null>(null);

  const txn = detail.transaction;
  const primaryPred = detail.predictions[0] || null;
  const rail = useMemo(() => derivePaymentInstrumentMetadata(txn), [txn]);

  // Related PostgreSQL transactions sharing sender_id, receiver_id, or bank corridor
  const relatedTransactions = useMemo(() => {
    return recentTxns.filter((item) => {
      if (item.transaction_id === txn.transaction_id) return true;
      if (txn.sender_id && (item.sender_id === txn.sender_id || item.receiver_id === txn.sender_id)) {
        return true;
      }
      if (
        txn.receiver_id &&
        (item.receiver_id === txn.receiver_id || item.sender_id === txn.receiver_id)
      ) {
        return true;
      }
      if (
        !txn.sender_id &&
        !txn.receiver_id &&
        txn.sender_bank &&
        txn.receiver_bank &&
        item.sender_bank === txn.sender_bank &&
        item.receiver_bank === txn.receiver_bank
      ) {
        return true;
      }
      return false;
    });
  }, [txn, recentTxns]);

  const relatedGraph = useMemo(
    () => buildLiveNetworkGraph(relatedTransactions, allPredictions),
    [relatedTransactions, allPredictions]
  );

  const entityRoles = useMemo(() => {
    const senderNode: GraphNode | undefined = relatedGraph.nodes.find(
      (n) => n.role === 'SENDER' || (txn.sender_id && n.id === txn.sender_id)
    );
    const merchantNodes: GraphNode[] = relatedGraph.nodes.filter((n) => n.role === 'MERCHANT');
    const receiverNode: GraphNode | undefined = relatedGraph.nodes.find(
      (n) =>
        (txn.receiver_id && n.id === txn.receiver_id) ||
        n.role === 'RECEIVER' ||
        n.role === 'MERCHANT'
    );
    return { senderNode, receiverNode, merchantNodes };
  }, [relatedGraph.nodes, txn.sender_id, txn.receiver_id]);

  const connectedOtherTransactions = useMemo(
    () => relatedTransactions.filter((t) => t.transaction_id !== txn.transaction_id),
    [relatedTransactions, txn.transaction_id]
  );

  const predByTxnId = useMemo(() => {
    const map = new Map<string, PredictionResponseItem>();
    allPredictions.forEach((p) => {
      if (!map.has(p.transaction_id)) map.set(p.transaction_id, p);
    });
    return map;
  }, [allPredictions]);

  // Authentic Chronological Investigation Timeline from PostgreSQL records
  const timelineEvents = useMemo<TimelineEvent[]>(() => {
    const events: TimelineEvent[] = [];

    if (txn.transaction_timestamp || txn.created_at) {
      const ts = txn.transaction_timestamp || txn.created_at;
      events.push({
        id: `txn-${txn.id}`,
        timestamp: ts,
        title: 'Transaction Recorded in Ledger',
        detail: `₹${txn.transaction_amount.toLocaleString(undefined, {
          minimumFractionDigits: 2,
        })} via ${txn.transaction_channel || 'UPI'} (${txn.sender_id || 'Unknown Sender'} → ${
          txn.receiver_id || 'Unknown Receiver'
        }) · Status: ${txn.transaction_status}.`,
        kind: 'TRANSACTION',
        badgeVariant: 'default',
        badgeLabel: txn.transaction_status,
      });
    }

    detail.predictions.forEach((p) => {
      events.push({
        id: `pred-${p.id}`,
        timestamp: p.prediction_timestamp,
        title: `ML Risk Evaluation (${p.model_name})`,
        detail: `Calibrated probability ${(p.calibrated_probability * 100).toFixed(
          2
        )}% vs. threshold t* = ${p.decision_threshold.toFixed(4)} (${
          p.predicted_class === 1 ? 'Flagged Fraud' : 'Below Threshold'
        }).`,
        kind: 'PREDICTION',
        badgeVariant:
          p.risk_level === 'CRITICAL' || p.risk_level === 'HIGH' || p.risk_level === 'MEDIUM'
            ? (p.risk_level as 'CRITICAL' | 'HIGH' | 'MEDIUM')
            : 'LOW',
        badgeLabel: p.risk_level,
      });
    });

    detail.alerts.forEach((a) => {
      events.push({
        id: `alert-open-${a.id}`,
        timestamp: a.created_at,
        title: `Fraud Alert #${a.id} Triggered`,
        detail: a.alert_description,
        kind: 'ALERT_OPENED',
        badgeVariant: a.alert_level === 'CRITICAL' ? 'CRITICAL' : 'HIGH',
        badgeLabel: a.alert_level,
      });

      const createdMs = new Date(a.created_at).getTime();
      const updatedMs = new Date(a.updated_at).getTime();
      if (a.alert_status !== 'OPEN' || Math.abs(updatedMs - createdMs) > 1000) {
        events.push({
          id: `alert-upd-${a.id}`,
          timestamp: a.updated_at,
          title: `Alert #${a.id} Investigation Status: ${a.alert_status.replace(/_/g, ' ')}`,
          detail: `Case workflow transitioned to ${a.alert_status.replace(/_/g, ' ')}.`,
          kind: 'ALERT_UPDATED',
          badgeVariant: a.alert_status,
          badgeLabel: a.alert_status,
        });
      }
    });

    return events.sort(
      (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
    );
  }, [txn, detail.predictions, detail.alerts]);

  const shapChartData = useMemo(() => {
    if (!explanation) return [];
    return [
      ...explanation.top_positive_risk_contributors.map((f) => ({
        name: f.feature_name.length > 22 ? `${f.feature_name.slice(0, 20)}…` : f.feature_name,
        fullName: f.feature_name,
        value: f.raw_value ?? f.feature_value,
        shap: f.shap_attribution,
        color: '#EF5350',
        type: 'Risk Escalation (+φ log-odds)',
      })),
      ...explanation.top_negative_risk_contributors.map((f) => ({
        name: f.feature_name.length > 22 ? `${f.feature_name.slice(0, 20)}…` : f.feature_name,
        fullName: f.feature_name,
        value: f.raw_value ?? f.feature_value,
        shap: f.shap_attribution,
        color: '#00BFA5',
        type: 'Trust Anchor (-φ log-odds)',
      })),
    ].sort((a, b) => b.shap - a.shap);
  }, [explanation]);

  const positiveCols: DataTableColumn<FeatureAttribution>[] = [
    {
      key: 'feature_name',
      header: 'Feature',
      render: (f) => <span className="font-mono text-text-primary">{f.feature_name}</span>,
    },
    {
      key: 'observed',
      header: 'Observed Value',
      render: (f) => {
        const val = f.raw_value ?? f.feature_value;
        return (
          <span className="font-mono text-text-secondary">
            {typeof val === 'number' ? val.toLocaleString() : String(val)}
          </span>
        );
      },
    },
    {
      key: 'shap',
      header: 'SHAP φ (Log-Odds)',
      align: 'right',
      render: (f) => (
        <span className="font-mono font-semibold text-fraud">
          +{f.shap_attribution.toFixed(4)}
        </span>
      ),
    },
  ];

  const negativeCols: DataTableColumn<FeatureAttribution>[] = [
    {
      key: 'feature_name',
      header: 'Feature',
      render: (f) => <span className="font-mono text-text-primary">{f.feature_name}</span>,
    },
    {
      key: 'observed',
      header: 'Observed Value',
      render: (f) => {
        const val = f.raw_value ?? f.feature_value;
        return (
          <span className="font-mono text-text-secondary">
            {typeof val === 'number' ? val.toLocaleString() : String(val)}
          </span>
        );
      },
    },
    {
      key: 'shap',
      header: 'SHAP φ (Log-Odds)',
      align: 'right',
      render: (f) => (
        <span className="font-mono font-semibold text-teal">{f.shap_attribution.toFixed(4)}</span>
      ),
    },
  ];

  const connectedCols: DataTableColumn<TransactionResponseItem>[] = [
    {
      key: 'transaction_id',
      header: 'Transaction ID',
      render: (row) => (
        <span className="font-mono font-semibold text-cyan">{row.transaction_id}</span>
      ),
    },
    {
      key: 'corridor',
      header: 'Sender → Receiver',
      render: (row) => (
        <span className="font-mono text-xs text-text-secondary">
          {row.sender_id || '—'} → {row.receiver_id || '—'}
        </span>
      ),
    },
    {
      key: 'amount',
      header: 'Amount (INR)',
      align: 'right',
      render: (row) => (
        <span className="font-mono text-text-primary">
          ₹{row.transaction_amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </span>
      ),
    },
    {
      key: 'risk',
      header: 'Risk',
      render: (row) => {
        const p = predByTxnId.get(row.transaction_id);
        return p ? <RiskBadge level={p.risk_level} /> : <Badge variant="default" label="Unscored" />;
      },
    },
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (row) => (
        <span className="font-mono text-[11px] text-text-secondary">
          {new Date(row.transaction_timestamp).toLocaleString()}
        </span>
      ),
    },
  ];

  const triggerAlertStatusAction = (
    alert: AlertResponseItem,
    nextStatus: AlertStatusUpdate['alert_status']
  ) => {
    const notes =
      (notesByAlert[alert.id] ?? '').trim() ||
      `Updated from Incident Dossier to ${nextStatus.replace(/_/g, ' ')}.`;

    if (nextStatus === 'RESOLVED' || nextStatus === 'FALSE_POSITIVE') {
      setPendingConfirm({ alert, nextStatus, notes });
      return;
    }

    void onTransitionAlert(alert.id, nextStatus, notes);
  };

  return (
    <div className="space-y-5">
      {/* Dossier Summary Header */}
      <div className="aml-panel p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-l-4 border-l-teal">
        <div className="space-y-1.5 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-[10px] uppercase tracking-widest text-teal">
              Incident Dossier // Case File
            </span>
            {primaryPred && <RiskBadge level={primaryPred.risk_level} />}
            {detail.alerts[0] && <AlertStatusBadge status={detail.alerts[0].alert_status} />}
          </div>
          <h2 className="text-lg sm:text-xl font-bold font-mono text-text-primary break-all">
            {txn.transaction_id}
          </h2>
          <p className="text-xs text-text-secondary">
            ₹{txn.transaction_amount.toLocaleString(undefined, { minimumFractionDigits: 2 })} ·{' '}
            {txn.transaction_channel || 'UPI'} · Recorded{' '}
            {new Date(txn.transaction_timestamp).toLocaleString()}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <Button
            variant="outline"
            size="sm"
            leftIcon={<Network className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />}
            onClick={() => navigate('/network')}
          >
            Transaction Network
          </Button>
          {!isViewer && (txn.raw_feature_snapshot || txn.has_feature_snapshot) && (
            <Button
              variant="secondary"
              size="sm"
              leftIcon={<Sparkles className="w-3.5 h-3.5 text-teal" aria-hidden="true" />}
              onClick={() =>
                navigate('/explain', {
                  state: { transactionId: txn.transaction_id, model: shapModel },
                })
              }
            >
              Open in Explainability
            </Button>
          )}
        </div>
      </div>

      {/* Section A & Section B Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* A. Transaction Overview */}
        <SectionCard
          className="lg:col-span-7"
          eyebrow="Section A // Ledger Record"
          title="Transaction Overview"
          description="Verified fields stored in PostgreSQL for this payment."
          actions={<Badge variant="default" label={txn.transaction_status} />}
        >
          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs font-mono">
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">
                  Transaction ID
                </span>
                <span className="text-text-primary font-semibold break-all mt-0.5 block">
                  {txn.transaction_id}
                </span>
              </div>
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">Amount (INR)</span>
                <span className="text-base font-bold text-text-primary mt-0.5 block">
                  ₹{txn.transaction_amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                </span>
              </div>
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">Timestamp</span>
                <span className="text-[11px] text-text-primary mt-0.5 block">
                  {new Date(txn.transaction_timestamp).toLocaleString()}
                </span>
              </div>
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">Sender</span>
                <span className="text-[11px] text-text-primary break-all mt-0.5 block">
                  {txn.sender_id || 'Not supplied'}
                </span>
                {txn.sender_bank && (
                  <span className="text-[10px] text-text-muted block">{txn.sender_bank}</span>
                )}
              </div>
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">Receiver</span>
                <span className="text-[11px] text-text-primary break-all mt-0.5 block">
                  {txn.receiver_id || 'Not supplied'}
                </span>
                {txn.receiver_bank && (
                  <span className="text-[10px] text-text-muted block">{txn.receiver_bank}</span>
                )}
              </div>
              <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                <span className="text-[10px] text-text-secondary uppercase block">
                  Channel &amp; Status
                </span>
                <span className="text-[11px] text-cyan mt-0.5 block">
                  {txn.transaction_channel || 'UPI'} / {txn.transaction_type || 'TRANSFER'}
                </span>
                <span className="text-[10px] text-text-secondary block">
                  {txn.transaction_status}
                </span>
              </div>
            </div>

            <div className="rounded-sm border border-border bg-sidebar p-3.5 space-y-2 text-xs font-mono">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-teal flex items-center gap-1.5 font-semibold text-[11px]">
                  <CreditCard className="w-3.5 h-3.5" aria-hidden="true" />
                  Payment Rail Profile
                </span>
                <span className="text-[10px] text-text-secondary flex items-center gap-1">
                  <Lock className="w-3 h-3 text-teal" aria-hidden="true" />
                  Zero PIN/CVV/OTP Stored
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-text-secondary">
                <div>
                  Rail: <span className="text-text-primary">{rail.railLabel}</span>
                </div>
                <div>
                  Switch:{' '}
                  <span className="text-text-primary">
                    {rail.interbank ? 'Interbank NPCI Switch' : 'Intra-bank / Unspecified'}
                  </span>
                </div>
                <div className="truncate">
                  Payer VPA Ref: <span className="text-text-primary">{rail.senderVpaMasked}</span>
                </div>
                <div className="truncate">
                  Payee VPA Ref: <span className="text-text-primary">{rail.receiverVpaMasked}</span>
                </div>
              </div>
            </div>
          </div>
        </SectionCard>

        {/* B. Risk Assessment */}
        <SectionCard
          className="lg:col-span-5"
          eyebrow="Section B // Model Evaluation"
          title="Risk Assessment"
          description="Calibrated fraud probabilities evaluated against deployed thresholds."
          actions={primaryPred ? <RiskBadge level={primaryPred.risk_level} /> : undefined}
        >
          {detail.predictions.length === 0 ? (
            <EmptyState
              title="No ML Evaluation Attached"
              message="This transaction does not have a persisted prediction run yet."
            />
          ) : (
            <div className="space-y-3">
              <div className="space-y-3 max-h-72 overflow-y-auto pr-1">
                {detail.predictions.map((p) => {
                  const isFraud = p.predicted_class === 1;
                  const cardStyle = isFraud
                    ? 'border-fraud/45 bg-fraud/10'
                    : p.risk_level === 'HIGH'
                    ? 'border-amber/45 bg-amber/10'
                    : p.risk_level === 'MEDIUM'
                    ? 'border-amber/35 bg-amber/10'
                    : 'border-teal/40 bg-teal/10';
                  const scoreColor = isFraud
                    ? 'text-fraud'
                    : p.risk_level === 'MEDIUM' || p.risk_level === 'HIGH'
                    ? 'text-amber'
                    : 'text-teal';

                  return (
                    <div
                      key={p.id}
                      className={`rounded-sm border p-3.5 font-mono text-xs space-y-2 ${cardStyle}`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-semibold text-text-primary text-[11px]">
                          {p.model_name}
                        </span>
                        <Badge
                          variant={isFraud ? 'FRAUD' : 'GENUINE'}
                          label={isFraud ? 'Flagged (>= t*)' : 'Below Threshold'}
                        />
                      </div>
                      <div className="flex items-baseline justify-between gap-2">
                        <div>
                          <span className="text-[10px] text-text-secondary block">
                            Fraud Probability (Platt Calibrated)
                          </span>
                          <span className={`text-2xl font-bold ${scoreColor}`}>
                            {(p.calibrated_probability * 100).toFixed(2)}%
                          </span>
                        </div>
                        <div className="text-right">
                          <span className="text-[10px] text-text-secondary block">
                            Operating Threshold
                          </span>
                          <span className="text-xs font-semibold text-amber">
                            t* = {p.decision_threshold.toFixed(4)}
                          </span>
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-1.5 text-[10px] text-text-secondary pt-1.5 border-t border-border/60">
                        <span>
                          Config: <strong className="text-text-primary">{p.model_configuration}</strong>
                        </span>
                        <span>
                          Raw Margin (log-odds):{' '}
                          <strong className="text-text-primary">
                            {p.raw_model_score.toFixed(4)}
                          </strong>
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <p className="text-[11px] text-text-secondary leading-relaxed">
                Probabilities indicate calibrated likelihood from historical patterns and stay strictly separate from SHAP feature attributions (`φ` in log-odds).
              </p>
            </div>
          )}
        </SectionCard>
      </div>

      {/* C. Explainable AI Evidence */}
      <SectionCard
        eyebrow="Section C // Authentic TreeSHAP Audit"
        title="Explainable AI Evidence"
        description="Plain-English investigation summary paired with verifiable TreeSHAP log-odds contributions."
        actions={
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
            <button
              type="button"
              onClick={() => onModelSwitch('optimized_lightgbm_app')}
              className={`px-2.5 py-1.5 rounded-sm border transition ${
                shapModel === 'optimized_lightgbm_app'
                  ? 'bg-teal text-canvas border-teal font-semibold'
                  : 'bg-surface-elevated text-text-secondary border-border hover:text-text-primary'
              }`}
            >
              LightGBM App
            </button>
            <button
              type="button"
              onClick={() => onModelSwitch('optimized_catboost_combined')}
              className={`px-2.5 py-1.5 rounded-sm border transition ${
                shapModel === 'optimized_catboost_combined'
                  ? 'bg-cyan text-canvas border-cyan font-semibold'
                  : 'bg-surface-elevated text-text-secondary border-border hover:text-text-primary'
              }`}
            >
              CatBoost Combined
            </button>
          </div>
        }
      >
        {shapLoading ? (
          <SkeletonCard />
        ) : shapUnavailableReason ? (
          <HumanExplanationCard
            transactionId={txn.transaction_id}
            unavailableMessage={`Authentic Raw Feature Snapshot Unavailable — ${shapUnavailableReason}`}
          />
        ) : explanation ? (
          <div className="space-y-4">
            <HumanExplanationCard
              transactionId={explanation.transaction_id}
              verdict={explanation.predicted_label}
              probability={explanation.calibrated_probability}
              riskLevel={explanation.risk_level}
              summary={explanation.human_summary}
              riskReasons={explanation.human_readable_reasons}
              mitigatingReasons={explanation.mitigating_reasons}
              recommendedActions={explanation.recommended_actions}
              evidenceDistinction={explanation.evidence_distinction}
              snapshotSource={explanation.snapshot_source}
            />

            {/* Technical TreeSHAP Collapsible Drawer */}
            <div className="rounded-sm border border-border bg-sidebar overflow-hidden">
              <button
                type="button"
                aria-expanded={showTechnicalDetails}
                onClick={() => setShowTechnicalDetails((prev) => !prev)}
                className="w-full px-4 py-3 bg-surface-elevated border-b border-border flex items-center justify-between text-left hover:bg-surface-elevated/80 transition"
              >
                <div>
                  <span className="text-xs font-semibold text-text-primary block">
                    Technical Model Explanation (TreeSHAP Log-Odds)
                  </span>
                  <span className="text-[11px] font-mono text-text-secondary">
                    {shapUsingForwardedPayload ? 'Live Request Payload' : 'Persisted Feature Snapshot'}{' '}
                    · f(x) = φ₀ + ∑φᵢ = {explanation.raw_margin_score.toFixed(4)} log-odds
                  </span>
                </div>
                <span className="inline-flex items-center gap-1 font-mono text-[11px] text-teal shrink-0">
                  {showTechnicalDetails ? (
                    <>
                      Hide <ChevronUp className="w-4 h-4" aria-hidden="true" />
                    </>
                  ) : (
                    <>
                      Inspect SHAP <ChevronDown className="w-4 h-4" aria-hidden="true" />
                    </>
                  )}
                </span>
              </button>

              {showTechnicalDetails && (
                <div className="p-4 space-y-5">
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs font-mono">
                    <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                      <span className="text-[10px] text-text-secondary uppercase block">
                        Base Value (φ₀)
                      </span>
                      <span className="text-sm font-bold text-cyan">
                        {explanation.base_value.toFixed(4)} log-odds
                      </span>
                    </div>
                    <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                      <span className="text-[10px] text-text-secondary uppercase block">
                        Raw Margin f(x)
                      </span>
                      <span className="text-sm font-bold text-text-primary">
                        {explanation.raw_margin_score.toFixed(4)} log-odds
                      </span>
                    </div>
                    <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                      <span className="text-[10px] text-text-secondary uppercase block">
                        Calibrated Probability
                      </span>
                      <span className="text-sm font-bold text-teal">
                        {(explanation.calibrated_probability * 100).toFixed(2)}% (P)
                      </span>
                    </div>
                  </div>

                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shapChartData}
                        layout="vertical"
                        margin={{ top: 5, right: 20, left: 130, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" horizontal={false} />
                        <XAxis
                          type="number"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                        />
                        <YAxis
                          type="category"
                          dataKey="name"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                          tick={{ fill: '#EAF0F5' }}
                          width={125}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                          formatter={(val: unknown, _n: unknown, item: { payload?: { value?: unknown; type?: string } }) => [
                            `φ = ${Number(val).toFixed(4)} log-odds (observed: ${item?.payload?.value ?? '—'})`,
                            item?.payload?.type || 'Contribution',
                          ]}
                        />
                        <ReferenceLine x={0} stroke="#8FA3B8" />
                        <Bar dataKey="shap" radius={[0, 2, 2, 0]}>
                          {shapChartData.map((entry, idx) => (
                            <Cell key={idx} fill={entry.color} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div className="space-y-2">
                      <span className="font-mono text-[11px] uppercase text-fraud flex items-center gap-1.5 font-semibold">
                        <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                        Positive Risk Drivers (+φ Log-Odds)
                      </span>
                      <DataTable
                        columns={positiveCols}
                        data={explanation.top_positive_risk_contributors}
                        keyExtractor={(f, idx) => `pos-${f.feature_name}-${idx}`}
                        emptyTitle="No Escalating Features"
                        emptyMessage="No features increased the fraud risk score."
                      />
                    </div>
                    <div className="space-y-2">
                      <span className="font-mono text-[11px] uppercase text-teal flex items-center gap-1.5 font-semibold">
                        <ArrowDownRight className="w-3.5 h-3.5" aria-hidden="true" />
                        Negative Trust Anchors (-φ Log-Odds)
                      </span>
                      <DataTable
                        columns={negativeCols}
                        data={explanation.top_negative_risk_contributors}
                        keyExtractor={(f, idx) => `neg-${f.feature_name}-${idx}`}
                        emptyTitle="No Mitigating Features"
                        emptyMessage="No features reduced the fraud risk score."
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        ) : null}
      </SectionCard>

      {/* Analyst Recommendations */}
      <AnalystRecommendations
        transaction={txn}
        predictions={detail.predictions}
        alerts={detail.alerts}
        explanation={explanation}
        shapUnavailableReason={shapUnavailableReason}
      />

      {/* D. Related Entities & Ego-Network */}
      <SectionCard
        eyebrow="Section D // Counterparty Graph Scope"
        title="Related Entities & Connected Transactions"
        description={`Actual PostgreSQL connections sharing entities or corridors with ${txn.transaction_id}.`}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              leftIcon={<Network className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />}
              onClick={() => navigate('/network')}
            >
              Open Full Network
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => navigate('/dashboard#transaction-network')}
            >
              Dashboard Topology
            </Button>
          </div>
        }
      >
        <div className="space-y-5">
          {/* Sender, Receiver & Merchant Summaries */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
            <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
              <span className="font-mono text-[10px] uppercase text-teal flex items-center gap-1.5">
                <Users className="w-3.5 h-3.5" aria-hidden="true" />
                Related Sender
              </span>
              <p className="font-mono font-semibold text-text-primary break-all">
                {entityRoles.senderNode?.label || txn.sender_id || 'Not supplied in record'}
              </p>
              {entityRoles.senderNode ? (
                <p className="text-[11px] font-mono text-text-secondary">
                  {entityRoles.senderNode.entityClassification.replace(/_/g, ' ')} ·{' '}
                  {entityRoles.senderNode.genuineCount} genuine / {entityRoles.senderNode.fraudCount}{' '}
                  fraud
                </p>
              ) : (
                <p className="text-[11px] text-text-muted">No graph aggregation available.</p>
              )}
            </div>

            <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
              <span className="font-mono text-[10px] uppercase text-cyan flex items-center gap-1.5">
                <Users className="w-3.5 h-3.5" aria-hidden="true" />
                Related Receiver
              </span>
              <p className="font-mono font-semibold text-text-primary break-all">
                {entityRoles.receiverNode?.label || txn.receiver_id || 'Not supplied in record'}
              </p>
              {entityRoles.receiverNode ? (
                <p className="text-[11px] font-mono text-text-secondary">
                  {entityRoles.receiverNode.entityClassification.replace(/_/g, ' ')} ·{' '}
                  {entityRoles.receiverNode.genuineCount} genuine /{' '}
                  {entityRoles.receiverNode.fraudCount} fraud
                </p>
              ) : (
                <p className="text-[11px] text-text-muted">No graph aggregation available.</p>
              )}
            </div>

            <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
              <span className="font-mono text-[10px] uppercase text-amber flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                Related Merchants
              </span>
              {entityRoles.merchantNodes.length === 0 ? (
                <p className="text-[11px] text-text-secondary">
                  No merchant entities observed among connected transactions.
                </p>
              ) : (
                <div className="space-y-1">
                  {entityRoles.merchantNodes.slice(0, 3).map((m) => (
                    <p key={m.id} className="font-mono text-[11px] text-text-primary truncate">
                      {m.label} ({m.entityClassification.replace(/_/g, ' ')})
                    </p>
                  ))}
                </div>
              )}
            </div>
          </div>

          <TransactionNetworkContainer
            transactions={relatedTransactions}
            predictions={allPredictions}
            heightClass="h-[340px]"
          />

          <div className="space-y-2">
            <span className="font-mono text-[11px] uppercase text-text-secondary block">
              Other Connected Transactions ({connectedOtherTransactions.length})
            </span>
            <DataTable
              columns={connectedCols}
              data={connectedOtherTransactions.slice(0, 10)}
              keyExtractor={(row) => row.id}
              onRowClick={(row) => onSelectRelatedTransaction(row.transaction_id)}
              emptyTitle="Isolated Single Transaction"
              emptyMessage="No other persisted transactions in your permitted scope share the sender, receiver, or corridor."
            />
          </div>
        </div>
      </SectionCard>

      {/* E. Investigation Timeline + Alert Triage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <SectionCard
          className="lg:col-span-5"
          eyebrow="Section E // Audit Chronology"
          title="Investigation Timeline"
          description="Authentic event timestamps persisted in PostgreSQL."
        >
          {timelineEvents.length === 0 ? (
            <EmptyState
              title="No Historical Events Available"
              message="No evaluation or alert lifecycle timestamps exist yet for this transaction."
            />
          ) : (
            <ol className="relative border-l border-border ml-2.5 space-y-4 pl-5">
              {timelineEvents.map((ev) => (
                <li key={ev.id} className="relative space-y-1">
                  <span
                    className="absolute -left-[25px] top-1.5 h-2.5 w-2.5 rounded-full bg-teal ring-4 ring-surface"
                    aria-hidden="true"
                  />
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-text-primary">{ev.title}</span>
                    <Badge variant={ev.badgeVariant} label={ev.badgeLabel} />
                  </div>
                  <p className="text-[11px] text-text-secondary leading-relaxed">{ev.detail}</p>
                  <span className="text-[10px] font-mono text-text-muted inline-flex items-center gap-1">
                    <Clock className="w-3 h-3" aria-hidden="true" />
                    {new Date(ev.timestamp).toLocaleString()}
                  </span>
                </li>
              ))}
            </ol>
          )}
        </SectionCard>

        {/* Alert Resolution Controls */}
        <SectionCard
          className="lg:col-span-7"
          eyebrow="Case Disposition // Compliance Workflow"
          title={`Associated Fraud Alerts (${detail.alerts.length})`}
          description="Transition active alerts with documented analyst notes. Final resolutions require confirmation."
          actions={
            isViewer ? <Badge variant="MEDIUM" label="Read-Only Viewer" /> : undefined
          }
        >
          {detail.alerts.length === 0 ? (
            <div className="p-4 rounded-sm bg-surface-elevated border border-border text-xs font-mono text-text-secondary flex items-center justify-between">
              <span className="inline-flex items-center gap-2">
                <ShieldCheck className="w-4 h-4 text-teal" aria-hidden="true" />
                No fraud alerts were triggered for this transaction.
              </span>
              <Badge variant="GENUINE" label="CLEAR" />
            </div>
          ) : (
            <div className="space-y-4">
              {detail.alerts.map((alert) => {
                const isUpdating = updatingAlertId === alert.id;
                const currentNote = notesByAlert[alert.id] ?? '';
                return (
                  <div
                    key={alert.id}
                    className="p-4 rounded-sm bg-surface-elevated border border-border space-y-3"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                        <AlertTriangle className="w-4 h-4 text-amber" aria-hidden="true" />
                        <span className="font-bold text-text-primary">Alert #{alert.id}</span>
                        <RiskBadge level={alert.alert_level} />
                        <AlertStatusBadge status={alert.alert_status} />
                      </div>
                      <span className="font-mono text-[10px] text-text-secondary inline-flex items-center gap-1">
                        <Activity className="w-3 h-3 text-teal" aria-hidden="true" />
                        Updated {new Date(alert.updated_at).toLocaleString()}
                      </span>
                    </div>

                    <p className="text-xs text-text-primary leading-relaxed">
                      {alert.alert_description}
                    </p>

                    {isViewer ? (
                      <div className="pt-2 border-t border-border text-[11px] font-mono text-amber">
                        Viewer accounts have read-only access and cannot modify alert status.
                      </div>
                    ) : (
                      <div className="space-y-2.5 pt-2 border-t border-border">
                        <label
                          htmlFor={`dossier-alert-note-${alert.id}`}
                          className="block font-mono text-[10px] uppercase text-text-secondary"
                        >
                          Investigation Audit Notes
                        </label>
                        <input
                          id={`dossier-alert-note-${alert.id}`}
                          type="text"
                          placeholder="Document verification outcome or resolution rationale..."
                          value={currentNote}
                          onChange={(e) =>
                            setNotesByAlert((prev) => ({
                              ...prev,
                              [alert.id]: e.target.value,
                            }))
                          }
                          className="aml-input font-mono"
                        />
                        <div className="flex flex-wrap gap-2 pt-1">
                          {(
                            ['OPEN', 'UNDER_REVIEW', 'RESOLVED', 'FALSE_POSITIVE'] as const
                          ).map((st) => (
                            <Button
                              key={st}
                              size="sm"
                              variant={
                                st === 'RESOLVED' || st === 'FALSE_POSITIVE'
                                  ? 'primary'
                                  : 'secondary'
                              }
                              disabled={isUpdating || alert.alert_status === st}
                              leftIcon={
                                isUpdating ? (
                                  <RefreshCw className="w-3 h-3 animate-spin" aria-hidden="true" />
                                ) : st === 'RESOLVED' ? (
                                  <CheckCircle2 className="w-3 h-3" aria-hidden="true" />
                                ) : undefined
                              }
                              onClick={() => triggerAlertStatusAction(alert, st)}
                            >
                              {st.replace(/_/g, ' ')}
                            </Button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </SectionCard>
      </div>

      <ConfirmDialog
        open={Boolean(pendingConfirm)}
        title={
          pendingConfirm?.nextStatus === 'FALSE_POSITIVE'
            ? 'Confirm False Positive Clearance'
            : 'Confirm Alert Resolution'
        }
        description={
          pendingConfirm
            ? `Transition Alert #${pendingConfirm.alert.id} (${pendingConfirm.alert.transaction_id}) to ${pendingConfirm.nextStatus.replace(
                /_/g,
                ' '
              )}? This audit event is recorded in PostgreSQL system logs.`
            : ''
        }
        confirmLabel={
          pendingConfirm?.nextStatus === 'FALSE_POSITIVE'
            ? 'Mark False Positive'
            : 'Resolve Alert'
        }
        variant={pendingConfirm?.nextStatus === 'RESOLVED' ? 'primary' : 'danger'}
        loading={Boolean(pendingConfirm && updatingAlertId === pendingConfirm.alert.id)}
        onCancel={() => setPendingConfirm(null)}
        onConfirm={async () => {
          if (!pendingConfirm) return;
          const target = pendingConfirm;
          setPendingConfirm(null);
          await onTransitionAlert(target.alert.id, target.nextStatus, target.notes);
          setNotesByAlert((prev) => ({ ...prev, [target.alert.id]: '' }));
        }}
      />
    </div>
  );
};
