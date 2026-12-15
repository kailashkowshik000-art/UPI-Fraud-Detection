import React, { useMemo } from 'react';
import { CheckCircle2, ClipboardList, Eye, ShieldAlert, Sparkles } from 'lucide-react';
import type {
  AlertResponseItem,
  ExplanationResponse,
  HumanReasonItem,
  PredictionResponseItem,
  TransactionResponseItem,
} from '../../types/api';
import { Badge } from '../common/Badge';
import { SectionCard } from '../common/SectionCard';

export interface AnalystRecommendationsProps {
  transaction: TransactionResponseItem;
  predictions: PredictionResponseItem[];
  alerts: AlertResponseItem[];
  explanation: ExplanationResponse | null;
  shapUnavailableReason?: string | null;
}

interface RecommendationCardData {
  id: string;
  category: string;
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW';
  title: string;
  observedFact: string;
  modelInference: string;
  suggestedAction: string;
  sourceLabel: string;
}

function formatObservedValue(val: HumanReasonItem['raw_value']): string {
  if (val === null || val === undefined) return 'Not supplied';
  if (typeof val === 'number') return val.toLocaleString();
  if (typeof val === 'boolean') return val ? 'Yes (1)' : 'No (0)';
  return String(val);
}

function actionForCategory(
  category: string,
  transaction: TransactionResponseItem,
  fallbackAction?: string
): string {
  if (fallbackAction && fallbackAction.trim().length > 0) {
    return fallbackAction;
  }
  switch (category) {
    case 'AMOUNT_ANOMALY':
      return `Review whether ₹${transaction.transaction_amount.toLocaleString(undefined, {
        minimumFractionDigits: 2,
      })} matches typical customer transfer behavior and confirm authorization if anomalous.`;
    case 'VELOCITY_BURST':
      return 'Investigate rapid sequential transfers for automated draining, session hijacking, or split-amount structuring.';
    case 'BENEFICIARY_RISK':
      return `Examine beneficiary ${transaction.receiver_id || 'account'} age, inbound concentration, and connected counterparties in the Transaction Network.`;
    case 'TIMING':
      return 'Review unusual transaction timing against historical customer hours and verify out-of-band confirmation logs.';
    case 'DEVICE_RISK':
    case 'LOCATION_NETWORK':
      return 'Inspect device binding, emulator/rooted indicators, VPN/proxy routing, or rapid geo-location jumps where telemetry is recorded.';
    default:
      return 'Corroborate automated warning indicators against customer history and alert notes before final case disposition.';
  }
}

export const AnalystRecommendations: React.FC<AnalystRecommendationsProps> = ({
  transaction,
  predictions,
  alerts,
  explanation,
  shapUnavailableReason,
}) => {
  const latestPred = predictions[0] || null;
  const openOrReviewAlerts = alerts.filter(
    (a) => a.alert_status === 'OPEN' || a.alert_status === 'UNDER_REVIEW'
  );

  const recommendations = useMemo<RecommendationCardData[]>(() => {
    const items: RecommendationCardData[] = [];

    if (explanation) {
      const riskReasons = explanation.human_readable_reasons || [];
      const backendActions = explanation.recommended_actions || [];

      riskReasons.slice(0, 4).forEach((reasonItem, idx) => {
        const mappedAction = actionForCategory(
          reasonItem.category,
          transaction,
          backendActions[idx]
        );
        const sev: RecommendationCardData['severity'] =
          explanation.risk_level === 'CRITICAL'
            ? 'CRITICAL'
            : explanation.risk_level === 'HIGH'
            ? 'HIGH'
            : reasonItem.shap_attribution > 0.35
            ? 'HIGH'
            : 'MEDIUM';

        items.push({
          id: `shap-${reasonItem.feature_name}-${idx}`,
          category: reasonItem.category.replace(/_/g, ' '),
          severity: sev,
          title: reasonItem.title || reasonItem.feature_name,
          observedFact: `Recorded ${reasonItem.raw_field || reasonItem.feature_name} = ${formatObservedValue(
            reasonItem.raw_value
          )} on transaction ${transaction.transaction_id}.`,
          modelInference: `${reasonItem.reason} (SHAP φ = +${reasonItem.shap_attribution.toFixed(
            4
          )} log-odds upward contribution under ${explanation.model_name}).`,
          suggestedAction: mappedAction,
          sourceLabel: explanation.snapshot_source
            ? `Snapshot: ${explanation.snapshot_source}`
            : 'TreeSHAP Attribution',
        });
      });

      // Include any remaining backend recommended action when no feature-level risk drivers existed (e.g. cleared routine case)
      if (items.length === 0) {
        const mitigating = (explanation.mitigating_reasons || [])[0];
        items.push({
          id: 'routine-verification',
          category: 'ROUTINE CLEARANCE',
          severity: 'LOW',
          title: 'Verify Normal Activity Consistency',
          observedFact: mitigating
            ? `Recorded ${mitigating.raw_field || mitigating.feature_name} = ${formatObservedValue(
                mitigating.raw_value
              )} for ₹${transaction.transaction_amount.toLocaleString(undefined, {
                minimumFractionDigits: 2,
              })}.`
            : `Transaction ${transaction.transaction_id} recorded at ₹${transaction.transaction_amount.toLocaleString(
                undefined,
                { minimumFractionDigits: 2 }
              )} (${transaction.transaction_channel || 'UPI'}).`,
          modelInference:
            explanation.human_summary ||
            `Model assigned calibrated risk ${(explanation.calibrated_probability * 100).toFixed(
              2
            )}% (below operating threshold t* = ${explanation.operating_threshold.toFixed(4)}).`,
          suggestedAction:
            backendActions[0] ||
            'No escalation indicators observed; close routine review or monitor passively unless customer disputes.',
          sourceLabel: 'TreeSHAP Baseline Check',
        });
      }
    } else if (openOrReviewAlerts.length > 0) {
      openOrReviewAlerts.slice(0, 2).forEach((alert) => {
        items.push({
          id: `alert-${alert.id}`,
          category: 'PERSISTED ALERT',
          severity: alert.alert_level === 'CRITICAL' ? 'CRITICAL' : 'HIGH',
          title: `Resolve Active Alert #${alert.id}`,
          observedFact: `Alert #${alert.id} is currently ${alert.alert_status.replace(
            '_',
            ' '
          )} (${alert.alert_level} severity): "${alert.alert_description}".`,
          modelInference: latestPred
            ? `Triggered by ${latestPred.model_name} evaluation (${(
                latestPred.calibrated_probability * 100
              ).toFixed(2)}% probability vs. threshold t* = ${latestPred.decision_threshold.toFixed(
                4
              )}).`
            : 'Escalated by automated risk threshold evaluation.',
          suggestedAction:
            'Corroborate sender/receiver entity history, examine linked transfers in the Transaction Network, and record findings before marking Resolved or False Positive.',
          sourceLabel: 'PostgreSQL Alert Record',
        });
      });
    } else if (latestPred) {
      items.push({
        id: `pred-${latestPred.id}`,
        category: 'EVALUATION RECORD',
        severity:
          latestPred.risk_level === 'CRITICAL' ||
          latestPred.risk_level === 'HIGH' ||
          latestPred.risk_level === 'MEDIUM'
            ? (latestPred.risk_level as RecommendationCardData['severity'])
            : 'LOW',
        title: 'Audit Historical Prediction Metadata',
        observedFact: `Transaction ₹${transaction.transaction_amount.toLocaleString(undefined, {
          minimumFractionDigits: 2,
        })} (${transaction.transaction_channel || 'UPI'}) recorded status ${
          transaction.transaction_status
        }.`,
        modelInference: `${latestPred.model_name} scored ${(
          latestPred.calibrated_probability * 100
        ).toFixed(2)}% (${latestPred.risk_level} risk tier).`,
        suggestedAction: shapUnavailableReason
          ? 'Verify sender and receiver history manually; detailed feature-level SHAP guidance is unavailable because this record predates telemetry snapshot capture.'
          : 'Confirm transaction context aligns with customer history.',
        sourceLabel: 'Evaluation History',
      });
    }

    return items;
  }, [explanation, transaction, openOrReviewAlerts, latestPred, shapUnavailableReason]);

  return (
    <SectionCard
      eyebrow="Evidence-Linked Guidance // Decision Support Only"
      title="Analyst Recommendations"
      description="Every recommendation separates verified database facts from AI risk indicators and suggested next checks. Automated alerts do not confirm fraud."
      actions={
        <Badge
          variant={explanation ? 'RESOLVED' : 'MEDIUM'}
          label={
            explanation
              ? `${recommendations.length} Feature-Linked Action${recommendations.length === 1 ? '' : 's'}`
              : 'Metadata Fallback'
          }
        />
      }
    >
      {shapUnavailableReason && (
        <div className="mb-4 rounded-sm border border-amber/35 bg-amber/10 p-3 text-xs text-text-secondary leading-relaxed">
          <strong className="text-amber font-mono uppercase text-[10px] mr-1.5">
            Snapshot Unavailable:
          </strong>
          Feature-level ML recommendations are omitted because authentic telemetry snapshot data is not stored for this legacy record.
        </div>
      )}

      {recommendations.length === 0 ? (
        <div className="p-4 rounded-sm bg-surface-elevated border border-border text-xs text-text-secondary flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-teal shrink-0" aria-hidden="true" />
          <span>No pending risk signals or evaluations require action on this transaction.</span>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {recommendations.map((rec) => (
            <div
              key={rec.id}
              className="rounded-sm border border-border bg-surface-elevated/60 p-4 space-y-3 flex flex-col justify-between"
            >
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2.5">
                  <div className="min-w-0">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-cyan block">
                      {rec.category}
                    </span>
                    <h4 className="text-sm font-semibold text-text-primary mt-0.5">
                      {rec.title}
                    </h4>
                  </div>
                  <Badge variant={rec.severity} label={rec.severity} />
                </div>

                <div className="space-y-2 text-xs">
                  <div className="p-2.5 rounded-sm bg-sidebar border border-border-subtle">
                    <span className="font-mono text-[10px] uppercase text-teal flex items-center gap-1.5 mb-1">
                      <Eye className="w-3 h-3" aria-hidden="true" />
                      Observed Fact
                    </span>
                    <p className="text-text-primary leading-relaxed">{rec.observedFact}</p>
                  </div>

                  <div className="p-2.5 rounded-sm bg-sidebar border border-border-subtle">
                    <span className="font-mono text-[10px] uppercase text-amber flex items-center gap-1.5 mb-1">
                      <Sparkles className="w-3 h-3" aria-hidden="true" />
                      Model-Generated Inference (Unverified)
                    </span>
                    <p className="text-text-secondary leading-relaxed">{rec.modelInference}</p>
                  </div>

                  <div className="p-2.5 rounded-sm bg-teal/10 border border-teal/30">
                    <span className="font-mono text-[10px] uppercase text-teal flex items-center gap-1.5 mb-1">
                      <ClipboardList className="w-3 h-3" aria-hidden="true" />
                      Suggested Analyst Action
                    </span>
                    <p className="text-text-primary leading-relaxed font-medium">
                      {rec.suggestedAction}
                    </p>
                  </div>
                </div>
              </div>

              <div className="pt-2 border-t border-border-subtle flex items-center justify-between text-[10px] font-mono text-text-muted">
                <span>Source: {rec.sourceLabel}</span>
                <span className="inline-flex items-center gap-1 text-text-secondary">
                  <ShieldAlert className="w-3 h-3 text-cyan" aria-hidden="true" />
                  Verification Required
                </span>
              </div>
            </div>
          ))}
        </div>
      )}
    </SectionCard>
  );
};
