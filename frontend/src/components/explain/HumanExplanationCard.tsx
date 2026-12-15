import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  Info,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { HumanReasonItem } from '../../types/api';
import { RiskBadge } from '../common/Badge';

export interface HumanExplanationCardProps {
  transactionId?: string | null;
  verdict?: string | null;
  probability?: number | null;
  riskLevel?: string | null;
  summary?: string | null;
  riskReasons?: HumanReasonItem[];
  mitigatingReasons?: HumanReasonItem[];
  recommendedActions?: string[];
  evidenceDistinction?: string | null;
  snapshotSource?: string | null;
  unavailableMessage?: string | null;
  compact?: boolean;
}

const IMPORTANT_NOTE_TEXT =
  'These are warning signs identified by our AI system. They do not confirm that fraud has occurred. Further verification is required.';

const FALLBACK_TITLES_BY_CATEGORY: Record<string, { risk: string; safe: string }> = {
  AMOUNT_ANOMALY: { risk: 'Unusual Payment Amount', safe: 'Normal Payment Amount' },
  VELOCITY_BURST: { risk: 'Rapid Repeated Transactions', safe: 'Steady Payment Pace' },
  BENEFICIARY_RISK: { risk: 'Recipient Caution Sign', safe: 'Trusted Recipient Activity' },
  DEVICE_RISK: { risk: 'Unusual Device Activity', safe: 'Recognized Device' },
  LOCATION_NETWORK: { risk: 'Unusual Location or Network', safe: 'Familiar Location & Network' },
  TIMING: { risk: 'Unusual Payment Timing', safe: 'Normal Time of Day' },
  ACCOUNT_CONTEXT: { risk: 'Account Activity Pattern', safe: 'Consistent Account History' },
};

function getCardTitle(item: HumanReasonItem): string {
  if (item.title && item.title.trim().length > 0) {
    return item.title;
  }
  const cat = FALLBACK_TITLES_BY_CATEGORY[item.category];
  if (cat) {
    return item.direction === 'INCREASES_FRAUD_RISK' ? cat.risk : cat.safe;
  }
  return item.direction === 'INCREASES_FRAUD_RISK' ? 'Unusual Activity Sign' : 'Normal Activity Sign';
}

function selectAttentionCards(
  isFlagged: boolean,
  isMedium: boolean,
  riskReasons: HumanReasonItem[],
  mitigatingReasons: HumanReasonItem[],
): HumanReasonItem[] {
  const combined: HumanReasonItem[] = [];

  if (isFlagged) {
    const primaryLimit = mitigatingReasons.length > 0 ? 3 : 4;
    combined.push(...riskReasons.slice(0, primaryLimit));
    if (combined.length < 4 && mitigatingReasons.length > 0) {
      combined.push(...mitigatingReasons.slice(0, 4 - combined.length));
    }
  } else if (isMedium) {
    combined.push(...riskReasons.slice(0, 2));
    combined.push(...mitigatingReasons.slice(0, 4 - combined.length));
  } else {
    const safeLimit = riskReasons.length > 0 ? 3 : 4;
    combined.push(...mitigatingReasons.slice(0, safeLimit));
    if (combined.length < 4 && riskReasons.length > 0) {
      combined.push(...riskReasons.slice(0, 4 - combined.length));
    }
  }

  return combined.slice(0, 4);
}

export const HumanExplanationCard: React.FC<HumanExplanationCardProps> = ({
  transactionId,
  verdict,
  probability,
  riskLevel,
  summary,
  riskReasons = [],
  mitigatingReasons = [],
  recommendedActions = [],
  evidenceDistinction,
  snapshotSource,
  unavailableMessage,
  compact = false,
}) => {
  if (unavailableMessage) {
    return (
      <div className="rounded-sm border border-[#F0A44B]/40 bg-[#F0A44B]/10 p-4 space-y-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-[#F0A44B]">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>Explanation Unavailable</span>
        </div>
        <p className="text-xs text-[#EAF0F5] leading-relaxed">{unavailableMessage}</p>
        <div className="flex items-start gap-2 text-[11px] text-[#8FA3B8] pt-1">
          <Info className="w-3.5 h-3.5 text-[#22B8CF] shrink-0 mt-0.5" />
          <span>{IMPORTANT_NOTE_TEXT}</span>
        </div>
      </div>
    );
  }

  const isFlagged = verdict === 'FRAUD' || riskLevel === 'HIGH' || riskLevel === 'CRITICAL';
  const isMedium = !isFlagged && riskLevel === 'MEDIUM';

  const attentionCards = selectAttentionCards(isFlagged, isMedium, riskReasons, mitigatingReasons);
  const nextSteps = recommendedActions.slice(0, 3);

  const headingQuestion = isFlagged
    ? 'Why was this transaction flagged?'
    : isMedium
      ? 'Why was this transaction marked for review?'
      : 'Why does this transaction look normal?';

  const introSentence =
    summary && summary.trim().length > 0
      ? summary
      : isFlagged
        ? 'Our system noticed unusual activity on this transaction compared with normal account patterns.'
        : isMedium
          ? 'This payment looks mostly routine, though our system noticed minor details worth monitoring.'
          : 'This transaction matches normal account activity and did not trigger serious warning signs.';

  const verdictText = isFlagged
    ? 'Flagged for Review'
    : isMedium
      ? 'Needs Monitoring'
      : 'Looks Normal';

  return (
    <div className="rounded-sm border border-[#243C52] bg-[#102438] overflow-hidden shadow-sm">
      {/* Top Status Bar */}
      <div className="px-4 py-3 bg-[#142B40] border-b border-[#243C52] flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          {isFlagged ? (
            <ShieldAlert className="w-4 h-4 text-[#EF5350] shrink-0" />
          ) : isMedium ? (
            <AlertTriangle className="w-4 h-4 text-[#F0A44B] shrink-0" />
          ) : (
            <ShieldCheck className="w-4 h-4 text-[#00BFA5] shrink-0" />
          )}
          <div>
            <span className="text-xs font-semibold text-[#EAF0F5] block">
              Transaction Explanation
            </span>
            {transactionId && (
              <span className="font-mono text-[11px] text-[#8FA3B8]">{transactionId}</span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          {typeof probability === 'number' && (
            <span className="px-2 py-0.5 rounded-sm bg-[#0B1B2B] border border-[#243C52] text-[#EAF0F5] font-mono">
              Risk Likelihood: {(probability * 100).toFixed(1)}%
            </span>
          )}
          <span
            className={`px-2 py-0.5 rounded-sm font-semibold border ${
              isFlagged
                ? 'bg-[#EF5350]/15 text-[#EF5350] border-[#EF5350]/40'
                : isMedium
                  ? 'bg-[#F0A44B]/15 text-[#F0A44B] border-[#F0A44B]/40'
                  : 'bg-[#00BFA5]/15 text-[#00BFA5] border-[#00BFA5]/40'
            }`}
          >
            {verdictText}
          </span>
          {riskLevel && <RiskBadge level={riskLevel} />}
        </div>
      </div>

      <div className={`${compact ? 'p-4 space-y-4' : 'p-5 space-y-5'}`}>
        {/* Question 1: Why was this transaction flagged? */}
        <section className="space-y-1.5">
          <h3 className="text-sm font-semibold text-[#EAF0F5]">{headingQuestion}</h3>
          <p
            className={`p-3 rounded-sm border text-xs leading-relaxed ${
              isFlagged
                ? 'bg-[#EF5350]/10 border-[#EF5350]/30 text-[#EAF0F5]'
                : isMedium
                  ? 'bg-[#F0A44B]/10 border-[#F0A44B]/30 text-[#EAF0F5]'
                  : 'bg-[#00BFA5]/10 border-[#00BFA5]/30 text-[#EAF0F5]'
            }`}
          >
            {introSentence}
          </p>
        </section>

        {/* Question 2: What caught our attention? (2-4 simple cards) */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wide text-[#8FA3B8]">
              What caught our attention?
            </h4>
            {attentionCards.length > 0 && (
              <span className="text-[11px] text-[#8FA3B8]">
                {attentionCards.length} key {attentionCards.length === 1 ? 'finding' : 'findings'}
              </span>
            )}
          </div>

          {attentionCards.length === 0 ? (
            <div className="rounded-sm border border-[#243C52] bg-[#0B1B2B] p-3 text-xs text-[#8FA3B8]">
              Detailed activity signals are not available for this transaction.
            </div>
          ) : (
            <div
              className={`grid grid-cols-1 ${
                attentionCards.length > 1 ? 'md:grid-cols-2' : ''
              } gap-3`}
            >
              {attentionCards.map((item, idx) => {
                const isWarning = item.direction === 'INCREASES_FRAUD_RISK';
                const cardTitle = getCardTitle(item);
                return (
                  <div
                    key={`${item.feature_name}-${idx}`}
                    className={`rounded-sm border p-3.5 space-y-1.5 ${
                      isWarning
                        ? 'border-[#EF5350]/30 bg-[#0B1B2B]'
                        : 'border-[#00BFA5]/30 bg-[#0B1B2B]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-start gap-2 min-w-0">
                        {isWarning ? (
                          <AlertTriangle className="w-4 h-4 text-[#F0A44B] shrink-0 mt-0.5" />
                        ) : (
                          <CheckCircle2 className="w-4 h-4 text-[#00BFA5] shrink-0 mt-0.5" />
                        )}
                        <h5 className="text-xs font-semibold text-[#EAF0F5] leading-snug">
                          {cardTitle}
                        </h5>
                      </div>
                      <span
                        className={`shrink-0 inline-flex items-center gap-1 px-2 py-0.5 rounded-sm text-[10px] font-medium ${
                          isWarning
                            ? 'bg-[#EF5350]/15 text-[#EF5350]'
                            : 'bg-[#00BFA5]/15 text-[#00BFA5]'
                        }`}
                      >
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            isWarning ? 'bg-[#EF5350]' : 'bg-[#00BFA5]'
                          }`}
                        />
                        {isWarning ? 'Warning sign' : 'Normal sign'}
                      </span>
                    </div>
                    <p className="text-xs text-[#C7D6E4] leading-relaxed">{item.reason}</p>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Question 3: What should you do next? (2-3 practical actions) */}
        {nextSteps.length > 0 && (
          <section className="rounded-sm border border-[#F0A44B]/30 bg-[#F0A44B]/5 p-3.5 space-y-2">
            <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-[#F0A44B]">
              <ClipboardCheck className="w-4 h-4 shrink-0" />
              What should you do next?
            </h4>
            <ul className="space-y-1.5">
              {nextSteps.map((action, idx) => (
                <li key={idx} className="flex items-start gap-2 text-xs text-[#EAF0F5]">
                  <span className="mt-0.5 inline-flex items-center justify-center w-4 h-4 rounded-full bg-[#F0A44B]/20 text-[#F0A44B] text-[10px] font-bold shrink-0">
                    {idx + 1}
                  </span>
                  <span className="leading-relaxed">{action}</span>
                </li>
              ))}
            </ul>
          </section>
        )}

        {(evidenceDistinction || snapshotSource) && (
          <div className="flex items-start gap-2.5 text-xs text-text-secondary bg-surface-elevated/70 border border-border rounded-sm p-3">
            <ShieldCheck className="w-4 h-4 text-teal shrink-0 mt-0.5" />
            <div className="space-y-1 leading-relaxed">
              <div className="flex flex-wrap items-center gap-2">
                <strong className="text-text-primary">Observed Evidence vs. Model Inference:</strong>
                {snapshotSource && (
                  <span className="font-mono text-[10px] px-1.5 py-0.5 rounded-sm bg-cyan/15 text-cyan border border-cyan/30 uppercase">
                    Snapshot: {snapshotSource.replace(/_/g, ' ')}
                  </span>
                )}
              </div>
              {evidenceDistinction && <p>{evidenceDistinction}</p>}
            </div>
          </div>
        )}

        {/* Important Note */}
        <div className="flex items-start gap-2.5 text-xs text-[#C7D6E4] bg-[#142B40]/80 border border-[#243C52] rounded-sm p-3">
          <Info className="w-4 h-4 text-[#22B8CF] shrink-0 mt-0.5" />
          <p className="leading-relaxed">
            <strong className="text-[#EAF0F5]">Important note:</strong> {IMPORTANT_NOTE_TEXT}
          </p>
        </div>
      </div>
    </div>
  );
};
