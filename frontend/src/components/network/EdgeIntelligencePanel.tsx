import React from 'react';
import {
  Activity,
  ExternalLink,
  FileSearch,
  GitBranch,
  ShieldAlert,
  Sparkles,
  Store,
  X,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import type { EdgeStatus, GraphEdge, GraphNode } from '../../utils/networkGraphBuilder';
import { useAuth } from '../../context/AuthContext';
import { Badge } from '../common/Badge';

export interface EdgeIntelligencePanelProps {
  edge: GraphEdge;
  sourceNode?: GraphNode;
  targetNode?: GraphNode;
  isSyntheticSample: boolean;
  onSelectEntity: (nodeId: string) => void;
  onClose: () => void;
}

function edgeStatusToBadgeVariant(status: EdgeStatus) {
  if (status === 'FRAUD') return 'FRAUD';
  if (status === 'HIGH_RISK') return 'HIGH';
  if (status === 'MEDIUM_RISK') return 'MEDIUM';
  if (status === 'UNSCORED') return 'default';
  return 'GENUINE';
}

export const EdgeIntelligencePanel: React.FC<EdgeIntelligencePanelProps> = ({
  edge,
  sourceNode,
  targetNode,
  isSyntheticSample,
  onSelectEntity,
  onClose,
}) => {
  const navigate = useNavigate();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';
  const targetIsMerchant =
    targetNode?.role === 'MERCHANT' || edge.channel.toUpperCase() === 'QR_CODE';

  return (
    <aside
      className="border-t lg:border-t-0 lg:border-l border-[#243C52] bg-[#0B1B2B] p-4 flex flex-col justify-between max-h-[640px] overflow-y-auto space-y-4"
      aria-label="Transaction Edge Intelligence Panel"
    >
      <div className="space-y-4">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-[#243C52] pb-3 gap-2">
          <div className="min-w-0">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#22B8CF] flex items-center gap-1.5">
              <GitBranch className="w-3 h-3" aria-hidden="true" />
              Transaction Edge Inspection
            </span>
            <h3 className="font-mono text-sm font-bold text-[#EAF0F5] mt-0.5 break-all">
              {edge.transactionId}
            </h3>
            <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
              <Badge
                variant={edgeStatusToBadgeVariant(edge.edgeStatus) as 'FRAUD' | 'HIGH' | 'MEDIUM' | 'GENUINE' | 'default'}
                label={edge.edgeStatus}
              />
              <span className="px-1.5 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] font-mono text-[10px] text-[#EAF0F5]">
                {edge.transactionStatus || 'COMPLETED'}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 text-[#8FA3B8] hover:text-[#EAF0F5] rounded-sm hover:bg-[#142B40] transition shrink-0"
            aria-label="Close transaction edge inspector"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Counterparty Path */}
        <div className="p-3 rounded-sm bg-[#102438] border border-[#243C52] space-y-2 text-xs font-mono">
          <div>
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Sender</span>
            <button
              type="button"
              onClick={() => onSelectEntity(edge.source)}
              className="text-[#00BFA5] hover:underline font-semibold break-all text-left"
            >
              {sourceNode?.label || edge.source}
            </button>
          </div>

          <div>
            <span className="text-[9px] uppercase text-[#8FA3B8] flex items-center gap-1">
              {targetIsMerchant ? (
                <>
                  <Store className="w-3 h-3 text-[#F0A44B]" aria-hidden="true" />
                  Receiver / Merchant
                </>
              ) : (
                'Receiver'
              )}
            </span>
            <button
              type="button"
              onClick={() => onSelectEntity(edge.target)}
              className="text-[#22B8CF] hover:underline font-semibold break-all text-left"
            >
              {targetNode?.label || edge.target}
            </button>
          </div>
        </div>

        {/* Metrics Grid */}
        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Transaction Amount</span>
            <span className="text-sm font-bold text-[#EAF0F5]">
              ₹{edge.amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Fraud Probability</span>
            <span
              className={`text-sm font-bold ${
                edge.edgeStatus === 'FRAUD' || edge.edgeStatus === 'HIGH_RISK'
                  ? 'text-[#EF5350]'
                  : edge.edgeStatus === 'MEDIUM_RISK'
                  ? 'text-[#F0A44B]'
                  : edge.edgeStatus === 'UNSCORED'
                  ? 'text-slate-300'
                  : 'text-[#00BFA5]'
              }`}
            >
              {edge.calibratedProbability !== null
                ? `${(edge.calibratedProbability * 100).toFixed(2)}%`
                : 'Unscored'}
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Timestamp</span>
            <span className="text-[10px] text-[#EAF0F5]">
              {new Date(edge.timestamp).toLocaleString()}
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Channel / Type</span>
            <span className="text-[10px] text-[#22B8CF]">
              {edge.channel} / {edge.transactionType}
            </span>
          </div>
        </div>

        {/* Model Metadata */}
        <div className="p-3 rounded-sm bg-[#102438] border border-[#243C52] space-y-1 text-[11px] font-mono">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Model Information</span>
          <p className="text-[#EAF0F5] font-semibold">
            {edge.modelName || 'Not yet evaluated'}
          </p>
          {edge.modelConfiguration && (
            <p className="text-[10px] text-[#8FA3B8]">
              Configuration: {edge.modelConfiguration}
              {edge.rawRiskLevel ? ` · Tier: ${edge.rawRiskLevel}` : ''}
            </p>
          )}
        </div>

        {/* Navigation Actions */}
        {isSyntheticSample ? (
          <div className="p-3 rounded-sm bg-[#F0A44B]/10 border border-[#F0A44B]/30 text-[11px] font-mono text-[#F0A44B]">
            Synthetic sample edges illustrate multi-hop fraud topology and do not map to persisted PostgreSQL investigations.
          </div>
        ) : (
          <div className="space-y-2 pt-1">
            <button
              type="button"
              onClick={() => navigate(`/investigations/${encodeURIComponent(edge.transactionId)}`)}
              className="w-full py-2 px-3 rounded-sm bg-[#00BFA5] text-[#071321] font-mono text-xs font-semibold hover:opacity-90 flex items-center justify-center gap-1.5 transition"
            >
              <FileSearch className="w-3.5 h-3.5" aria-hidden="true" />
              Open Investigation
            </button>
            <button
              type="button"
              onClick={() =>
                navigate(`/transactions?search=${encodeURIComponent(edge.transactionId)}`)
              }
              className="w-full py-2 px-3 rounded-sm border border-[#243C52] bg-[#142B40] text-[#EAF0F5] font-mono text-xs hover:border-[#22B8CF] flex items-center justify-center gap-1.5 transition"
            >
              <Activity className="w-3.5 h-3.5 text-[#22B8CF]" aria-hidden="true" />
              Open Transaction Details
              <ExternalLink className="w-3 h-3 text-[#8FA3B8]" aria-hidden="true" />
            </button>
            {!isViewer && (
              <button
                type="button"
                onClick={() =>
                  navigate('/explain', {
                    state: { transactionId: edge.transactionId },
                  })
                }
                className="w-full py-2 px-3 rounded-sm border border-[#243C52] bg-[#142B40] text-[#00BFA5] font-mono text-xs hover:border-[#00BFA5] flex items-center justify-center gap-1.5 transition"
              >
                <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
                View Explanation (SHAP)
              </button>
            )}
          </div>
        )}
      </div>

      <div className="pt-2 border-t border-[#243C52] text-[10px] font-mono text-[#8FA3B8] flex items-center gap-1.5">
        <ShieldAlert className="w-3.5 h-3.5 text-[#22B8CF] shrink-0" aria-hidden="true" />
        Probability scores are transaction-specific; entity risk reflects aggregated links.
      </div>
    </aside>
  );
};
