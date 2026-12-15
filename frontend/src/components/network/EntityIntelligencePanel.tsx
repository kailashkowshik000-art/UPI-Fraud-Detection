import React, { useMemo } from 'react';
import {
  ArrowDownLeft,
  ArrowUpRight,
  Crosshair,
  ExternalLink,
  ShieldCheck,
  Store,
  Users,
  X,
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import type {
  EdgeStatus,
  EntityClassification,
  GraphEdge,
  GraphNode,
} from '../../utils/networkGraphBuilder';
import { Badge } from '../common/Badge';

export interface EntityIntelligencePanelProps {
  node: GraphNode;
  edges: GraphEdge[];
  allNodes: GraphNode[];
  isSyntheticSample: boolean;
  onSelectEntity: (nodeId: string) => void;
  onSelectEdge: (edgeId: string) => void;
  onFocusNode: () => void;
  onClose: () => void;
}

function entityClassStyles(cls: EntityClassification): string {
  switch (cls) {
    case 'HIGH_RISK':
      return 'bg-[#EF5350]/15 text-[#EF5350] border-[#EF5350]/40';
    case 'FRAUD_ASSOCIATED':
      return 'bg-orange-500/15 text-orange-400 border-orange-500/40';
    case 'RISK_ASSOCIATED':
      return 'bg-[#F0A44B]/15 text-[#F0A44B] border-[#F0A44B]/40';
    case 'UNSCORED':
      return 'bg-slate-500/15 text-slate-300 border-slate-500/40';
    case 'GENUINE':
    default:
      return 'bg-[#00BFA5]/15 text-[#00BFA5] border-[#00BFA5]/40';
  }
}

function edgeStatusToBadgeVariant(status: EdgeStatus) {
  if (status === 'FRAUD') return 'FRAUD';
  if (status === 'HIGH_RISK') return 'HIGH';
  if (status === 'MEDIUM_RISK') return 'MEDIUM';
  if (status === 'UNSCORED') return 'default';
  return 'GENUINE';
}

export const EntityIntelligencePanel: React.FC<EntityIntelligencePanelProps> = ({
  node,
  edges,
  allNodes,
  isSyntheticSample,
  onSelectEntity,
  onSelectEdge,
  onFocusNode,
  onClose,
}) => {
  const navigate = useNavigate();

  const nodeById = useMemo(() => {
    const map = new Map<string, GraphNode>();
    allNodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [allNodes]);

  const connectedEdges = useMemo(
    () => edges.filter((e) => e.source === node.id || e.target === node.id),
    [edges, node.id]
  );

  // Accurate per-entity statistics computed strictly from connected edges in view
  const stats = useMemo(() => {
    let totalVolume = 0;
    let incomingVolume = 0;
    let outgoingVolume = 0;
    let fraudRelatedCount = 0;

    connectedEdges.forEach((e) => {
      totalVolume += e.amount;
      if (e.target === node.id) incomingVolume += e.amount;
      if (e.source === node.id) outgoingVolume += e.amount;
      if (e.edgeStatus === 'FRAUD' || e.edgeStatus === 'HIGH_RISK') {
        fraudRelatedCount += 1;
      }
    });

    const avgAmount = connectedEdges.length > 0 ? totalVolume / connectedEdges.length : 0;

    const senderSet = new Map<string, GraphNode>();
    const receiverSet = new Map<string, GraphNode>();
    const merchantSet = new Map<string, GraphNode>();
    const peerIds = new Set<string>();

    connectedEdges.forEach((e) => {
      const peerId = e.source === node.id ? e.target : e.source;
      peerIds.add(peerId);
      const peerNode = nodeById.get(peerId);
      if (!peerNode) return;
      if (peerNode.role === 'MERCHANT') {
        merchantSet.set(peerNode.id, peerNode);
      } else if (e.target === node.id) {
        senderSet.set(peerNode.id, peerNode);
      } else {
        receiverSet.set(peerNode.id, peerNode);
      }
    });

    return {
      totalVolume,
      incomingVolume,
      outgoingVolume,
      avgAmount,
      fraudRelatedCount,
      connectedEntityCount: peerIds.size,
      relatedSenders: Array.from(senderSet.values()),
      relatedReceivers: Array.from(receiverSet.values()),
      relatedMerchants: Array.from(merchantSet.values()),
    };
  }, [connectedEdges, node.id, nodeById]);

  return (
    <aside
      className="border-t lg:border-t-0 lg:border-l border-[#243C52] bg-[#0B1B2B] p-4 flex flex-col justify-between max-h-[640px] overflow-y-auto space-y-4"
      aria-label="Entity Intelligence Panel"
    >
      <div className="space-y-4">
        {/* Header & Entity Overview */}
        <div className="flex items-start justify-between border-b border-[#243C52] pb-3 gap-2">
          <div className="min-w-0">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#00BFA5]">
              Entity Intelligence Panel
            </span>
            <h3 className="font-mono text-sm font-bold text-[#EAF0F5] mt-0.5 break-all">
              {node.label}
            </h3>
            <div className="flex flex-wrap items-center gap-1.5 mt-1.5">
              <span className="px-1.5 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] font-mono text-[10px] text-[#22B8CF]">
                {node.role}
              </span>
              <span
                className={`px-1.5 py-0.5 rounded-xs border font-mono text-[10px] font-semibold ${entityClassStyles(
                  node.entityClassification
                )}`}
              >
                {node.entityClassification.replace(/_/g, ' ')}
              </span>
              {node.bank && (
                <span className="px-1.5 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] font-mono text-[10px] text-[#8FA3B8]">
                  {node.bank}
                </span>
              )}
            </div>
          </div>

          <div className="flex items-center gap-1 shrink-0">
            <button
              type="button"
              onClick={onFocusNode}
              title="Focus camera on entity"
              aria-label="Focus camera on selected entity"
              className="p-1.5 text-[#22B8CF] hover:text-[#EAF0F5] rounded-sm bg-[#142B40] border border-[#243C52] hover:border-[#22B8CF] transition"
            >
              <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 text-[#8FA3B8] hover:text-[#EAF0F5] rounded-sm hover:bg-[#142B40] transition"
              aria-label="Close entity intelligence panel"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          </div>
        </div>

        {/* Rule Evaluation */}
        <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52] text-[10px] font-mono text-[#8FA3B8] leading-relaxed">
          <strong className="text-[#EAF0F5]">Entity Risk Rule:</strong> {node.classificationReason}
        </div>

        {node.isDerivedFromBankFallback && (
          <div className="p-2 rounded-sm bg-[#F0A44B]/10 border border-[#F0A44B]/30 text-[10px] font-mono text-[#F0A44B]">
            Grouped by bank rail because submitted records omitted explicit sender/receiver VPA IDs.
          </div>
        )}

        {/* Overview Counts & Accurate Flow Statistics */}
        <div className="grid grid-cols-2 gap-2 text-xs font-mono">
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Related Txns / Peers</span>
            <span className="text-xs font-bold text-[#EAF0F5]">
              {connectedEdges.length} txns · {stats.connectedEntityCount} peers
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Fraud-Related Txns</span>
            <span
              className={`text-xs font-bold ${
                stats.fraudRelatedCount > 0 ? 'text-[#EF5350]' : 'text-[#00BFA5]'
              }`}
            >
              {stats.fraudRelatedCount} flagged ({node.fraudRatePct.toFixed(1)}% entity rate)
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Total / Avg Volume</span>
            <span className="text-xs font-bold text-[#EAF0F5] block">
              ₹{stats.totalVolume.toLocaleString(undefined, { maximumFractionDigits: 0 })}
            </span>
            <span className="text-[9px] text-[#8FA3B8]">
              Avg ₹{stats.avgAmount.toLocaleString(undefined, { maximumFractionDigits: 0 })}
            </span>
          </div>
          <div className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52]">
            <span className="text-[9px] uppercase text-[#8FA3B8] block">Inflow / Outflow</span>
            <span className="text-[11px] font-bold text-[#22B8CF] block">
              In: ₹{stats.incomingVolume.toLocaleString(undefined, { maximumFractionDigits: 0 })}
            </span>
            <span className="text-[11px] font-bold text-[#F0A44B] block">
              Out: ₹{stats.outgoingVolume.toLocaleString(undefined, { maximumFractionDigits: 0 })}
            </span>
          </div>
        </div>

        {/* Connected Entities */}
        <div className="space-y-2">
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#8FA3B8] flex items-center gap-1.5">
            <Users className="w-3.5 h-3.5 text-[#22B8CF]" aria-hidden="true" />
            Connected Counterparties ({stats.connectedEntityCount})
          </span>

          <div className="space-y-1.5 text-[10px] font-mono">
            {stats.relatedSenders.length > 0 && (
              <div className="p-2 rounded-sm bg-[#102438] border border-[#243C52] space-y-1">
                <span className="text-[#00BFA5] uppercase block">
                  Incoming Senders ({stats.relatedSenders.length})
                </span>
                <div className="flex flex-wrap gap-1">
                  {stats.relatedSenders.map((peer) => (
                    <button
                      key={peer.id}
                      type="button"
                      onClick={() => onSelectEntity(peer.id)}
                      className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] text-[#EAF0F5] hover:border-[#00BFA5] truncate max-w-[175px]"
                    >
                      {peer.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {stats.relatedReceivers.length > 0 && (
              <div className="p-2 rounded-sm bg-[#102438] border border-[#243C52] space-y-1">
                <span className="text-[#22B8CF] uppercase block">
                  Outgoing Receivers ({stats.relatedReceivers.length})
                </span>
                <div className="flex flex-wrap gap-1">
                  {stats.relatedReceivers.map((peer) => (
                    <button
                      key={peer.id}
                      type="button"
                      onClick={() => onSelectEntity(peer.id)}
                      className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] text-[#EAF0F5] hover:border-[#22B8CF] truncate max-w-[175px]"
                    >
                      {peer.label}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {stats.relatedMerchants.length > 0 && (
              <div className="p-2 rounded-sm bg-[#102438] border border-[#243C52] space-y-1">
                <span className="text-[#F0A44B] uppercase flex items-center gap-1">
                  <Store className="w-3 h-3" aria-hidden="true" />
                  Connected Merchants ({stats.relatedMerchants.length})
                </span>
                <div className="flex flex-wrap gap-1">
                  {stats.relatedMerchants.map((peer) => (
                    <button
                      key={peer.id}
                      type="button"
                      onClick={() => onSelectEntity(peer.id)}
                      className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52] text-[#EAF0F5] hover:border-[#F0A44B] truncate max-w-[175px]"
                    >
                      {peer.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Connected Transactions (Incoming & Outgoing) */}
        <div className="space-y-2">
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#8FA3B8] block">
            Connected Transactions ({connectedEdges.length})
          </span>
          <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
            {connectedEdges.map((e) => {
              const isIncoming = e.target === node.id;
              return (
                <div
                  key={e.id}
                  className="p-2.5 rounded-sm bg-[#102438] border border-[#243C52] hover:border-[#00BFA5]/50 transition text-[11px] font-mono space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[#EAF0F5] font-semibold truncate max-w-[155px] inline-flex items-center gap-1">
                      {isIncoming ? (
                        <ArrowDownLeft className="w-3 h-3 text-[#22B8CF] shrink-0" aria-hidden="true" />
                      ) : (
                        <ArrowUpRight className="w-3 h-3 text-[#F0A44B] shrink-0" aria-hidden="true" />
                      )}
                      {e.transactionId}
                    </span>
                    <Badge
                      variant={edgeStatusToBadgeVariant(e.edgeStatus) as 'FRAUD' | 'HIGH' | 'MEDIUM' | 'GENUINE' | 'default'}
                      label={e.edgeStatus}
                    />
                  </div>
                  <div className="flex items-center justify-between text-[#8FA3B8] text-[10px]">
                    <span>
                      {isIncoming ? 'Incoming' : 'Outgoing'} · ₹{e.amount.toLocaleString()}
                    </span>
                    <span>
                      {e.calibratedProbability !== null
                        ? `${(e.calibratedProbability * 100).toFixed(2)}%`
                        : 'Unscored'}
                    </span>
                  </div>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => onSelectEdge(e.id)}
                      className="flex-1 py-1 rounded-xs bg-[#142B40] border border-[#243C52] text-[#22B8CF] hover:border-[#22B8CF] text-[10px] transition"
                    >
                      Inspect Edge
                    </button>
                    {!isSyntheticSample && (
                      <button
                        type="button"
                        onClick={() =>
                          navigate(`/investigations/${encodeURIComponent(e.transactionId)}`)
                        }
                        className="flex-1 py-1 rounded-xs bg-[#142B40] border border-[#243C52] text-[#00BFA5] hover:bg-[#00BFA5]/15 text-[10px] flex items-center justify-center gap-1 transition"
                      >
                        <ExternalLink className="w-3 h-3" aria-hidden="true" />
                        Investigate
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div className="pt-2 border-t border-[#243C52] text-[10px] font-mono text-[#8FA3B8] flex items-center gap-1.5">
        <ShieldCheck className="w-3.5 h-3.5 text-[#00BFA5] shrink-0" aria-hidden="true" />
        Zero sensitive PIN/OTP/CVV fields exposed. Edge colors stay strictly transaction-level.
      </div>
    </aside>
  );
};
