import React, { Component, Suspense, lazy, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Box,
  Crosshair,
  Database,
  Filter,
  GitBranch,
  Network,
  RotateCcw,
  Search,
  Sparkles,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { PredictionResponseItem, TransactionResponseItem } from '../../types/api';
import {
  buildLiveNetworkGraph,
  buildSyntheticSampleNetwork,
  computeNetworkSummary,
  EdgeStatus,
  EntityClassification,
  GraphEdge,
  GraphNode,
  NodeRole,
} from '../../utils/networkGraphBuilder';
import { ErrorBanner } from '../common/ErrorBanner';
import { LoadingSpinner } from '../common/LoadingSpinner';
import { Skeleton } from '../common/Skeleton';
import { EdgeIntelligencePanel } from './EdgeIntelligencePanel';
import { EntityIntelligencePanel } from './EntityIntelligencePanel';
import { TransactionNetwork2DFallback } from './TransactionNetwork2DFallback';

const LazyTransactionNetwork3D = lazy(() => import('./TransactionNetwork3D'));

class WebGLErrorBoundary extends Component<
  { children: React.ReactNode; onCatch: () => void },
  { hasError: boolean }
> {
  constructor(props: { children: React.ReactNode; onCatch: () => void }) {
    super(props);
    this.state = { hasError: false };
  }
  static getDerivedStateFromError() {
    return { hasError: true };
  }
  componentDidCatch() {
    this.props.onCatch();
  }
  render() {
    if (this.state.hasError) return null;
    return this.props.children;
  }
}

function detectWebGLSupport(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return !!(
      window.WebGLRenderingContext &&
      (canvas.getContext('webgl') || canvas.getContext('webgl2'))
    );
  } catch {
    return false;
  }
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

type RiskFilterOption =
  | 'ALL'
  | 'FRAUD_HIGH'
  | 'FRAUD'
  | 'HIGH_RISK'
  | 'MEDIUM'
  | 'GENUINE'
  | 'UNSCORED';

type EntityTypeFilter = 'ALL' | 'SENDER' | 'RECEIVER' | 'MERCHANT';

export interface ExternalGraphSelection {
  nodeId?: string | null;
  edgeId?: string | null;
  seq: number;
}

interface TransactionNetworkContainerProps {
  transactions: TransactionResponseItem[];
  predictions: PredictionResponseItem[];
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  heightClass?: string;
  headerAction?: React.ReactNode;
  workspaceMode?: boolean;
  externalSelection?: ExternalGraphSelection | null;
  onFilteredDataChange?: (edges: GraphEdge[], nodes: GraphNode[], isSynthetic: boolean) => void;
}

export const TransactionNetworkContainer: React.FC<TransactionNetworkContainerProps> = ({
  transactions,
  predictions,
  loading = false,
  error = null,
  onRetry,
  heightClass = 'h-[470px]',
  headerAction,
  workspaceMode = false,
  externalSelection = null,
  onFilteredDataChange,
}) => {
  const [webglAvailable] = useState<boolean>(() => detectWebGLSupport());
  const [webglCrashed, setWebglCrashed] = useState<boolean>(false);
  const [renderMode, setRenderMode] = useState<'3d' | '2d'>(() =>
    detectWebGLSupport() ? '3d' : '2d'
  );
  const [reducedMotion, setReducedMotion] = useState<boolean>(() =>
    typeof window !== 'undefined' &&
    Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)
  );

  // Graph data mode & filter controls
  const [dataSourceMode, setDataSourceMode] = useState<'live' | 'synthetic'>('live');
  const [filtersOpen, setFiltersOpen] = useState<boolean>(workspaceMode);
  const [riskFilter, setRiskFilter] = useState<RiskFilterOption>('ALL');
  const [entityTypeFilter, setEntityTypeFilter] = useState<EntityTypeFilter>('ALL');
  const [txStatusFilter, setTxStatusFilter] = useState<string>('ALL');
  const [minAmountInput, setMinAmountInput] = useState<string>('');
  const [maxAmountInput, setMaxAmountInput] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');

  // Node, edge & camera state
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [hoveredEdgeId, setHoveredEdgeId] = useState<string | null>(null);
  const [resetTrigger, setResetTrigger] = useState<number>(0);
  const [zoomTrigger, setZoomTrigger] = useState<{ seq: number; factor: number }>({
    seq: 0,
    factor: 1,
  });
  const [zoom2DScale, setZoom2DScale] = useState<number>(1);
  const [focusTarget, setFocusTarget] = useState<{
    seq: number;
    position: [number, number, number];
  } | null>(null);

  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    if (!mq) return;
    const listener = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener?.('change', listener);
    return () => mq.removeEventListener?.('change', listener);
  }, []);

  useEffect(() => {
    if (!externalSelection || externalSelection.seq <= 0) return;
    if (externalSelection.edgeId !== undefined) {
      setSelectedEdgeId(externalSelection.edgeId);
      setSelectedNodeId(null);
    } else if (externalSelection.nodeId !== undefined) {
      setSelectedNodeId(externalSelection.nodeId);
      setSelectedEdgeId(null);
    }
  }, [externalSelection]);

  const liveGraph = useMemo(
    () => buildLiveNetworkGraph(transactions, predictions),
    [transactions, predictions]
  );

  const syntheticGraph = useMemo(() => buildSyntheticSampleNetwork(), []);
  const activeGraph = dataSourceMode === 'synthetic' ? syntheticGraph : liveGraph;

  const availableTxStatuses = useMemo(() => {
    const set = new Set<string>();
    activeGraph.edges.forEach((e) => {
      if (e.transactionStatus) set.add(e.transactionStatus.toUpperCase());
    });
    return Array.from(set).sort();
  }, [activeGraph.edges]);

  const nodeMap = useMemo(() => {
    const map = new Map<string, GraphNode>();
    activeGraph.nodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [activeGraph.nodes]);

  // Pure in-memory filtering across actual graph records without unmounting WebGL canvas
  const filteredGraph = useMemo(() => {
    const parsedMin = minAmountInput.trim() ? parseFloat(minAmountInput) : null;
    const parsedMax = maxAmountInput.trim() ? parseFloat(maxAmountInput) : null;
    const minVal = parsedMin !== null && Number.isFinite(parsedMin) ? parsedMin : null;
    const maxVal = parsedMax !== null && Number.isFinite(parsedMax) ? parsedMax : null;
    const q = searchQuery.trim().toLowerCase();

    const matchRisk = (status: EdgeStatus) => {
      if (riskFilter === 'ALL') return true;
      if (riskFilter === 'FRAUD_HIGH') return status === 'FRAUD' || status === 'HIGH_RISK';
      if (riskFilter === 'FRAUD') return status === 'FRAUD';
      if (riskFilter === 'HIGH_RISK') return status === 'HIGH_RISK';
      if (riskFilter === 'MEDIUM') return status === 'MEDIUM_RISK';
      if (riskFilter === 'UNSCORED') return status === 'UNSCORED';
      return status === 'GENUINE';
    };

    const matchEntityType = (e: GraphEdge) => {
      if (entityTypeFilter === 'ALL') return true;
      const src = nodeMap.get(e.source);
      const dst = nodeMap.get(e.target);
      const roleMatch = (role: NodeRole | undefined) => {
        if (!role) return false;
        if (entityTypeFilter === 'SENDER') return role === 'SENDER';
        if (entityTypeFilter === 'MERCHANT') return role === 'MERCHANT';
        return role === 'RECEIVER' || role === 'MULE_SUSPECT';
      };
      return roleMatch(src?.role) || roleMatch(dst?.role);
    };

    const matchSearch = (e: GraphEdge) => {
      if (!q) return true;
      if (e.transactionId.toLowerCase().includes(q)) return true;
      const src = nodeMap.get(e.source);
      const dst = nodeMap.get(e.target);
      if (src && (src.label.toLowerCase().includes(q) || src.id.toLowerCase().includes(q))) {
        return true;
      }
      if (dst && (dst.label.toLowerCase().includes(q) || dst.id.toLowerCase().includes(q))) {
        return true;
      }
      return false;
    };

    const noFilters =
      riskFilter === 'ALL' &&
      entityTypeFilter === 'ALL' &&
      txStatusFilter === 'ALL' &&
      minVal === null &&
      maxVal === null &&
      !q;

    if (noFilters) return activeGraph;

    const matchedEdges = activeGraph.edges.filter((e) => {
      if (!matchRisk(e.edgeStatus)) return false;
      if (!matchEntityType(e)) return false;
      if (
        txStatusFilter !== 'ALL' &&
        (e.transactionStatus || 'COMPLETED').toUpperCase() !== txStatusFilter
      ) {
        return false;
      }
      if (minVal !== null && e.amount < minVal) return false;
      if (maxVal !== null && e.amount > maxVal) return false;
      if (!matchSearch(e)) return false;
      return true;
    });

    const involvedIds = new Set<string>();
    matchedEdges.forEach((e) => {
      involvedIds.add(e.source);
      involvedIds.add(e.target);
    });

    const matchedNodes = activeGraph.nodes.filter((n) => involvedIds.has(n.id));
    const summary = computeNetworkSummary(matchedNodes, matchedEdges, {
      unmatchedPredictionCount: activeGraph.summary.unmatchedPredictionCount,
      duplicatePredictionTransactions: activeGraph.summary.duplicatePredictionTransactions,
      missingEndpointEdgeCount: activeGraph.summary.missingEndpointEdgeCount,
    });

    return {
      ...activeGraph,
      nodes: matchedNodes,
      edges: matchedEdges,
      summary,
    };
  }, [
    activeGraph,
    nodeMap,
    riskFilter,
    entityTypeFilter,
    txStatusFilter,
    minAmountInput,
    maxAmountInput,
    searchQuery,
  ]);

  useEffect(() => {
    onFilteredDataChange?.(filteredGraph.edges, filteredGraph.nodes, activeGraph.isSyntheticSample);
  }, [filteredGraph.edges, filteredGraph.nodes, activeGraph.isSyntheticSample, onFilteredDataChange]);

  const activeFilterCount = useMemo(() => {
    let count = 0;
    if (riskFilter !== 'ALL') count += 1;
    if (entityTypeFilter !== 'ALL') count += 1;
    if (txStatusFilter !== 'ALL') count += 1;
    if (minAmountInput.trim()) count += 1;
    if (maxAmountInput.trim()) count += 1;
    if (searchQuery.trim()) count += 1;
    return count;
  }, [
    riskFilter,
    entityTypeFilter,
    txStatusFilter,
    minAmountInput,
    maxAmountInput,
    searchQuery,
  ]);

  const clearAllFilters = () => {
    setRiskFilter('ALL');
    setEntityTypeFilter('ALL');
    setTxStatusFilter('ALL');
    setMinAmountInput('');
    setMaxAmountInput('');
    setSearchQuery('');
    setSelectedNodeId(null);
    setSelectedEdgeId(null);
  };

  const selectedNode: GraphNode | null = useMemo(
    () => filteredGraph.nodes.find((n) => n.id === selectedNodeId) || null,
    [filteredGraph.nodes, selectedNodeId]
  );

  const hoveredNode: GraphNode | null = useMemo(
    () => filteredGraph.nodes.find((n) => n.id === hoveredNodeId) || null,
    [filteredGraph.nodes, hoveredNodeId]
  );

  const selectedEdge: GraphEdge | null = useMemo(
    () => filteredGraph.edges.find((e) => e.id === selectedEdgeId) || null,
    [filteredGraph.edges, selectedEdgeId]
  );

  const hoveredEdge: GraphEdge | null = useMemo(
    () => filteredGraph.edges.find((e) => e.id === hoveredEdgeId) || null,
    [filteredGraph.edges, hoveredEdgeId]
  );

  const handleSelectNode = (nodeId: string | null) => {
    setSelectedNodeId(nodeId);
    if (nodeId) setSelectedEdgeId(null);
  };

  const handleSelectEdge = (edgeId: string | null) => {
    setSelectedEdgeId(edgeId);
    if (edgeId) setSelectedNodeId(null);
  };

  const handleCycleNode = (dir: 1 | -1) => {
    if (filteredGraph.nodes.length === 0) return;
    setSelectedEdgeId(null);
    if (!selectedNodeId) {
      setSelectedNodeId(filteredGraph.nodes[0].id);
      return;
    }
    const idx = filteredGraph.nodes.findIndex((n) => n.id === selectedNodeId);
    const nextIdx = (idx + dir + filteredGraph.nodes.length) % filteredGraph.nodes.length;
    setSelectedNodeId(filteredGraph.nodes[nextIdx].id);
  };

  const handleFocusSelected = () => {
    if (!selectedNode) return;
    setFocusTarget((prev) => ({
      seq: (prev?.seq || 0) + 1,
      position: selectedNode.position,
    }));
  };

  const handleZoom = (direction: 'in' | 'out') => {
    if (canRender3D) {
      const factor = direction === 'in' ? 0.78 : 1.28;
      setZoomTrigger((prev) => ({ seq: prev.seq + 1, factor }));
    } else {
      setZoom2DScale((prev) =>
        direction === 'in' ? Math.min(2.2, prev + 0.25) : Math.max(0.7, prev - 0.25)
      );
    }
  };

  const canRender3D = renderMode === '3d' && webglAvailable && !webglCrashed;
  const s = filteredGraph.summary;
  const inspectorOpen = Boolean(selectedNode || selectedEdge);

  return (
    <section
      className="rounded-sm border border-[#243C52] bg-[#102438]/90 backdrop-blur-xs shadow-lg overflow-hidden"
      aria-label="Interactive UPI Transaction Network Visualization"
    >
      {/* Top Toolbar */}
      <div className="px-4 py-3 border-b border-[#243C52] bg-[#0B1B2B]/90 flex flex-col xl:flex-row xl:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded-sm bg-[#00BFA5]/15 border border-[#00BFA5]/40 flex items-center justify-center text-[#00BFA5]">
              <Network className="w-4 h-4" aria-hidden="true" />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-heading font-bold text-[#EAF0F5] tracking-wide">
                  3D UPI Transaction Network
                </h2>
                {activeGraph.isSyntheticSample ? (
                  <span className="px-2 py-0.5 rounded-xs text-[9px] font-mono font-bold uppercase bg-[#F0A44B]/15 text-[#F0A44B] border border-[#F0A44B]/40">
                    SYNTHETIC SAMPLE TOPOLOGY
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded-xs text-[9px] font-mono font-bold uppercase bg-[#00BFA5]/15 text-[#00BFA5] border border-[#00BFA5]/40">
                    LIVE POSTGRESQL GRAPH
                  </span>
                )}
              </div>
              <p className="text-[11px] text-[#8FA3B8]">
                Live transaction-level connections, entity relationships and fraud-risk visualization.
                <span className="font-mono text-[10px] text-[#8FA3B8]/80 ml-1.5">
                  · Click nodes or edges to inspect
                  {filteredGraph.truncatedForPerformance ? ' (Capped for 60fps)' : ''}
                </span>
              </p>
            </div>
          </div>
        </div>

        {/* Interactive Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-sm border border-[#243C52] bg-[#071321] p-0.5 text-[10px] font-mono">
            <button
              type="button"
              onClick={() => {
                setDataSourceMode('live');
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              className={`px-2.5 py-1 rounded-xs flex items-center gap-1 transition ${
                dataSourceMode === 'live'
                  ? 'bg-[#00BFA5] text-[#071321] font-semibold'
                  : 'text-[#8FA3B8] hover:text-[#EAF0F5]'
              }`}
            >
              <Database className="w-3 h-3" aria-hidden="true" />
              Live DB ({liveGraph.nodes.length})
            </button>
            <button
              type="button"
              onClick={() => {
                setDataSourceMode('synthetic');
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              className={`px-2.5 py-1 rounded-xs flex items-center gap-1 transition ${
                dataSourceMode === 'synthetic'
                  ? 'bg-[#F0A44B] text-[#071321] font-semibold'
                  : 'text-[#8FA3B8] hover:text-[#EAF0F5]'
              }`}
            >
              <Sparkles className="w-3 h-3" aria-hidden="true" />
              Sample Topology
            </button>
          </div>

          <div className="flex items-center gap-1 rounded-sm border border-[#243C52] bg-[#071321] px-2 py-1 text-[10px] font-mono">
            <Filter className="w-3 h-3 text-[#8FA3B8]" aria-hidden="true" />
            <select
              aria-label="Filter network by transaction status"
              value={riskFilter}
              onChange={(e) => {
                setRiskFilter(e.target.value as RiskFilterOption);
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              className="bg-transparent text-[#EAF0F5] focus:outline-none cursor-pointer"
            >
              <option value="ALL" className="bg-[#0B1B2B]">
                All Transactions
              </option>
              <option value="FRAUD_HIGH" className="bg-[#0B1B2B]">
                Fraud / High-Risk Edges
              </option>
              <option value="FRAUD" className="bg-[#0B1B2B]">
                Fraud Only
              </option>
              <option value="HIGH_RISK" className="bg-[#0B1B2B]">
                High-Risk Only
              </option>
              <option value="MEDIUM" className="bg-[#0B1B2B]">
                Medium-Risk Edges
              </option>
              <option value="GENUINE" className="bg-[#0B1B2B]">
                Genuine Edges
              </option>
              <option value="UNSCORED" className="bg-[#0B1B2B]">
                Unscored Edges
              </option>
            </select>
          </div>

          <button
            type="button"
            onClick={() => setFiltersOpen((prev) => !prev)}
            aria-expanded={filtersOpen}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border text-[10px] font-mono transition ${
              filtersOpen || activeFilterCount > 0
                ? 'border-[#22B8CF] bg-[#22B8CF]/15 text-[#22B8CF]'
                : 'border-[#243C52] bg-[#142B40] text-[#EAF0F5] hover:border-[#22B8CF]'
            }`}
          >
            <Search className="w-3 h-3" aria-hidden="true" />
            Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ''}
          </button>

          <div className="flex items-center rounded-sm border border-[#243C52] bg-[#071321] text-[10px] font-mono">
            <button
              type="button"
              onClick={() => handleCycleNode(-1)}
              className="px-2 py-1 text-[#8FA3B8] hover:text-[#00BFA5] transition"
              aria-label="Select previous network node"
            >
              Prev
            </button>
            <span className="text-[#243C52]">|</span>
            <button
              type="button"
              onClick={() => handleCycleNode(1)}
              className="px-2 py-1 text-[#8FA3B8] hover:text-[#00BFA5] transition"
              aria-label="Select next network node"
            >
              Next Node
            </button>
          </div>

          <div className="flex items-center rounded-sm border border-[#243C52] bg-[#071321] text-[10px] font-mono">
            <button
              type="button"
              onClick={() => handleZoom('in')}
              className="p-1.5 text-[#8FA3B8] hover:text-[#00BFA5] transition"
              aria-label="Zoom in network"
              title="Zoom In"
            >
              <ZoomIn className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <span className="text-[#243C52]">|</span>
            <button
              type="button"
              onClick={() => handleZoom('out')}
              className="p-1.5 text-[#8FA3B8] hover:text-[#00BFA5] transition"
              aria-label="Zoom out network"
              title="Zoom Out"
            >
              <ZoomOut className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </div>

          {selectedNode && canRender3D && (
            <button
              type="button"
              onClick={handleFocusSelected}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-[#22B8CF]/50 bg-[#22B8CF]/15 text-[10px] font-mono text-[#22B8CF] hover:bg-[#22B8CF]/25 transition"
            >
              <Crosshair className="w-3 h-3" aria-hidden="true" />
              Focus Entity
            </button>
          )}

          <button
            type="button"
            onClick={() => setRenderMode((m) => (m === '3d' ? '2d' : '3d'))}
            disabled={!webglAvailable || webglCrashed}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-[#243C52] bg-[#142B40] text-[10px] font-mono text-[#EAF0F5] hover:border-[#00BFA5] disabled:opacity-50 transition"
          >
            {canRender3D ? (
              <GitBranch className="w-3 h-3 text-[#22B8CF]" aria-hidden="true" />
            ) : (
              <Box className="w-3 h-3 text-[#00BFA5]" aria-hidden="true" />
            )}
            {canRender3D ? '2D Fallback' : '3D WebGL'}
          </button>

          <button
            type="button"
            onClick={() => {
              setResetTrigger((c) => c + 1);
              setZoom2DScale(1);
              setFocusTarget(null);
              setSelectedNodeId(null);
              setSelectedEdgeId(null);
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-sm border border-[#243C52] bg-[#142B40] text-[10px] font-mono text-[#EAF0F5] hover:border-[#00BFA5] hover:text-[#00BFA5] transition"
          >
            <RotateCcw className="w-3 h-3" aria-hidden="true" />
            Reset Camera
          </button>

          {headerAction}
        </div>
      </div>

      {/* Advanced Graph Filter Bar */}
      {filtersOpen && (
        <div
          className="px-4 py-3 border-b border-[#243C52] bg-[#0B1B2B]/70 space-y-2.5"
          aria-label="Advanced graph filters"
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-2.5 text-xs font-mono">
            <div className="lg:col-span-2 relative">
              <Search
                className="w-3.5 h-3.5 text-[#8FA3B8] absolute left-2.5 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="text"
                aria-label="Search transaction ID or entity identifier"
                placeholder="Search TxID or Entity ID..."
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setSelectedNodeId(null);
                  setSelectedEdgeId(null);
                }}
                className="w-full bg-[#071321] border border-[#243C52] rounded-sm pl-8 pr-2.5 py-1.5 text-[11px] text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:outline-none focus:border-[#22B8CF]"
              />
            </div>

            <select
              aria-label="Filter by entity type"
              value={entityTypeFilter}
              onChange={(e) => {
                setEntityTypeFilter(e.target.value as EntityTypeFilter);
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              className="bg-[#071321] border border-[#243C52] rounded-sm px-2.5 py-1.5 text-[11px] text-[#EAF0F5] focus:outline-none focus:border-[#22B8CF]"
            >
              <option value="ALL">All Entity Types</option>
              <option value="SENDER">Sender Entities</option>
              <option value="RECEIVER">Receiver Entities</option>
              <option value="MERCHANT">Merchant Entities</option>
            </select>

            <select
              aria-label="Filter by transaction status"
              value={txStatusFilter}
              onChange={(e) => {
                setTxStatusFilter(e.target.value);
                setSelectedNodeId(null);
                setSelectedEdgeId(null);
              }}
              className="bg-[#071321] border border-[#243C52] rounded-sm px-2.5 py-1.5 text-[11px] text-[#EAF0F5] focus:outline-none focus:border-[#22B8CF]"
            >
              <option value="ALL">All Tx Statuses</option>
              {availableTxStatuses.map((st) => (
                <option key={st} value={st}>
                  {st}
                </option>
              ))}
            </select>

            <input
              type="number"
              min={0}
              step="any"
              aria-label="Minimum transaction amount"
              placeholder="Min ₹ Amount"
              value={minAmountInput}
              onChange={(e) => setMinAmountInput(e.target.value)}
              className="bg-[#071321] border border-[#243C52] rounded-sm px-2.5 py-1.5 text-[11px] text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:outline-none focus:border-[#22B8CF]"
            />

            <input
              type="number"
              min={0}
              step="any"
              aria-label="Maximum transaction amount"
              placeholder="Max ₹ Amount"
              value={maxAmountInput}
              onChange={(e) => setMaxAmountInput(e.target.value)}
              className="bg-[#071321] border border-[#243C52] rounded-sm px-2.5 py-1.5 text-[11px] text-[#EAF0F5] placeholder-[#8FA3B8]/60 focus:outline-none focus:border-[#22B8CF]"
            />
          </div>

          {activeFilterCount > 0 && (
            <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono">
              <div className="flex flex-wrap items-center gap-1.5 text-[#22B8CF]">
                <span className="text-[#8FA3B8] uppercase">Active Filters ({activeFilterCount}):</span>
                {riskFilter !== 'ALL' && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Risk: {riskFilter}
                  </span>
                )}
                {entityTypeFilter !== 'ALL' && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Entity: {entityTypeFilter}
                  </span>
                )}
                {txStatusFilter !== 'ALL' && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Status: {txStatusFilter}
                  </span>
                )}
                {minAmountInput.trim() && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Min: ₹{minAmountInput}
                  </span>
                )}
                {maxAmountInput.trim() && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Max: ₹{maxAmountInput}
                  </span>
                )}
                {searchQuery.trim() && (
                  <span className="px-2 py-0.5 rounded-xs bg-[#142B40] border border-[#243C52]">
                    Search: &ldquo;{searchQuery}&rdquo;
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={clearAllFilters}
                className="px-2.5 py-1 rounded-xs border border-[#EF5350]/40 bg-[#EF5350]/10 text-[#EF5350] hover:bg-[#EF5350]/20 transition"
              >
                Clear All Filters
              </button>
            </div>
          )}
        </div>
      )}

      {/* PHASE 5: GRAPH-BACKED NETWORK SUMMARY BAR */}
      <div
        className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-px bg-[#243C52] border-b border-[#243C52] font-mono"
        aria-label="Transaction network integrity summary"
      >
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Total Entities</span>
          <span className="text-sm font-bold text-[#EAF0F5]">{s.totalEntities}</span>
          <span className="text-[9px] text-[#8FA3B8] block">{s.genuineEntities} genuine</span>
        </div>
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Transaction Edges</span>
          <span className="text-sm font-bold text-[#EAF0F5]">{s.totalEdges}</span>
          <span className="text-[9px] text-[#8FA3B8] block">unique txns in view</span>
        </div>
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Genuine Txns</span>
          <span className="text-sm font-bold text-[#00BFA5]">{s.genuineEdges}</span>
          <span className="text-[9px] text-[#8FA3B8] block">
            {s.totalEdges > 0 ? `${((s.genuineEdges / s.totalEdges) * 100).toFixed(1)}%` : '0.0%'} of edges
          </span>
        </div>
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Predicted Fraud</span>
          <span className="text-sm font-bold text-[#EF5350]">{s.fraudEdges}</span>
          <span className="text-[9px] text-[#EF5350]/90 block">
            {s.fraudPrevalencePct.toFixed(2)}% graph fraud
          </span>
        </div>
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Unscored Txns</span>
          <span className="text-sm font-bold text-slate-300">{s.unscoredEdges}</span>
          <span className="text-[9px] text-[#8FA3B8] block">no prediction record</span>
        </div>
        <div className="bg-[#0B1B2B] px-3.5 py-2.5">
          <span className="text-[9px] uppercase text-[#8FA3B8] block">Suspicious Entities</span>
          <span className="text-sm font-bold text-[#F0A44B]">{s.suspiciousEntities}</span>
          <span className="text-[9px] text-[#8FA3B8] block">
            {s.highRiskEntities} high · {s.fraudAssociatedEntities} fraud-assoc
          </span>
        </div>
      </div>

      {/* Main Viewport + Entity/Edge Intelligence Inspector Split */}
      <div className="grid grid-cols-1 lg:grid-cols-12 relative">
        <div
          className={`${
            inspectorOpen ? 'lg:col-span-8' : 'lg:col-span-12'
          } relative ${heightClass} bg-[#071321]`}
        >
          {loading && !activeGraph.isSyntheticSample && activeGraph.nodes.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center gap-4 p-6">
              <div className="w-full max-w-md space-y-2.5">
                <Skeleton className="h-3 w-3/4 mx-auto" />
                <Skeleton className="h-3 w-1/2 mx-auto" />
              </div>
              <LoadingSpinner message="Building audited UPI transaction topology from PostgreSQL..." />
            </div>
          ) : error && !activeGraph.isSyntheticSample ? (
            <div className="h-full flex flex-col items-center justify-center p-6 text-center space-y-4">
              <div className="w-full max-w-lg text-left">
                <ErrorBanner message={error} onRetry={onRetry} />
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2">
                {onRetry && (
                  <button
                    type="button"
                    onClick={onRetry}
                    className="px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-mono text-xs font-semibold hover:opacity-90 transition"
                  >
                    Retry PostgreSQL Graph
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setDataSourceMode('synthetic');
                    setSelectedNodeId(null);
                    setSelectedEdgeId(null);
                  }}
                  className="px-3 py-1.5 rounded-sm border border-[#243C52] bg-[#142B40] text-[#EAF0F5] font-mono text-xs hover:border-[#F0A44B] transition"
                >
                  View Sample Topology
                </button>
              </div>
            </div>
          ) : filteredGraph.nodes.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center p-6 text-center space-y-3">
              <AlertTriangle className="w-8 h-8 text-[#F0A44B]" aria-hidden="true" />
              <div>
                <p className="text-sm font-semibold text-[#EAF0F5]">
                  No Network Nodes Match Current Filter
                </p>
                <p className="text-xs text-[#8FA3B8] mt-1 max-w-md">
                  {liveGraph.nodes.length === 0
                    ? 'No transaction records exist in PostgreSQL for your permitted scope.'
                    : 'Try clearing active graph filters to inspect all transactions and entities.'}
                </p>
              </div>
              <div className="flex flex-wrap justify-center gap-2">
                {activeFilterCount > 0 && (
                  <button
                    type="button"
                    onClick={clearAllFilters}
                    className="px-3 py-1.5 rounded-sm bg-[#00BFA5] text-[#071321] font-mono text-xs font-semibold"
                  >
                    Clear All Filters
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setDataSourceMode('synthetic');
                    clearAllFilters();
                  }}
                  className="px-3 py-1.5 rounded-sm border border-[#243C52] bg-[#142B40] text-[#EAF0F5] font-mono text-xs hover:border-[#F0A44B]"
                >
                  View Synthetic Sample Topology
                </button>
              </div>
            </div>
          ) : canRender3D ? (
            <WebGLErrorBoundary onCatch={() => setWebglCrashed(true)}>
              <Suspense
                fallback={
                  <div className="h-full flex items-center justify-center">
                    <LoadingSpinner message="Initializing Three.js WebGL Network Engine..." />
                  </div>
                }
              >
                <LazyTransactionNetwork3D
                  nodes={filteredGraph.nodes}
                  edges={filteredGraph.edges}
                  selectedNodeId={selectedNodeId}
                  hoveredNodeId={hoveredNodeId}
                  selectedEdgeId={selectedEdgeId}
                  hoveredEdgeId={hoveredEdgeId}
                  onSelectNode={handleSelectNode}
                  onHoverNode={setHoveredNodeId}
                  onSelectEdge={handleSelectEdge}
                  onHoverEdge={setHoveredEdgeId}
                  resetTrigger={resetTrigger}
                  zoomTrigger={zoomTrigger}
                  focusTarget={focusTarget}
                  reducedMotion={reducedMotion}
                />
              </Suspense>
            </WebGLErrorBoundary>
          ) : (
            <TransactionNetwork2DFallback
              nodes={filteredGraph.nodes}
              edges={filteredGraph.edges}
              selectedNodeId={selectedNodeId}
              selectedEdgeId={selectedEdgeId}
              onSelectNode={handleSelectNode}
              onSelectEdge={handleSelectEdge}
              zoomScale={zoom2DScale}
              reason={
                !webglAvailable
                  ? 'WebGL unavailable on this browser/device'
                  : webglCrashed
                  ? 'WebGL context fallback triggered'
                  : 'User selected 2D vector mode'
              }
            />
          )}

          {/* Legend HUD Overlay */}
          <div className="pointer-events-none absolute bottom-3 left-3 right-3 sm:right-auto flex flex-wrap items-center gap-x-3 gap-y-1 rounded-sm border border-[#243C52] bg-[#0B1B2B]/90 px-3 py-1.5 text-[10px] font-mono backdrop-blur-xs">
            <span className="flex items-center gap-1.5 text-[#00BFA5]">
              <span className="w-2 h-2 rounded-full bg-[#00BFA5]" /> Genuine
            </span>
            <span className="flex items-center gap-1.5 text-[#F0A44B]">
              <span className="w-2 h-2 rounded-full bg-[#F0A44B]" /> Medium / Risk-Assoc
            </span>
            <span className="flex items-center gap-1.5 text-orange-400">
              <span className="w-2 h-2 rounded-full bg-orange-500" /> High / Fraud-Assoc
            </span>
            <span className="flex items-center gap-1.5 text-[#EF5350]">
              <span className="w-2 h-2 rotate-45 bg-[#EF5350]" /> Fraud / High-Risk Entity
            </span>
            <span className="flex items-center gap-1.5 text-slate-400">
              <span className="w-2 h-2 rounded-full bg-slate-500" /> Unscored
            </span>
          </div>

          {/* Data Integrity Notice Pill */}
          <div className="pointer-events-none absolute top-3 left-3 max-w-[calc(100%-1.5rem)] sm:max-w-lg rounded-sm border border-[#243C52] bg-[#0B1B2B]/90 px-2.5 py-1 text-[10px] font-mono text-[#8FA3B8] backdrop-blur-xs">
            {filteredGraph.dataSourceNote}
          </div>

          {/* Hovered Node or Edge HUD */}
          {hoveredNode ? (
            <div className="hidden sm:block pointer-events-none absolute top-3 right-3 z-10 rounded-sm border border-[#00BFA5]/50 bg-[#0B1B2B]/95 px-3 py-2 shadow-lg backdrop-blur-xs font-mono text-[10px] space-y-0.5 max-w-[240px]">
              <div className="flex items-center gap-2">
                <span className="font-bold text-[#EAF0F5] truncate">{hoveredNode.label}</span>
                <span
                  className={`px-1.5 py-0.2 rounded-xs border text-[9px] ${entityClassStyles(
                    hoveredNode.entityClassification
                  )}`}
                >
                  {hoveredNode.entityClassification}
                </span>
              </div>
              <div className="text-[#8FA3B8]">
                {hoveredNode.genuineCount} genuine · {hoveredNode.fraudCount} fraud ·{' '}
                {hoveredNode.unscoredCount} unscored
              </div>
            </div>
          ) : hoveredEdge ? (
            <div className="hidden sm:block pointer-events-none absolute top-3 right-3 z-10 rounded-sm border border-[#22B8CF]/50 bg-[#0B1B2B]/95 px-3 py-2 shadow-lg backdrop-blur-xs font-mono text-[10px] space-y-0.5 max-w-[250px]">
              <div className="flex items-center justify-between gap-2">
                <span className="font-bold text-[#EAF0F5] truncate">{hoveredEdge.transactionId}</span>
                <span className="text-[#22B8CF]">{hoveredEdge.edgeStatus}</span>
              </div>
              <div className="text-[#8FA3B8]">
                ₹{hoveredEdge.amount.toLocaleString()} ·{' '}
                {hoveredEdge.calibratedProbability !== null
                  ? `${(hoveredEdge.calibratedProbability * 100).toFixed(2)}% prob`
                  : 'Unscored'}
              </div>
            </div>
          ) : null}
        </div>

        {/* Selected Entity OR Edge Intelligence Panel */}
        {selectedNode ? (
          <div className="lg:col-span-4">
            <EntityIntelligencePanel
              node={selectedNode}
              edges={filteredGraph.edges}
              allNodes={filteredGraph.nodes}
              isSyntheticSample={activeGraph.isSyntheticSample}
              onSelectEntity={(id) => handleSelectNode(id)}
              onSelectEdge={(edgeId) => handleSelectEdge(edgeId)}
              onFocusNode={handleFocusSelected}
              onClose={() => setSelectedNodeId(null)}
            />
          </div>
        ) : selectedEdge ? (
          <div className="lg:col-span-4">
            <EdgeIntelligencePanel
              edge={selectedEdge}
              sourceNode={nodeMap.get(selectedEdge.source)}
              targetNode={nodeMap.get(selectedEdge.target)}
              isSyntheticSample={activeGraph.isSyntheticSample}
              onSelectEntity={(id) => handleSelectNode(id)}
              onClose={() => setSelectedEdgeId(null)}
            />
          </div>
        ) : null}
      </div>
    </section>
  );
};
