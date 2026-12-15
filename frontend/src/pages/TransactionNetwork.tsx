import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, GitBranch, Info, RefreshCw, ShieldAlert } from 'lucide-react';
import { useNavigate } from 'react-router-dom';

import { extractErrorMessage } from '../services/api';
import { predictionHistoryService } from '../services/predictionHistoryService';
import { transactionService } from '../services/transactionService';
import type { PredictionResponseItem, TransactionResponseItem } from '../types/api';
import type { GraphEdge, GraphNode } from '../utils/networkGraphBuilder';
import { Badge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { useToast } from '../components/common/ToastProvider';
import type { ExternalGraphSelection } from '../components/network/TransactionNetworkContainer';
import { TransactionNetworkPanel } from '../components/network/TransactionNetworkPanel';

const EDGES_PER_PAGE = 10;

function edgeStatusBadge(status: GraphEdge['edgeStatus']) {
  if (status === 'FRAUD') return 'FRAUD';
  if (status === 'HIGH_RISK') return 'HIGH';
  if (status === 'MEDIUM_RISK') return 'MEDIUM';
  if (status === 'UNSCORED') return 'default';
  return 'GENUINE';
}

export const TransactionNetwork: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const graphAnchorRef = useRef<HTMLDivElement | null>(null);

  const [transactions, setTransactions] = useState<TransactionResponseItem[]>([]);
  const [predictions, setPredictions] = useState<PredictionResponseItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Synced filtered graph snapshot & external inspection selection
  const [filteredEdges, setFilteredEdges] = useState<GraphEdge[]>([]);
  const [filteredNodes, setFilteredNodes] = useState<GraphNode[]>([]);
  const [isSyntheticActive, setIsSyntheticActive] = useState<boolean>(false);
  const [externalSelection, setExternalSelection] = useState<ExternalGraphSelection | null>(null);
  const [edgePage, setEdgePage] = useState<number>(1);

  const fetchGraphRecords = useCallback(async () => {
    const [txnsRes, predsRes] = await Promise.all([
      transactionService.listTransactions({ limit: 100 }),
      predictionHistoryService.listRecentPredictionsPaged(500),
    ]);
    return { txns: txnsRes.transactions, preds: predsRes.predictions };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const init = async () => {
      try {
        const { txns, preds } = await fetchGraphRecords();
        if (!cancelled) {
          setTransactions(txns);
          setPredictions(preds);
          setError(null);
        }
      } catch (err: unknown) {
        if (!cancelled) {
          setError(
            extractErrorMessage(err) || 'Failed to load transaction network from PostgreSQL.'
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };
    void init();
    return () => {
      cancelled = true;
    };
  }, [fetchGraphRecords]);

  const handleManualRefresh = async () => {
    try {
      setLoading(true);
      setError(null);
      const { txns, preds } = await fetchGraphRecords();
      setTransactions(txns);
      setPredictions(preds);
      toast.info('Transaction network topology synchronized with PostgreSQL.');
    } catch (err: unknown) {
      const msg = extractErrorMessage(err) || 'Failed to refresh transaction network.';
      setError(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const handleFilteredDataChange = useCallback(
    (edges: GraphEdge[], nodes: GraphNode[], isSynthetic: boolean) => {
      setFilteredEdges(edges);
      setFilteredNodes(nodes);
      setIsSyntheticActive(isSynthetic);
      setEdgePage(1);
    },
    []
  );

  const nodeById = useMemo(() => {
    const map = new Map<string, GraphNode>();
    filteredNodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [filteredNodes]);

  const totalEdgePages = Math.max(1, Math.ceil(filteredEdges.length / EDGES_PER_PAGE));
  const safeEdgePage = Math.min(edgePage, totalEdgePages);
  const paginatedEdges = useMemo(() => {
    const start = (safeEdgePage - 1) * EDGES_PER_PAGE;
    return filteredEdges.slice(start, start + EDGES_PER_PAGE);
  }, [filteredEdges, safeEdgePage]);

  const selectEdgeFromLedger = (edgeId: string) => {
    setExternalSelection((prev) => ({
      edgeId,
      seq: (prev?.seq || 0) + 1,
    }));
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    graphAnchorRef.current?.scrollIntoView({
      behavior: reduced ? 'auto' : 'smooth',
      block: 'start',
    });
  };

  const selectEntityFromLedger = (nodeId: string) => {
    setExternalSelection((prev) => ({
      nodeId,
      seq: (prev?.seq || 0) + 1,
    }));
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    graphAnchorRef.current?.scrollIntoView({
      behavior: reduced ? 'auto' : 'smooth',
      block: 'start',
    });
  };

  const edgeColumns: DataTableColumn<GraphEdge>[] = [
    {
      key: 'transactionId',
      header: 'Transaction ID',
      render: (e) => (
        <span className="font-mono font-semibold text-cyan">{e.transactionId}</span>
      ),
    },
    {
      key: 'sender',
      header: 'Sender Entity',
      render: (e) => {
        const src = nodeById.get(e.source);
        return (
          <button
            type="button"
            onClick={(ev) => {
              ev.stopPropagation();
              selectEntityFromLedger(e.source);
            }}
            className="font-mono text-xs text-teal hover:underline text-left truncate max-w-[170px] block"
          >
            {src?.label || e.source}
          </button>
        );
      },
    },
    {
      key: 'receiver',
      header: 'Receiver / Merchant',
      render: (e) => {
        const dst = nodeById.get(e.target);
        return (
          <button
            type="button"
            onClick={(ev) => {
              ev.stopPropagation();
              selectEntityFromLedger(e.target);
            }}
            className="font-mono text-xs text-text-primary hover:underline text-left truncate max-w-[170px] block"
          >
            {dst?.label || e.target}
          </button>
        );
      },
    },
    {
      key: 'amount',
      header: 'Amount',
      align: 'right',
      render: (e) => (
        <span className="font-mono font-medium text-text-primary">
          ₹{e.amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </span>
      ),
    },
    {
      key: 'prob',
      header: 'Model Prob.',
      align: 'right',
      render: (e) => (
        <span className="font-mono text-xs text-text-primary">
          {e.calibratedProbability !== null
            ? `${(e.calibratedProbability * 100).toFixed(2)}%`
            : 'Unscored'}
        </span>
      ),
    },
    {
      key: 'edgeStatus',
      header: 'Tx Risk',
      render: (e) => (
        <Badge
          variant={
            edgeStatusBadge(e.edgeStatus) as 'FRAUD' | 'HIGH' | 'MEDIUM' | 'GENUINE' | 'default'
          }
          label={e.edgeStatus}
        />
      ),
    },
    {
      key: 'txStatus',
      header: 'Tx Status',
      render: (e) => (
        <span className="font-mono text-[11px] text-text-secondary">
          {e.transactionStatus || 'COMPLETED'}
        </span>
      ),
    },
    {
      key: 'actions',
      header: 'Inspect',
      align: 'right',
      render: (e) => (
        <div className="flex items-center justify-end gap-1.5 whitespace-nowrap">
          <Button
            size="sm"
            variant="secondary"
            onClick={(ev) => {
              ev.stopPropagation();
              selectEdgeFromLedger(e.id);
            }}
          >
            Inspect Edge
          </Button>
          {!isSyntheticActive && (
            <Button
              size="sm"
              variant="outline"
              onClick={(ev) => {
                ev.stopPropagation();
                navigate(`/investigations/${encodeURIComponent(e.transactionId)}`);
              }}
            >
              Investigate
            </Button>
          )}
        </div>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Transaction Intelligence // Graph Investigation Workspace"
        title="3D UPI Transaction Network"
        description="Explore entity relationships, directed transaction flows, risk aggregations, and path anomalies across PostgreSQL graph records."
        breadcrumbs={[
          { label: 'Workspace', to: '/dashboard' },
          { label: 'Transaction Intelligence' },
          { label: 'Transaction Network' },
        ]}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="outline"
              size="sm"
              leftIcon={<ArrowLeft className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={() => navigate('/dashboard')}
            >
              Dashboard Overview
            </Button>
            <Button
              variant="secondary"
              size="sm"
              loading={loading}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={handleManualRefresh}
            >
              Refresh Graph
            </Button>
          </div>
        }
      />

      <div ref={graphAnchorRef} className="scroll-mt-24">
        <TransactionNetworkPanel
          transactions={transactions}
          predictions={predictions}
          loading={loading}
          error={error}
          onRetry={handleManualRefresh}
          heightClass="h-[460px] sm:h-[580px] lg:h-[620px]"
          workspaceMode
          externalSelection={externalSelection}
          onFilteredDataChange={handleFilteredDataChange}
        />
      </div>

      {/* Explicit Risk Semantics Legend */}
      <SectionCard
        eyebrow="Graph Analytics Semantics"
        title="Understanding Transaction Risk, Entity Risk & Model Probability"
        description="Clear visual separation prevents attributing entity-level risk flags onto individual legitimate payments."
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
            <span className="font-mono text-[10px] uppercase font-semibold text-cyan flex items-center gap-1.5">
              <GitBranch className="w-3.5 h-3.5" aria-hidden="true" />
              Transaction Risk (Edge Level)
            </span>
            <p className="text-text-secondary leading-relaxed">
              Directed edges (<code className="text-text-primary">Sender → Receiver</code>) are colored strictly from each transaction&apos;s own model prediction (<strong className="text-teal">Genuine</strong>, <strong className="text-amber">Medium</strong>, <strong className="text-text-primary">High</strong>, <strong className="text-fraud">Fraud</strong>, or <strong className="text-text-secondary">Unscored</strong>).
            </p>
          </div>

          <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
            <span className="font-mono text-[10px] uppercase font-semibold text-amber flex items-center gap-1.5">
              <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
              Entity Risk (Aggregated Node Level)
            </span>
            <p className="text-text-secondary leading-relaxed">
              Nodes aggregate across all edges touching that Sender, Receiver, or Merchant (<strong className="text-fraud">High-Risk</strong>, <strong className="text-amber">Fraud-Assoc</strong>, <strong className="text-amber">Risk-Assoc</strong>, <strong className="text-teal">Genuine</strong>). Entity risk summarizes exposure—it is not a transaction fraud probability.
            </p>
          </div>

          <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1.5">
            <span className="font-mono text-[10px] uppercase font-semibold text-teal flex items-center gap-1.5">
              <Info className="w-3.5 h-3.5" aria-hidden="true" />
              Model Probability (Platt Calibrated)
            </span>
            <p className="text-text-secondary leading-relaxed">
              Every scored transaction displays its calibrated <code className="text-text-primary">P(Fraud)</code> percentage alongside deployed thresholds (<code className="text-text-primary">t* = 0.1600</code> App-Only, <code className="text-text-primary">t* = 0.9500</code> Combined).
            </p>
          </div>
        </div>
      </SectionCard>

      {/* Filtered Graph Transactions & Path Ledger */}
      <SectionCard
        eyebrow="Interactive Path Ledger"
        title={`Filtered Graph Connections (${filteredEdges.length})`}
        description="Click any edge row below to highlight its path in the 3D/2D network or pivot to its full investigation case."
        noPadding
      >
        <DataTable
          columns={edgeColumns}
          data={paginatedEdges}
          keyExtractor={(e) => e.id}
          loading={loading && transactions.length === 0}
          skeletonRows={5}
          caption="Filtered transaction network edges"
          emptyTitle="No Graph Edges Match Current Filter"
          emptyMessage="Adjust active graph filters or switch to Sample Topology above to explore transaction paths."
          onRowClick={(e) => selectEdgeFromLedger(e.id)}
          className="border-0 shadow-none rounded-none"
        />

        {filteredEdges.length > 0 && (
          <div className="px-4 py-3 border-t border-border bg-surface-elevated">
            <Pagination
              currentPage={safeEdgePage}
              totalPages={totalEdgePages}
              totalItems={filteredEdges.length}
              pageSize={EDGES_PER_PAGE}
              onPageChange={(next) => setEdgePage(next)}
            />
          </div>
        )}
      </SectionCard>
    </div>
  );
};
