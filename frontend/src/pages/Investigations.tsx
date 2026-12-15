import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate, useParams } from 'react-router-dom';
import { FileSearch, RefreshCw, Search } from 'lucide-react';

import { alertService } from '../services/alertService';
import { extractErrorMessage } from '../services/api';
import { predictionHistoryService } from '../services/predictionHistoryService';
import { predictionService } from '../services/predictionService';
import { transactionService } from '../services/transactionService';
import { useAuth } from '../context/AuthContext';
import type {
  AlertResponseItem,
  AlertStatusUpdate,
  ExplanationResponse,
  PredictionResponseItem,
  TransactionDetailResponse,
  TransactionPayload,
  TransactionResponseItem,
} from '../types/api';
import { AlertStatusBadge, Badge, RiskBadge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonCard, SkeletonMetricCard } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';
import { IncidentDossier } from '../components/investigations/IncidentDossier';

interface InvestigationCaseRow {
  id: number;
  transaction_id: string;
  sender_display: string;
  receiver_display: string;
  amount: number;
  risk_score: number | null;
  severity: string;
  investigation_status: AlertResponseItem['alert_status'] | 'NO_ALERT';
  created_at: string;
}

const CASES_PER_PAGE = 10;

export const Investigations: React.FC = () => {
  const { transactionId: routeTxnId } = useParams<{ transactionId?: string }>();
  const navigate = useNavigate();
  const location = useLocation();
  const toast = useToast();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';

  const [recentTxns, setRecentTxns] = useState<TransactionResponseItem[]>([]);
  const [allPredictions, setAllPredictions] = useState<PredictionResponseItem[]>([]);
  const [allAlerts, setAllAlerts] = useState<AlertResponseItem[]>([]);
  const [alertsTotalCount, setAlertsTotalCount] = useState<number>(0);

  const [selectedTxnId, setSelectedTxnId] = useState<string>(routeTxnId || '');
  const [searchInput, setSearchInput] = useState<string>(routeTxnId || '');
  const [tableSearch, setTableSearch] = useState<string>('');
  const [severityFilter, setSeverityFilter] = useState<string>('ALL');
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [page, setPage] = useState<number>(1);

  const [detail, setDetail] = useState<TransactionDetailResponse | null>(null);
  const [loadingQueue, setLoadingQueue] = useState<boolean>(true);
  const [loadingDetail, setLoadingDetail] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Authentic SHAP state
  const [shapModel, setShapModel] = useState<
    'optimized_lightgbm_app' | 'optimized_catboost_combined'
  >('optimized_lightgbm_app');
  const [explanation, setExplanation] = useState<ExplanationResponse | null>(null);
  const [shapLoading, setShapLoading] = useState<boolean>(false);
  const [shapUsingForwardedPayload, setShapUsingForwardedPayload] = useState<boolean>(false);
  const [shapUnavailableReason, setShapUnavailableReason] = useState<string | null>(null);
  const [updatingAlertId, setUpdatingAlertId] = useState<number | null>(null);

  const dossierAnchorRef = useRef<HTMLDivElement | null>(null);

  const loadQueue = useCallback(async (isRefresh = false) => {
    try {
      setLoadingQueue(true);
      setError(null);
      const [txRes, predRes, alertRes] = await Promise.all([
        transactionService.listTransactions({ limit: 100 }),
        predictionHistoryService.listRecentPredictionsPaged(500),
        alertService.listAlerts({ limit: 100 }),
      ]);
      setRecentTxns(txRes.transactions);
      setAllPredictions(predRes.predictions);
      setAllAlerts(alertRes.alerts);
      setAlertsTotalCount(alertRes.total);

      if (!routeTxnId && txRes.transactions.length > 0 && !selectedTxnId) {
        // Default to the newest open/alerted transaction if present, otherwise first transaction
        const firstOpenAlert = alertRes.alerts.find(
          (a) => a.alert_status === 'OPEN' || a.alert_status === 'UNDER_REVIEW'
        );
        const defaultTxnId = firstOpenAlert
          ? firstOpenAlert.transaction_id
          : txRes.transactions[0].transaction_id;
        setSelectedTxnId(defaultTxnId);
        setSearchInput(defaultTxnId);
      }

      if (isRefresh) {
        toast.info('Investigation queue synchronized with PostgreSQL.');
      }
    } catch (err: unknown) {
      setError(extractErrorMessage(err) || 'Failed to load investigation queue.');
    } finally {
      setLoadingQueue(false);
    }
  }, [routeTxnId, selectedTxnId, toast]);

  useEffect(() => {
    void loadQueue(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (routeTxnId) {
      setSelectedTxnId(routeTxnId);
      setSearchInput(routeTxnId);
    }
  }, [routeTxnId]);

  const computeLiveShap = useCallback(
    async (
      payload: TransactionPayload,
      model: 'optimized_lightgbm_app' | 'optimized_catboost_combined'
    ) => {
      try {
        setShapLoading(true);
        setShapUnavailableReason(null);
        const exp = await predictionService.getExplanation({
          transaction: payload,
          model_id: model,
          top_n: 5,
        });
        setExplanation(exp);
      } catch (err: unknown) {
        setExplanation(null);
        setShapUnavailableReason(extractErrorMessage(err));
      } finally {
        setShapLoading(false);
      }
    },
    []
  );

  const computePersistedShap = useCallback(
    async (
      txnId: string,
      model: 'optimized_lightgbm_app' | 'optimized_catboost_combined'
    ) => {
      try {
        setShapLoading(true);
        setShapUnavailableReason(null);
        const exp = await transactionService.getTransactionExplanation(txnId, model, 5);
        setExplanation(exp);
      } catch (err: unknown) {
        setExplanation(null);
        setShapUnavailableReason(extractErrorMessage(err));
      } finally {
        setShapLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    if (!selectedTxnId) return;
    let cancelled = false;
    const loadDetail = async () => {
      try {
        setLoadingDetail(true);
        setError(null);
        setShapUnavailableReason(null);
        const res = await transactionService.getTransactionDetail(selectedTxnId);
        if (cancelled) return;
        setDetail(res);

        const defaultModel: 'optimized_lightgbm_app' | 'optimized_catboost_combined' =
          res.predictions[0]?.model_name === 'optimized_catboost_combined'
            ? 'optimized_catboost_combined'
            : 'optimized_lightgbm_app';

        const navState = location.state as {
          payload?: TransactionPayload;
          model?: string;
        } | null;
        const statePayload = navState?.payload;
        const matchesForwarded =
          Boolean(statePayload) &&
          (!statePayload?.transaction_id ||
            statePayload.transaction_id === res.transaction.transaction_id);

        if (matchesForwarded && statePayload) {
          const targetModel =
            navState?.model === 'optimized_catboost_combined'
              ? 'optimized_catboost_combined'
              : navState?.model === 'optimized_lightgbm_app'
              ? 'optimized_lightgbm_app'
              : defaultModel;
          setShapModel(targetModel);
          setShapUsingForwardedPayload(true);
          await computeLiveShap(statePayload, targetModel);
        } else {
          setShapModel(defaultModel);
          setShapUsingForwardedPayload(false);
          if (res.transaction.raw_feature_snapshot || res.transaction.has_feature_snapshot) {
            await computePersistedShap(res.transaction.transaction_id, defaultModel);
          } else {
            setExplanation(null);
            setShapUnavailableReason(
              `Transaction '${res.transaction.transaction_id}' predates Step 2 raw feature snapshot capture. ` +
                'Authentic SHAP attribution cannot be recomputed without fabricating 47-feature telemetry.'
            );
          }
        }
      } catch (err: unknown) {
        if (!cancelled) {
          setDetail(null);
          setExplanation(null);
          setError(extractErrorMessage(err));
        }
      } finally {
        if (!cancelled) {
          setLoadingDetail(false);
        }
      }
    };
    void loadDetail();
    return () => {
      cancelled = true;
    };
  }, [selectedTxnId, location.state, computeLiveShap, computePersistedShap]);

  const handleModelSwitch = async (
    model: 'optimized_lightgbm_app' | 'optimized_catboost_combined'
  ) => {
    setShapModel(model);
    if (!detail) return;
    const statePayload = (location.state as { payload?: TransactionPayload } | null)?.payload;
    if (shapUsingForwardedPayload && statePayload) {
      await computeLiveShap(statePayload, model);
    } else if (detail.transaction.raw_feature_snapshot || detail.transaction.has_feature_snapshot) {
      await computePersistedShap(detail.transaction.transaction_id, model);
    }
  };

  const handleTransitionAlert = async (
    alertId: number,
    newStatus: AlertStatusUpdate['alert_status'],
    notes: string
  ) => {
    try {
      setUpdatingAlertId(alertId);
      setError(null);
      const updated = await alertService.updateAlertStatus(alertId, {
        alert_status: newStatus,
        notes,
      });
      setDetail((prev) =>
        prev
          ? {
              ...prev,
              alerts: prev.alerts.map((a) => (a.id === updated.id ? updated : a)),
            }
          : prev
      );
      setAllAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
      toast.success(
        `Alert #${updated.id} transitioned to ${updated.alert_status.replace(/_/g, ' ')}.`
      );
    } catch (err: unknown) {
      const msg = extractErrorMessage(err) || 'Failed to update alert status.';
      setError(msg);
      toast.error(msg);
    } finally {
      setUpdatingAlertId(null);
    }
  };

  const predByTxn = useMemo(() => {
    const map = new Map<string, PredictionResponseItem>();
    allPredictions.forEach((p) => {
      if (!map.has(p.transaction_id)) map.set(p.transaction_id, p);
    });
    return map;
  }, [allPredictions]);

  const alertByTxn = useMemo(() => {
    const map = new Map<string, AlertResponseItem>();
    allAlerts.forEach((a) => {
      if (!map.has(a.transaction_id)) map.set(a.transaction_id, a);
    });
    return map;
  }, [allAlerts]);

  const investigationCases = useMemo<InvestigationCaseRow[]>(() => {
    return recentTxns.map((t) => {
      const pred = predByTxn.get(t.transaction_id);
      const alert = alertByTxn.get(t.transaction_id);
      const severity =
        alert?.alert_level ||
        pred?.risk_level ||
        (t.transaction_status === 'FLAGGED' ? 'HIGH' : 'LOW');
      return {
        id: t.id,
        transaction_id: t.transaction_id,
        sender_display: t.sender_id || t.sender_bank || 'Not supplied',
        receiver_display: t.receiver_id || t.receiver_bank || 'Not supplied',
        amount: t.transaction_amount,
        risk_score: pred ? pred.calibrated_probability : null,
        severity,
        investigation_status: alert ? alert.alert_status : 'NO_ALERT',
        created_at: t.transaction_timestamp,
      };
    });
  }, [recentTxns, predByTxn, alertByTxn]);

  // Investigation KPI metrics derived strictly from PostgreSQL records in scope
  const kpiStats = useMemo(() => {
    const totalInvestigations = Math.max(alertsTotalCount, allAlerts.length);
    const openCount = allAlerts.filter((a) => a.alert_status === 'OPEN').length;
    const underReviewCount = allAlerts.filter((a) => a.alert_status === 'UNDER_REVIEW').length;
    const resolvedCount = allAlerts.filter(
      (a) => a.alert_status === 'RESOLVED' || a.alert_status === 'FALSE_POSITIVE'
    ).length;
    const criticalCount = investigationCases.filter((c) => c.severity === 'CRITICAL').length;
    return {
      totalInvestigations,
      openCount,
      underReviewCount,
      resolvedCount,
      criticalCount,
    };
  }, [alertsTotalCount, allAlerts, investigationCases]);

  const filteredCases = useMemo(() => {
    const q = tableSearch.trim().toLowerCase();
    return investigationCases.filter((c) => {
      if (severityFilter !== 'ALL' && c.severity !== severityFilter) return false;
      if (statusFilter !== 'ALL' && c.investigation_status !== statusFilter) return false;
      if (!q) return true;
      return (
        c.transaction_id.toLowerCase().includes(q) ||
        c.sender_display.toLowerCase().includes(q) ||
        c.receiver_display.toLowerCase().includes(q)
      );
    });
  }, [investigationCases, tableSearch, severityFilter, statusFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredCases.length / CASES_PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const paginatedCases = useMemo(() => {
    const start = (safePage - 1) * CASES_PER_PAGE;
    return filteredCases.slice(start, start + CASES_PER_PAGE);
  }, [filteredCases, safePage]);

  const selectCase = (transactionId: string, scrollIntoView = false) => {
    setSelectedTxnId(transactionId);
    setSearchInput(transactionId);
    navigate(`/investigations/${encodeURIComponent(transactionId)}`, { replace: true });
    if (scrollIntoView) {
      window.setTimeout(() => {
        const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        dossierAnchorRef.current?.scrollIntoView({
          behavior: reduced ? 'auto' : 'smooth',
          block: 'start',
        });
      }, 60);
    }
  };

  const handleDirectLookup = (e: React.FormEvent) => {
    e.preventDefault();
    const target = searchInput.trim();
    if (!target) return;
    setSelectedTxnId(target);
    navigate(`/investigations/${encodeURIComponent(target)}`);
  };

  const caseColumns: DataTableColumn<InvestigationCaseRow>[] = [
    {
      key: 'transaction_id',
      header: 'Transaction ID',
      render: (row) => (
        <div className="flex items-center gap-2">
          <span
            className={`font-mono font-semibold ${
              row.transaction_id === selectedTxnId ? 'text-teal' : 'text-cyan'
            }`}
          >
            {row.transaction_id}
          </span>
          {row.transaction_id === selectedTxnId && (
            <Badge variant="RESOLVED" label="Active Dossier" />
          )}
        </div>
      ),
    },
    {
      key: 'sender',
      header: 'Sender',
      render: (row) => (
        <span className="font-mono text-xs text-text-primary">{row.sender_display}</span>
      ),
    },
    {
      key: 'receiver',
      header: 'Receiver',
      render: (row) => (
        <span className="font-mono text-xs text-text-secondary">{row.receiver_display}</span>
      ),
    },
    {
      key: 'amount',
      header: 'Amount',
      align: 'right',
      render: (row) => (
        <span className="font-mono font-medium text-text-primary">
          ₹{row.amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </span>
      ),
    },
    {
      key: 'risk_score',
      header: 'Risk Score',
      align: 'right',
      render: (row) => (
        <span className="font-mono text-text-primary">
          {row.risk_score !== null ? `${(row.risk_score * 100).toFixed(2)}%` : 'Unscored'}
        </span>
      ),
    },
    {
      key: 'severity',
      header: 'Severity',
      render: (row) => <RiskBadge level={row.severity} />,
    },
    {
      key: 'status',
      header: 'Investigation Status',
      render: (row) =>
        row.investigation_status === 'NO_ALERT' ? (
          <Badge variant="default" label="No Alert" />
        ) : (
          <AlertStatusBadge status={row.investigation_status} />
        ),
    },
    {
      key: 'created_at',
      header: 'Created Date',
      render: (row) => (
        <span className="font-mono text-[11px] text-text-secondary whitespace-nowrap">
          {new Date(row.created_at).toLocaleString()}
        </span>
      ),
    },
    {
      key: 'actions',
      header: 'Inspect',
      align: 'right',
      render: (row) => (
        <Button
          size="sm"
          variant={row.transaction_id === selectedTxnId ? 'primary' : 'outline'}
          onClick={(e) => {
            e.stopPropagation();
            selectCase(row.transaction_id, true);
          }}
        >
          {row.transaction_id === selectedTxnId ? 'Inspecting' : 'Inspect Dossier'}
        </Button>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Financial Crime Operations // Investigations"
        title="Transaction Investigation Workspace"
        description="Review flagged cases, inspect forensic evidence, evaluate TreeSHAP attributions and related counterparties, and record compliant alert dispositions."
        breadcrumbs={[
          { label: 'Command Center', to: '/dashboard' },
          { label: 'Investigations' },
        ]}
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <form onSubmit={handleDirectLookup} className="flex items-center gap-2">
              <div className="relative">
                <Search
                  className="absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-text-secondary"
                  aria-hidden="true"
                />
                <input
                  type="text"
                  aria-label="Lookup exact Transaction ID"
                  placeholder="Exact TxID (e.g. TXN_...)..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  className="aml-input pl-9 w-52 sm:w-60 font-mono"
                />
              </div>
              <Button type="submit" size="sm" variant="primary">
                Load Case
              </Button>
            </form>
            <Button
              size="sm"
              variant="secondary"
              loading={loadingQueue}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={() => loadQueue(true)}
            >
              Sync Queue
            </Button>
          </div>
        }
      />

      {error && (
        <ErrorBanner
          message={error}
          onRetry={() => loadQueue(false)}
          onDismiss={() => setError(null)}
        />
      )}

      {/* 5 Investigation KPI StatCards */}
      {loadingQueue && recentTxns.length === 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          {Array.from({ length: 5 }).map((_, i) => (
            <SkeletonMetricCard key={i} />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          <StatCard
            title="Total Investigations"
            value={kpiStats.totalInvestigations.toLocaleString()}
            subtitle={`${recentTxns.length} recent ledger cases`}
            accent="cyan"
            loading={loadingQueue}
          />
          <StatCard
            title="Open Investigations"
            value={kpiStats.openCount.toLocaleString()}
            subtitle="Awaiting initial triage"
            accent="amber"
            loading={loadingQueue}
          />
          <StatCard
            title="Under Investigation"
            value={kpiStats.underReviewCount.toLocaleString()}
            subtitle="Active analyst review"
            accent="cyan"
            loading={loadingQueue}
          />
          <StatCard
            title="Resolved Investigations"
            value={kpiStats.resolvedCount.toLocaleString()}
            subtitle="Resolved or false positive"
            accent="teal"
            loading={loadingQueue}
          />
          <StatCard
            title="Critical Investigations"
            value={kpiStats.criticalCount.toLocaleString()}
            subtitle="CRITICAL risk classification"
            accent="red"
            loading={loadingQueue}
          />
        </div>
      )}

      {/* Investigation Cases Queue Table */}
      <SectionCard
        eyebrow="Scoped PostgreSQL Case Register"
        title="Active Cases & Recent Evaluations"
        description="Search or filter loaded workspace transactions and open any case into the structured Incident Dossier below."
        noPadding
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              aria-label="Filter loaded cases by TxID, Sender, or Receiver"
              placeholder="Filter loaded TxID / entity..."
              value={tableSearch}
              onChange={(e) => {
                setTableSearch(e.target.value);
                setPage(1);
              }}
              className="aml-input w-44 sm:w-52 font-mono"
            />
            <select
              aria-label="Filter cases by severity"
              value={severityFilter}
              onChange={(e) => {
                setSeverityFilter(e.target.value);
                setPage(1);
              }}
              className="aml-input w-auto font-mono"
            >
              <option value="ALL">All Severities</option>
              <option value="CRITICAL">Critical</option>
              <option value="HIGH">High</option>
              <option value="MEDIUM">Medium</option>
              <option value="LOW">Low</option>
            </select>
            <select
              aria-label="Filter cases by investigation status"
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setPage(1);
              }}
              className="aml-input w-auto font-mono"
            >
              <option value="ALL">All Statuses</option>
              <option value="OPEN">Open</option>
              <option value="UNDER_REVIEW">Under Review</option>
              <option value="RESOLVED">Resolved</option>
              <option value="FALSE_POSITIVE">False Positive</option>
              <option value="NO_ALERT">No Alert</option>
            </select>
          </div>
        }
      >
        <DataTable
          columns={caseColumns}
          data={paginatedCases}
          keyExtractor={(row) => row.id}
          loading={loadingQueue && recentTxns.length === 0}
          skeletonRows={5}
          caption="Investigation case queue"
          emptyTitle="No Matching Investigation Cases"
          emptyMessage="No workspace transactions match the selected severity, status, or text filter."
          emptyActionText={
            tableSearch || severityFilter !== 'ALL' || statusFilter !== 'ALL'
              ? 'Reset Filters'
              : undefined
          }
          onEmptyAction={() => {
            setTableSearch('');
            setSeverityFilter('ALL');
            setStatusFilter('ALL');
            setPage(1);
          }}
          onRowClick={(row) => selectCase(row.transaction_id, true)}
          className="border-0 shadow-none rounded-none"
        />

        {filteredCases.length > 0 && (
          <div className="px-4 py-3 border-t border-border bg-surface-elevated">
            <Pagination
              currentPage={safePage}
              totalPages={totalPages}
              totalItems={filteredCases.length}
              pageSize={CASES_PER_PAGE}
              onPageChange={(next) => setPage(next)}
            />
          </div>
        )}
      </SectionCard>

      {/* Structured Incident Dossier Section */}
      <div ref={dossierAnchorRef} className="scroll-mt-24">
        {loadingDetail ? (
          <div className="space-y-5">
            <SkeletonCard />
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <SkeletonCard />
              <SkeletonCard />
            </div>
          </div>
        ) : !detail ? (
          <SectionCard
            eyebrow="Incident Dossier"
            title="Select a Transaction to Investigate"
            description="Choose any row from the case table above or load an exact Transaction ID."
          >
            <EmptyState
              icon={<FileSearch className="h-8 w-8 text-[#8FA3B8]/60" aria-hidden="true" />}
              title="No Active Dossier Selected"
              message="Select a flagged or historical transaction above to view its Transaction Overview, Risk Assessment, Explainable AI Evidence, Related Entities, Timeline, and Recommendations."
            />
          </SectionCard>
        ) : (
          <IncidentDossier
            detail={detail}
            recentTxns={recentTxns}
            allPredictions={allPredictions}
            explanation={explanation}
            shapLoading={shapLoading}
            shapModel={shapModel}
            shapUsingForwardedPayload={shapUsingForwardedPayload}
            shapUnavailableReason={shapUnavailableReason}
            onModelSwitch={handleModelSwitch}
            onSelectRelatedTransaction={(txId) => selectCase(txId, true)}
            onTransitionAlert={handleTransitionAlert}
            updatingAlertId={updatingAlertId}
            isViewer={isViewer}
          />
        )}
      </div>
    </div>
  );
};
