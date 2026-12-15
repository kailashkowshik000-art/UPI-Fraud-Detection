import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { CheckCircle2, ExternalLink, RefreshCw, ShieldAlert, X } from 'lucide-react';

import { alertService } from '../services/alertService';
import { extractErrorMessage } from '../services/api';
import { predictionHistoryService } from '../services/predictionHistoryService';
import { transactionService } from '../services/transactionService';
import { useAuth } from '../context/AuthContext';
import type {
  AlertResponseItem,
  AlertStatusUpdate,
  ExplanationResponse,
  PredictionResponseItem,
} from '../types/api';
import { AlertStatusBadge, RiskBadge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { ConfirmDialog } from '../components/common/ConfirmDialog';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonMetricCard } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';
import { HumanExplanationCard } from '../components/explain/HumanExplanationCard';

const PAGE_SIZE = 15;

export const Alerts: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';

  const [alerts, setAlerts] = useState<AlertResponseItem[]>([]);
  const [kpiSampleAlerts, setKpiSampleAlerts] = useState<AlertResponseItem[]>([]);
  const [predictions, setPredictions] = useState<PredictionResponseItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [totalUnfilteredAlerts, setTotalUnfilteredAlerts] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Filters & 1-indexed Pagination
  const [statusFilter, setStatusFilter] = useState<string>('ALL');
  const [severityFilter, setSeverityFilter] = useState<string>('ALL');
  const [searchTxId, setSearchTxId] = useState<string>('');
  const [page, setPage] = useState<number>(1);

  // Alert Dossier Modal state
  const [selectedAlert, setSelectedAlert] = useState<AlertResponseItem | null>(null);
  const [modalOpen, setModalOpen] = useState<boolean>(false);
  const [triageStatus, setTriageStatus] = useState<AlertStatusUpdate['alert_status']>('OPEN');
  const [reviewNotes, setReviewNotes] = useState<string>('');
  const [updating, setUpdating] = useState<boolean>(false);
  const [modalExplainLoading, setModalExplainLoading] = useState<boolean>(false);
  const [modalExplanation, setModalExplanation] = useState<ExplanationResponse | null>(null);
  const [modalLegacyNotice, setModalLegacyNotice] = useState<string | null>(null);

  // Confirmation Dialog state for closing / resolving alerts
  const [pendingConfirm, setPendingConfirm] = useState<{
    alert: AlertResponseItem;
    nextStatus: AlertStatusUpdate['alert_status'];
    notes: string;
    reopenModalOnCancel: boolean;
  } | null>(null);

  const dossierRef = useRef<HTMLDivElement | null>(null);
  const dossierCloseBtnRef = useRef<HTMLButtonElement | null>(null);
  const dossierPreviousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!modalOpen) return;

    dossierPreviousFocusRef.current = document.activeElement as HTMLElement | null;
    const rootEl = document.getElementById('root');
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (rootEl) {
      rootEl.setAttribute('inert', '');
      rootEl.setAttribute('aria-hidden', 'true');
    }

    const focusTimer = window.setTimeout(() => {
      dossierCloseBtnRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !updating) {
        e.preventDefault();
        setModalOpen(false);
        return;
      }

      if (e.key === 'Tab' && dossierRef.current) {
        const focusables = Array.from(
          dossierRef.current.querySelectorAll<HTMLElement>(
            'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusables.length === 0) {
          e.preventDefault();
          return;
        }
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey) {
          if (
            document.activeElement === first ||
            !dossierRef.current.contains(document.activeElement)
          ) {
            e.preventDefault();
            last.focus();
          }
        } else if (
          document.activeElement === last ||
          !dossierRef.current.contains(document.activeElement)
        ) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = prevOverflow;
      if (rootEl) {
        rootEl.removeAttribute('inert');
        rootEl.removeAttribute('aria-hidden');
      }
      dossierPreviousFocusRef.current?.focus();
    };
  }, [modalOpen, updating]);

  const fetchAlerts = useCallback(
    async (isManualRefresh = false) => {
      setLoading(true);
      setError(null);
      try {
        const params: {
          limit: number;
          offset: number;
          alert_status?: string;
          alert_level?: string;
        } = {
          limit: PAGE_SIZE,
          offset: (page - 1) * PAGE_SIZE,
        };
        if (statusFilter !== 'ALL') {
          params.alert_status = statusFilter;
        }
        if (severityFilter !== 'ALL') {
          params.alert_level = severityFilter;
        }

        const [pageRes, summaryRes, predRes] = await Promise.all([
          alertService.listAlerts(params),
          alertService.listAlerts({ limit: 100 }),
          predictionHistoryService.listRecentPredictionsPaged(500),
        ]);

        setAlerts(pageRes.alerts);
        setTotal(pageRes.total);
        setKpiSampleAlerts(summaryRes.alerts);
        setTotalUnfilteredAlerts(summaryRes.total);
        setPredictions(predRes.predictions);

        if (isManualRefresh) {
          toast.info('Fraud alert queue synchronized with PostgreSQL.');
        }
      } catch (err: unknown) {
        setError(extractErrorMessage(err) || 'Failed to load fraud alerts queue.');
      } finally {
        setLoading(false);
      }
    },
    [page, statusFilter, severityFilter, toast]
  );

  useEffect(() => {
    void fetchAlerts(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page, statusFilter, severityFilter]);

  const predByIdAndTxn = useMemo(() => {
    const byPredId = new Map<number, PredictionResponseItem>();
    const byTxnId = new Map<string, PredictionResponseItem>();
    predictions.forEach((p) => {
      byPredId.set(p.id, p);
      if (!byTxnId.has(p.transaction_id)) {
        byTxnId.set(p.transaction_id, p);
      }
    });
    return { byPredId, byTxnId };
  }, [predictions]);

  const getRiskScoreForAlert = useCallback(
    (alert: AlertResponseItem): number | null => {
      const pred =
        predByIdAndTxn.byPredId.get(alert.prediction_id) ||
        predByIdAndTxn.byTxnId.get(alert.transaction_id);
      return pred ? pred.calibrated_probability : null;
    },
    [predByIdAndTxn]
  );

  // Scoped PostgreSQL KPI counts
  const kpiCounts = useMemo(() => {
    const critical = kpiSampleAlerts.filter((a) => a.alert_level === 'CRITICAL').length;
    const high = kpiSampleAlerts.filter((a) => a.alert_level === 'HIGH').length;
    const medium = kpiSampleAlerts.filter(
      (a) => (a.alert_level as string) === 'MEDIUM'
    ).length;
    const open = kpiSampleAlerts.filter((a) => a.alert_status === 'OPEN').length;
    const resolved = kpiSampleAlerts.filter(
      (a) => a.alert_status === 'RESOLVED' || a.alert_status === 'FALSE_POSITIVE'
    ).length;
    const underReview = kpiSampleAlerts.filter((a) => a.alert_status === 'UNDER_REVIEW').length;
    return { critical, high, medium, open, resolved, underReview };
  }, [kpiSampleAlerts]);

  const filteredAlerts = useMemo(() => {
    const q = searchTxId.trim().toLowerCase();
    if (!q) return alerts;
    return alerts.filter(
      (a) =>
        a.transaction_id.toLowerCase().includes(q) ||
        a.alert_description.toLowerCase().includes(q)
    );
  }, [alerts, searchTxId]);

  const handleOpenModal = async (alert: AlertResponseItem) => {
    setSelectedAlert(alert);
    setTriageStatus(alert.alert_status);
    setReviewNotes('');
    setModalOpen(true);
    setModalExplanation(null);
    setModalLegacyNotice(null);
    setModalExplainLoading(true);
    try {
      const detail = await transactionService.getTransactionDetail(alert.transaction_id);
      if (detail.transaction.raw_feature_snapshot || detail.transaction.has_feature_snapshot) {
        const exp = await transactionService.getTransactionExplanation(alert.transaction_id);
        setModalExplanation(exp);
      } else {
        setModalLegacyNotice(
          `Transaction '${alert.transaction_id}' predates Step 2 raw feature snapshot capture. ` +
            'Authentic SHAP risk drivers and actions cannot be recomputed without fabricated defaults.'
        );
      }
    } catch (err: unknown) {
      setModalLegacyNotice(extractErrorMessage(err));
    } finally {
      setModalExplainLoading(false);
    }
  };

  const applyAlertUpdate = async (
    alert: AlertResponseItem,
    nextStatus: AlertStatusUpdate['alert_status'],
    notes: string,
    keepModalOpen: boolean
  ) => {
    setUpdating(true);
    setError(null);
    try {
      const updated = await alertService.updateAlertStatus(alert.id, {
        alert_status: nextStatus,
        notes: notes.trim() || `Transitioned via Fraud Alerts to ${nextStatus.replace('_', ' ')}.`,
      });
      setSelectedAlert(updated);
      setTriageStatus(updated.alert_status);
      setAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
      setKpiSampleAlerts((prev) => prev.map((a) => (a.id === updated.id ? updated : a)));
      if (!keepModalOpen) {
        setModalOpen(false);
      }
      toast.success(
        `Alert #${updated.id} transitioned to ${updated.alert_status.replace(/_/g, ' ')}.`
      );
    } catch (err: unknown) {
      const msg = extractErrorMessage(err) || 'Failed to update alert status.';
      setError(msg);
      toast.error(msg);
    } finally {
      setUpdating(false);
    }
  };

  const handleModalSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedAlert || isViewer) return;

    if (triageStatus === 'RESOLVED' || triageStatus === 'FALSE_POSITIVE') {
      setModalOpen(false);
      setPendingConfirm({
        alert: selectedAlert,
        nextStatus: triageStatus,
        notes: reviewNotes,
        reopenModalOnCancel: true,
      });
      return;
    }

    await applyAlertUpdate(selectedAlert, triageStatus, reviewNotes, true);
  };

  const columns: DataTableColumn<AlertResponseItem>[] = [
    {
      key: 'id',
      header: 'Alert ID',
      render: (a) => <span className="font-mono font-semibold text-fraud">#{a.id}</span>,
    },
    {
      key: 'transaction_id',
      header: 'Transaction Ref',
      render: (a) => (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            navigate(`/investigations/${encodeURIComponent(a.transaction_id)}`);
          }}
          className="font-mono font-medium text-cyan hover:underline text-left"
        >
          {a.transaction_id}
        </button>
      ),
    },
    {
      key: 'risk_score',
      header: 'Risk Score',
      align: 'right',
      render: (a) => {
        const prob = getRiskScoreForAlert(a);
        return (
          <span className="font-mono text-text-primary">
            {prob !== null ? `${(prob * 100).toFixed(2)}%` : '—'}
          </span>
        );
      },
    },
    {
      key: 'alert_level',
      header: 'Severity',
      render: (a) => <RiskBadge level={a.alert_level} />,
    },
    {
      key: 'alert_status',
      header: 'Status',
      render: (a) => <AlertStatusBadge status={a.alert_status} />,
    },
    {
      key: 'alert_description',
      header: 'Description',
      render: (a) => (
        <span className="text-xs text-text-primary max-w-xs truncate block">
          {a.alert_description}
        </span>
      ),
    },
    {
      key: 'created_at',
      header: 'Logged At',
      render: (a) => (
        <span className="font-mono text-[11px] text-text-secondary whitespace-nowrap">
          {new Date(a.created_at).toLocaleString()}
        </span>
      ),
    },
    {
      key: 'actions',
      header: 'Actions',
      align: 'right',
      render: (a) => (
        <div className="flex items-center justify-end gap-1.5 whitespace-nowrap">
          <Button
            size="sm"
            variant="outline"
            onClick={(e) => {
              e.stopPropagation();
              navigate(`/investigations/${encodeURIComponent(a.transaction_id)}`);
            }}
          >
            Investigate
          </Button>
          <Button
            size="sm"
            variant="secondary"
            onClick={(e) => {
              e.stopPropagation();
              void handleOpenModal(a);
            }}
          >
            Triage / Edit
          </Button>
          {!isViewer && a.alert_status !== 'RESOLVED' && (
            <Button
              size="sm"
              variant="primary"
              onClick={(e) => {
                e.stopPropagation();
                setPendingConfirm({
                  alert: a,
                  nextStatus: 'RESOLVED',
                  notes: 'Resolved directly from Fraud Alerts triage table.',
                  reopenModalOnCancel: false,
                });
              }}
            >
              Resolve
            </Button>
          )}
        </div>
      ),
    },
  ];

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Incident Response // Compliance Triage"
        title="Fraud Alert Triage Queue"
        description={`PostgreSQL-backed incident response queue (${totalUnfilteredAlerts.toLocaleString()} alerts in permitted scope) triggered by t* = 0.1600 LightGBM App / t* = 0.9500 CatBoost Combined.`}
        breadcrumbs={[
          { label: 'Command Center', to: '/dashboard' },
          { label: 'Fraud Alerts' },
        ]}
        actions={
          <Button
            size="sm"
            variant="secondary"
            loading={loading}
            leftIcon={<RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />}
            onClick={() => fetchAlerts(true)}
          >
            Refresh Queue
          </Button>
        }
      />

      {error && (
        <ErrorBanner
          message={error}
          onRetry={() => fetchAlerts(false)}
          onDismiss={() => setError(null)}
        />
      )}

      {/* 5 Severity & Status KPI Cards */}
      {loading && kpiSampleAlerts.length === 0 ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          {Array.from({ length: 5 }).map((_, i) => (
            <SkeletonMetricCard key={i} />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3.5">
          <StatCard
            title="Critical Alerts"
            value={kpiCounts.critical.toLocaleString()}
            subtitle="Highest escalation tier"
            accent="red"
            loading={loading}
          />
          <StatCard
            title="High-Risk Alerts"
            value={kpiCounts.high.toLocaleString()}
            subtitle="Threshold-flagged high alerts"
            accent="amber"
            loading={loading}
          />
          <StatCard
            title="Medium-Risk Alerts"
            value={kpiCounts.medium.toLocaleString()}
            subtitle="Persisted medium-severity records"
            accent="cyan"
            loading={loading}
          />
          <StatCard
            title="Open Alerts"
            value={kpiCounts.open.toLocaleString()}
            subtitle={`${kpiCounts.underReview} currently under review`}
            accent="amber"
            loading={loading}
          />
          <StatCard
            title="Resolved Alerts"
            value={kpiCounts.resolved.toLocaleString()}
            subtitle="Resolved or false positive"
            accent="teal"
            loading={loading}
          />
        </div>
      )}

      {/* Search & Filter Controls */}
      <SectionCard
        eyebrow="PostgreSQL Alert Filter"
        title="Search & Filter Incidents"
        description="Status and severity filters query PostgreSQL directly; text filter searches alerts on the loaded page."
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              aria-label="Filter loaded alerts by TxID or description"
              placeholder="Filter current page TxID..."
              value={searchTxId}
              onChange={(e) => setSearchTxId(e.target.value)}
              className="aml-input w-48 font-mono"
            />
            <select
              aria-label="Filter alerts by severity"
              value={severityFilter}
              onChange={(e) => {
                setSeverityFilter(e.target.value);
                setPage(1);
              }}
              className="aml-input w-auto font-mono"
            >
              <option value="ALL">All Levels</option>
              <option value="CRITICAL">Critical</option>
              <option value="HIGH">High</option>
              <option value="MEDIUM">Medium</option>
            </select>
          </div>
        }
      >
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
          {(['ALL', 'OPEN', 'UNDER_REVIEW', 'RESOLVED', 'FALSE_POSITIVE'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => {
                setStatusFilter(tab);
                setPage(1);
              }}
              className={`px-3 py-1.5 rounded-sm transition ${
                statusFilter === tab
                  ? 'bg-teal text-canvas font-semibold'
                  : 'bg-surface-elevated text-text-secondary border border-border hover:border-teal hover:text-text-primary'
              }`}
            >
              {tab.replace(/_/g, ' ')}
            </button>
          ))}
        </div>
      </SectionCard>

      {/* Alerts DataTable + Pagination */}
      <SectionCard
        eyebrow="Audit Queue"
        title={`Flagged Incidents (${total.toLocaleString()} matching server query)`}
        noPadding
      >
        <DataTable
          columns={columns}
          data={filteredAlerts}
          keyExtractor={(a) => a.id}
          loading={loading && alerts.length === 0}
          skeletonRows={6}
          caption="PostgreSQL fraud alerts table"
          emptyTitle="No Alerts Found"
          emptyMessage="No flagged incidents match your current status, severity, or search filters."
          emptyActionText={
            statusFilter !== 'ALL' || severityFilter !== 'ALL' || searchTxId
              ? 'Reset Filters'
              : undefined
          }
          onEmptyAction={() => {
            setStatusFilter('ALL');
            setSeverityFilter('ALL');
            setSearchTxId('');
            setPage(1);
          }}
          onRowClick={(a) => void handleOpenModal(a)}
          className="border-0 shadow-none rounded-none"
        />

        {total > 0 && (
          <div className="px-4 py-3 border-t border-border bg-surface-elevated">
            <Pagination
              currentPage={page}
              totalPages={totalPages}
              totalItems={total}
              pageSize={PAGE_SIZE}
              onPageChange={(next) => setPage(next)}
            />
          </div>
        )}
      </SectionCard>

      {/* Accessible Alert Detail & Resolution Modal */}
      {modalOpen &&
        selectedAlert &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 bg-[#071321]/80 backdrop-blur-sm flex items-center justify-center p-4"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget && !updating) {
                setModalOpen(false);
              }
            }}
          >
            <div
              ref={dossierRef}
              role="dialog"
              aria-modal="true"
              aria-labelledby="incident-dossier-title"
              aria-describedby="incident-dossier-desc"
              className="aml-modal-surface max-w-2xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-5"
            >
              <div className="flex items-start justify-between border-b border-border pb-4">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-teal">
                    Incident Dossier
                  </span>
                  <h3
                    id="incident-dossier-title"
                    className="text-base font-semibold text-text-primary flex items-center gap-2 mt-0.5"
                  >
                    <ShieldAlert className="w-5 h-5 text-fraud" aria-hidden="true" />
                    Alert Incident #{selectedAlert.id}
                  </h3>
                  <p id="incident-dossier-desc" className="text-xs font-mono text-text-secondary mt-0.5">
                    TxID: {selectedAlert.transaction_id}
                  </p>
                </div>
                <button
                  ref={dossierCloseBtnRef}
                  type="button"
                  disabled={updating}
                  onClick={() => setModalOpen(false)}
                  aria-label="Close incident dossier"
                  className="min-h-[34px] min-w-[34px] inline-flex items-center justify-center text-text-secondary hover:text-text-primary rounded-sm hover:bg-surface-elevated transition"
                >
                  <X className="w-5 h-5" aria-hidden="true" />
                </button>
              </div>

              {/* Read-Only Alert Facts */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 bg-surface-elevated p-4 rounded-sm border border-border text-xs font-mono">
                <div>
                  <p className="text-text-secondary text-[10px] uppercase">Severity</p>
                  <div className="mt-1">
                    <RiskBadge level={selectedAlert.alert_level} />
                  </div>
                </div>
                <div>
                  <p className="text-text-secondary text-[10px] uppercase">Current Status</p>
                  <div className="mt-1">
                    <AlertStatusBadge status={selectedAlert.alert_status} />
                  </div>
                </div>
                <div>
                  <p className="text-text-secondary text-[10px] uppercase">Risk Score</p>
                  <p className="text-text-primary font-bold mt-1 text-xs">
                    {(() => {
                      const p = getRiskScoreForAlert(selectedAlert);
                      return p !== null ? `${(p * 100).toFixed(2)}%` : '—';
                    })()}
                  </p>
                </div>
                <div>
                  <p className="text-text-secondary text-[10px] uppercase">Logged At</p>
                  <p className="text-text-primary mt-1 text-[11px]">
                    {new Date(selectedAlert.created_at).toLocaleString()}
                  </p>
                </div>
              </div>

              {/* Trigger Description */}
              <div className="bg-surface-elevated p-3.5 rounded-sm border border-border text-xs text-text-primary">
                <span className="text-text-secondary font-mono text-[10px] uppercase block mb-1">
                  Trigger Description
                </span>
                {selectedAlert.alert_description}
              </div>

              {/* Plain-English Explanation & Next Steps */}
              {modalExplainLoading ? (
                <div className="py-6 flex justify-center bg-surface-elevated rounded-sm border border-border">
                  <LoadingSpinner size="sm" message="Preparing plain-English transaction explanation..." />
                </div>
              ) : modalExplanation ? (
                <HumanExplanationCard
                  transactionId={modalExplanation.transaction_id}
                  verdict={modalExplanation.predicted_label}
                  probability={modalExplanation.calibrated_probability}
                  riskLevel={modalExplanation.risk_level}
                  summary={modalExplanation.human_summary}
                  riskReasons={modalExplanation.human_readable_reasons}
                  mitigatingReasons={modalExplanation.mitigating_reasons}
                  recommendedActions={modalExplanation.recommended_actions}
                  evidenceDistinction={modalExplanation.evidence_distinction}
                  snapshotSource={modalExplanation.snapshot_source}
                  compact
                />
              ) : modalLegacyNotice ? (
                <HumanExplanationCard
                  transactionId={selectedAlert.transaction_id}
                  unavailableMessage={modalLegacyNotice}
                  compact
                />
              ) : null}

              {/* Workflow Transition Form */}
              <form onSubmit={handleModalSubmit} className="space-y-4 pt-2">
                <div>
                  <label className="block text-[11px] font-mono uppercase tracking-wider text-text-secondary mb-1.5">
                    Workflow State Transition
                  </label>
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono text-xs">
                    {(['OPEN', 'UNDER_REVIEW', 'RESOLVED', 'FALSE_POSITIVE'] as const).map(
                      (st) => (
                        <button
                          key={st}
                          type="button"
                          disabled={isViewer}
                          onClick={() => setTriageStatus(st)}
                          className={`px-3 py-2 rounded-sm border transition text-center disabled:opacity-60 ${
                            triageStatus === st
                              ? 'border-teal bg-teal/20 text-teal font-semibold'
                              : 'border-border bg-surface-elevated text-text-secondary hover:border-teal hover:text-text-primary'
                          }`}
                        >
                          {st.replace(/_/g, ' ')}
                        </button>
                      )
                    )}
                  </div>
                </div>

                <div>
                  <label
                    htmlFor="alert-modal-notes"
                    className="block text-[11px] font-mono uppercase tracking-wider text-text-secondary mb-1.5"
                  >
                    Investigation &amp; Audit Notes
                  </label>
                  <textarea
                    id="alert-modal-notes"
                    rows={3}
                    disabled={isViewer}
                    value={reviewNotes}
                    onChange={(e) => setReviewNotes(e.target.value)}
                    className="aml-input font-mono disabled:opacity-60"
                    placeholder="Document investigative rationale, entity corroboration, or compliance remarks..."
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-border">
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    leftIcon={<ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />}
                    onClick={() => {
                      const txId = selectedAlert.transaction_id;
                      setModalOpen(false);
                      navigate(`/investigations/${encodeURIComponent(txId)}`);
                    }}
                  >
                    Open Full Investigation
                  </Button>
                  <div className="flex items-center gap-2.5">
                    <Button
                      type="button"
                      size="sm"
                      variant="ghost"
                      onClick={() => setModalOpen(false)}
                    >
                      Dismiss
                    </Button>
                    {isViewer ? (
                      <span className="px-3 py-1.5 text-[11px] font-mono rounded-sm border border-amber/40 bg-amber/10 text-amber">
                        Read-Only Viewer Mode
                      </span>
                    ) : (
                      <Button
                        type="submit"
                        size="sm"
                        variant="primary"
                        loading={updating}
                        loadingText="Saving..."
                        leftIcon={<CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />}
                      >
                        Save Triage Update
                      </Button>
                    )}
                  </div>
                </div>
              </form>
            </div>
          </div>,
          document.body
        )}

      {/* Confirmation Dialog for Final Alert Resolution */}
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
              )}? This audit trail event is persisted to PostgreSQL system logs.`
            : ''
        }
        confirmLabel={
          pendingConfirm?.nextStatus === 'FALSE_POSITIVE'
            ? 'Mark False Positive'
            : 'Resolve Alert'
        }
        variant={pendingConfirm?.nextStatus === 'RESOLVED' ? 'primary' : 'danger'}
        loading={updating}
        onCancel={() => {
          const prev = pendingConfirm;
          setPendingConfirm(null);
          if (prev?.reopenModalOnCancel) {
            setModalOpen(true);
          }
        }}
        onConfirm={async () => {
          if (!pendingConfirm) return;
          const target = pendingConfirm;
          setPendingConfirm(null);
          await applyAlertUpdate(target.alert, target.nextStatus, target.notes, false);
        }}
      />
    </div>
  );
};
