import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Clock,
  Eye,
  FileText,
  Search,
  ShieldAlert,
  X,
} from 'lucide-react';
import { extractErrorMessage } from '../../services/api';
import { disagreementService } from '../../services/disagreementService';
import type {
  DisagreementDetailResponse,
  DisagreementExplainabilityResponse,
  DisagreementInvestigationItem,
  DisagreementSummaryResponse,
} from '../../types/api';
import { Badge, RiskBadge } from '../common/Badge';
import { Button } from '../common/Button';
import { DataTable, type DataTableColumn } from '../common/DataTable';
import { ErrorBanner } from '../common/ErrorBanner';
import { Pagination } from '../common/Pagination';
import { SectionCard } from '../common/SectionCard';
import { StatCard } from '../common/StatCard';
import { useToast } from '../common/ToastProvider';

export interface ModelDisagreementWorkspaceProps {
  activeBatchId?: string | null;
  refreshSignal?: number;
}

type CategoryFilter =
  | 'ALL'
  | 'ALL_DISAGREEMENTS'
  | 'LIGHTGBM_ONLY_FRAUD'
  | 'CATBOOST_ONLY_FRAUD'
  | 'BOTH_FRAUD'
  | 'REVIEWED'
  | 'PENDING';

const PAGE_SIZE = 15;

export const ModelDisagreementWorkspace: React.FC<ModelDisagreementWorkspaceProps> = ({
  activeBatchId,
  refreshSignal = 0,
}) => {
  const toast = useToast();

  const [items, setItems] = useState<DisagreementInvestigationItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [summary, setSummary] = useState<DisagreementSummaryResponse>({
    total_disagreements: 0,
    lightgbm_only_fraud: 0,
    catboost_only_fraud: 0,
    both_fraud: 0,
    both_genuine: 0,
    unreviewed_count: 0,
    confirmed_fraud_count: 0,
    false_positive_count: 0,
  });

  const [filterMode, setFilterMode] = useState<CategoryFilter>('ALL_DISAGREEMENTS');
  const [priorityFilter, setPriorityFilter] = useState<string>('ALL');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [page, setPage] = useState<number>(1);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  // Detail Drawer state
  const [selectedInvId, setSelectedInvId] = useState<string | null>(null);
  const [detail, setDetail] = useState<DisagreementDetailResponse | null>(null);
  const [explainability, setExplainability] = useState<DisagreementExplainabilityResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [savingReview, setSavingReview] = useState<boolean>(false);
  const [noteDraft, setNoteDraft] = useState<string>('');
  const [priorityDraft, setPriorityDraft] = useState<string>('MEDIUM');

  const fetchInvestigations = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params: Parameters<typeof disagreementService.list>[0] = {
        limit: PAGE_SIZE,
        offset: (page - 1) * PAGE_SIZE,
      };
      if (activeBatchId) params.batch_id = activeBatchId;
      if (filterMode === 'ALL_DISAGREEMENTS' || filterMode === 'LIGHTGBM_ONLY_FRAUD' || filterMode === 'CATBOOST_ONLY_FRAUD' || filterMode === 'BOTH_FRAUD') {
        params.disagreement_category = filterMode;
      } else if (filterMode === 'REVIEWED' || filterMode === 'PENDING') {
        params.review_status = filterMode;
      }
      if (priorityFilter !== 'ALL') {
        params.priority = priorityFilter;
      }
      if (searchTerm.trim()) {
        params.search = searchTerm.trim();
      }

      const res = await disagreementService.list(params);
      setItems(res.items);
      setTotal(res.total);
      setSummary(res.summary);
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [activeBatchId, filterMode, page, priorityFilter, searchTerm]);

  useEffect(() => {
    void fetchInvestigations();
  }, [fetchInvestigations, refreshSignal]);

  const openInvestigation = async (invId: string) => {
    setSelectedInvId(invId);
    setDetailLoading(true);
    setExplainability(null);
    try {
      const [det, exp] = await Promise.all([
        disagreementService.getDetail(invId),
        disagreementService.getExplainability(invId, 5),
      ]);
      setDetail(det);
      setExplainability(exp);
      setNoteDraft(det.investigation.analyst_notes || '');
      setPriorityDraft(det.investigation.investigation_priority);
    } catch (err: unknown) {
      toast.error(extractErrorMessage(err));
      setSelectedInvId(null);
    } finally {
      setDetailLoading(false);
    }
  };

  useEffect(() => {
    if (!selectedInvId) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setSelectedInvId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedInvId]);

  const handleStatusUpdate = async (newStatus: string) => {
    if (!detail) return;
    setSavingReview(true);
    try {
      const updated = await disagreementService.updateInvestigation(detail.investigation.investigation_id, {
        review_status: newStatus,
        investigation_priority: priorityDraft,
        analyst_notes: noteDraft.trim() || undefined,
      });
      setDetail(updated);
      toast.success(`Updated status to ${newStatus}.`);
      void fetchInvestigations();
    } catch (err: unknown) {
      toast.error(extractErrorMessage(err));
    } finally {
      setSavingReview(false);
    }
  };

  const handleSaveNote = async () => {
    if (!detail || !noteDraft.trim()) return;
    setSavingReview(true);
    try {
      const updated = await disagreementService.addNote(
        detail.investigation.investigation_id,
        noteDraft.trim()
      );
      setDetail(updated);
      toast.success('Investigation note saved to audit history.');
      void fetchInvestigations();
    } catch (err: unknown) {
      toast.error(extractErrorMessage(err));
    } finally {
      setSavingReview(false);
    }
  };

  const columns: DataTableColumn<DisagreementInvestigationItem>[] = [
    {
      key: 'txn',
      header: 'Transaction ID',
      render: (row) => (
        <div className="font-mono">
          <div className="text-text-primary font-semibold">{row.transaction_id}</div>
          <div className="text-[10px] text-text-secondary">{row.investigation_id}</div>
        </div>
      ),
    },
    {
      key: 'category',
      header: 'Category',
      render: (row) => (
        <span className="font-mono text-[11px] px-2 py-0.5 rounded-sm border border-border bg-surface-elevated text-text-primary">
          {row.disagreement_category.replace(/_/g, ' ')}
        </span>
      ),
    },
    {
      key: 'priority',
      header: 'Priority',
      render: (row) => <RiskBadge level={row.investigation_priority as 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'} />,
    },
    {
      key: 'lgb',
      header: 'LightGBM (93f)',
      render: (row) => (
        <div className="flex items-center gap-1.5 font-mono text-xs">
          <span className="tabular-nums">{(row.lightgbm_probability * 100).toFixed(2)}%</span>
          <Badge variant={row.lightgbm_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'} label={row.lightgbm_prediction} />
        </div>
      ),
    },
    {
      key: 'cb',
      header: 'CatBoost (95f)',
      render: (row) => (
        <div className="flex items-center gap-1.5 font-mono text-xs">
          <span className="tabular-nums">{(row.catboost_probability * 100).toFixed(2)}%</span>
          <Badge variant={row.catboost_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'} label={row.catboost_prediction} />
        </div>
      ),
    },
    {
      key: 'status',
      header: 'Review Status',
      render: (row) => (
        <span className="font-mono text-[11px] text-cyan">
          {row.review_status.replace(/_/g, ' ')}
        </span>
      ),
    },
    {
      key: 'action',
      header: 'Action',
      align: 'right',
      render: (row) => (
        <Button
          size="sm"
          variant="secondary"
          leftIcon={<Eye className="w-3 h-3 text-teal" aria-hidden="true" />}
          onClick={() => void openInvestigation(row.investigation_id)}
        >
          Investigate
        </Button>
      ),
    },
  ];

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="space-y-5">
      <SectionCard
        eyebrow="Cross-Model Governance"
        title="Model Disagreement Investigation"
        actions={
          activeBatchId ? (
            <span className="font-mono text-[11px] text-cyan">
              Scoped Batch: <strong>{activeBatchId}</strong>
            </span>
          ) : (
            <span className="font-mono text-[11px] text-text-secondary">
              All Persisted Disagreement Batches
            </span>
          )
        }
      >
        <div className="space-y-5">
          {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

          {/* 8 KPI Cards */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <StatCard title="Total Disagreements" value={summary.total_disagreements} subtitle="LGB-only + CB-only" accent="amber" />
            <StatCard title="LightGBM-Only Fraud" value={summary.lightgbm_only_fraud} subtitle="t* = 0.1600 (93f)" accent="cyan" />
            <StatCard title="CatBoost-Only Fraud" value={summary.catboost_only_fraud} subtitle="t* = 0.9500 (95f)" accent="red" />
            <StatCard title="Both Predict Fraud" value={summary.both_fraud} subtitle="Critical priority" accent="red" />
            <StatCard title="Both Predict Genuine" value={summary.both_genuine} subtitle="Cleared by both" accent="teal" />
            <StatCard title="Unreviewed" value={summary.unreviewed_count} subtitle="Pending / Under Review" accent="amber" />
            <StatCard title="Confirmed Fraud" value={summary.confirmed_fraud_count} subtitle="Analyst verified" accent="red" />
            <StatCard title="False Positives" value={summary.false_positive_count} subtitle="Analyst cleared" accent="teal" />
          </div>

          {/* Filter & Search Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-border-subtle">
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Filter disagreement category or review state"
                value={filterMode}
                onChange={(e) => {
                  setFilterMode(e.target.value as CategoryFilter);
                  setPage(1);
                }}
                className="aml-input font-mono text-xs"
              >
                <option value="ALL_DISAGREEMENTS">All Disagreements</option>
                <option value="LIGHTGBM_ONLY_FRAUD">LightGBM-Only Fraud</option>
                <option value="CATBOOST_ONLY_FRAUD">CatBoost-Only Fraud</option>
                <option value="BOTH_FRAUD">Both Models Agree on Fraud</option>
                <option value="REVIEWED">Reviewed</option>
                <option value="PENDING">Pending Investigation</option>
                <option value="ALL">All Queue Records</option>
              </select>

              <select
                aria-label="Filter investigation priority"
                value={priorityFilter}
                onChange={(e) => {
                  setPriorityFilter(e.target.value);
                  setPage(1);
                }}
                className="aml-input font-mono text-xs"
              >
                <option value="ALL">All Priorities</option>
                <option value="CRITICAL">CRITICAL</option>
                <option value="HIGH">HIGH</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="LOW">LOW</option>
              </select>
            </div>

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-text-secondary absolute left-2.5 top-2.5 pointer-events-none" aria-hidden="true" />
              <input
                type="text"
                value={searchTerm}
                onChange={(e) => {
                  setSearchTerm(e.target.value);
                  setPage(1);
                }}
                placeholder="Search TxID or DINV..."
                aria-label="Search disagreement investigations"
                className="aml-input pl-8 pr-3 w-56 font-mono text-xs"
              />
            </div>
          </div>

          {/* Investigation Table */}
          <DataTable
            columns={columns}
            data={items}
            keyExtractor={(row) => row.investigation_id}
            loading={loading}
            caption="Model disagreement investigation queue"
            emptyTitle="No Disagreement Investigations Found"
            emptyMessage="Run 'Compare Both Models' on a CSV batch to generate and persist disagreement investigations."
          />

          {total > PAGE_SIZE && (
            <Pagination
              currentPage={page}
              totalPages={totalPages}
              totalItems={total}
              pageSize={PAGE_SIZE}
              onPageChange={setPage}
            />
          )}
        </div>
      </SectionCard>

      {/* Investigation Detail Drawer */}
      {selectedInvId && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Disagreement Investigation Details"
          className="fixed inset-0 z-50 flex justify-end bg-black/70 backdrop-blur-xs"
          onClick={() => setSelectedInvId(null)}
        >
          <div
            className="w-full max-w-3xl h-full overflow-y-auto bg-panel border-l border-border p-6 space-y-6 text-text-primary shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between border-b border-border pb-4">
              <div>
                <div className="text-[11px] font-mono uppercase tracking-wider text-teal">
                  Disagreement Investigation Dossier
                </div>
                <h2 className="text-lg font-semibold text-text-primary mt-0.5">
                  {detail?.investigation.transaction_id || selectedInvId}
                </h2>
                <p className="text-xs font-mono text-text-secondary">
                  {selectedInvId} · Batch {detail?.investigation.batch_id || '—'}
                </p>
              </div>
              <button
                type="button"
                aria-label="Close investigation drawer"
                onClick={() => setSelectedInvId(null)}
                className="p-1.5 rounded-sm border border-border hover:border-teal text-text-secondary hover:text-text-primary"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            {detailLoading && (
              <div className="text-xs font-mono text-cyan py-8 text-center">
                Loading investigation dossier &amp; dual-model TreeSHAP attributions...
              </div>
            )}

            {!detailLoading && detail && (
              <div className="space-y-6">
                {/* A. Transaction Information */}
                <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-2">
                  <div className="text-xs font-mono font-semibold text-teal uppercase">
                    A. Transaction Information
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs font-mono">
                    <div>
                      <span className="text-text-secondary block text-[10px]">Amount</span>
                      <span>
                        {detail.investigation.transaction_amount != null
                          ? `₹${Number(detail.investigation.transaction_amount).toLocaleString()}`
                          : '—'}
                      </span>
                    </div>
                    <div>
                      <span className="text-text-secondary block text-[10px]">Type / Channel</span>
                      <span>
                        {detail.investigation.transaction_type || '—'} / {detail.investigation.channel || '—'}
                      </span>
                    </div>
                    <div>
                      <span className="text-text-secondary block text-[10px]">Timestamp</span>
                      <span>{detail.investigation.transaction_timestamp || '—'}</span>
                    </div>
                    <div>
                      <span className="text-text-secondary block text-[10px]">Sender</span>
                      <span>{detail.investigation.sender_id || 'Restricted / Unspecified'}</span>
                    </div>
                    <div>
                      <span className="text-text-secondary block text-[10px]">Receiver</span>
                      <span>{detail.investigation.receiver_id || 'Restricted / Unspecified'}</span>
                    </div>
                    <div>
                      <span className="text-text-secondary block text-[10px]">Ground Truth Label</span>
                      <span>
                        {detail.investigation.ground_truth_label === 1
                          ? 'ACTUAL FRAUD (1)'
                          : detail.investigation.ground_truth_label === 0
                            ? 'ACTUAL GENUINE (0)'
                            : 'Not Provided'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* B. Model Predictions */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-2">
                    <div className="text-xs font-mono font-semibold text-cyan">
                      LightGBM (Application-Only · 93f)
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-lg font-mono font-bold tabular-nums">
                        {(detail.investigation.lightgbm_probability * 100).toFixed(2)}%
                      </span>
                      <Badge
                        variant={detail.investigation.lightgbm_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'}
                        label={detail.investigation.lightgbm_prediction}
                      />
                    </div>
                    <div className="text-[11px] font-mono text-text-secondary">
                      Threshold t* = {detail.investigation.lightgbm_threshold.toFixed(4)} · Margin ={' '}
                      {detail.analysis.lightgbm_threshold_margin >= 0 ? '+' : ''}
                      {detail.analysis.lightgbm_threshold_margin.toFixed(4)}
                    </div>
                  </div>

                  <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-2">
                    <div className="text-xs font-mono font-semibold text-teal">
                      CatBoost (Combined · 95f)
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-lg font-mono font-bold tabular-nums">
                        {(detail.investigation.catboost_probability * 100).toFixed(2)}%
                      </span>
                      <Badge
                        variant={detail.investigation.catboost_prediction === 'FRAUD' ? 'FRAUD' : 'GENUINE'}
                        label={detail.investigation.catboost_prediction}
                      />
                    </div>
                    <div className="text-[11px] font-mono text-text-secondary">
                      Threshold t* = {detail.investigation.catboost_threshold.toFixed(4)} · Margin ={' '}
                      {detail.analysis.catboost_threshold_margin >= 0 ? '+' : ''}
                      {detail.analysis.catboost_threshold_margin.toFixed(4)}
                    </div>
                  </div>
                </div>

                {/* C. Objective Disagreement Analysis */}
                <div className="p-4 rounded-sm border border-amber/35 bg-amber/10 space-y-2 text-xs">
                  <div className="flex items-center gap-2 font-mono font-semibold text-amber">
                    <ShieldAlert className="w-4 h-4 shrink-0" />
                    <span>C. Objective Disagreement Analysis</span>
                  </div>
                  <p className="text-text-primary leading-relaxed">{detail.analysis.objective_summary}</p>
                  <div className="font-mono text-[11px] text-text-secondary space-y-1">
                    <div>
                      Probability Delta: <strong className="text-text-primary">{(detail.analysis.probability_delta * 100).toFixed(2)}%</strong> · Near Threshold:{' '}
                      <strong className="text-text-primary">{detail.analysis.near_threshold_flag ? 'Yes' : 'No'}</strong>
                    </div>
                    <div>
                      Combined-Only Features:{' '}
                      {detail.analysis.additional_features_only_in_combined
                        .map((f) => `${f}=${detail.analysis.additional_feature_values[f] ?? 'N/A'}`)
                        .join(' · ')}
                    </div>
                  </div>
                </div>

                {/* D. Dual-Model SHAP Explainability */}
                {explainability && (
                  <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-3">
                    <div className="text-xs font-mono font-semibold text-teal uppercase">
                      D. Dual-Model TreeSHAP Explainability
                    </div>
                    <p className="text-[11px] text-text-secondary">{explainability.evidence_note}</p>

                    {explainability.feature_importance_comparison.length > 0 ? (
                      <div className="overflow-x-auto border border-border rounded-sm">
                        <table className="w-full text-left text-[11px] font-mono border-collapse">
                          <thead className="bg-sidebar text-text-secondary border-b border-border">
                            <tr>
                              <th className="px-2.5 py-1.5">Feature</th>
                              <th className="px-2.5 py-1.5">Raw Value</th>
                              <th className="px-2.5 py-1.5">LightGBM SHAP</th>
                              <th className="px-2.5 py-1.5">CatBoost SHAP</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-border-subtle">
                            {explainability.feature_importance_comparison.map((fc) => (
                              <tr key={fc.feature_name}>
                                <td className="px-2.5 py-1.5 text-text-primary">{fc.feature_name}</td>
                                <td className="px-2.5 py-1.5 text-text-secondary">{String(fc.raw_value ?? '—')}</td>
                                <td className={`px-2.5 py-1.5 ${(fc.lightgbm_shap ?? 0) >= 0 ? 'text-danger' : 'text-teal'}`}>
                                  {fc.lightgbm_shap != null ? fc.lightgbm_shap.toFixed(4) : 'N/A (93f)'}
                                </td>
                                <td className={`px-2.5 py-1.5 ${(fc.catboost_shap ?? 0) >= 0 ? 'text-danger' : 'text-teal'}`}>
                                  {fc.catboost_shap != null ? fc.catboost_shap.toFixed(4) : 'Unavailable'}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div className="text-xs font-mono text-amber">
                        {explainability.lightgbm_explanation.unavailable_reason ||
                          explainability.catboost_explanation.unavailable_reason ||
                          'SHAP explanation unavailable.'}
                      </div>
                    )}
                  </div>
                )}

                {/* E. Analyst Review Workflow */}
                <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 text-xs font-mono font-semibold text-cyan uppercase">
                      <CheckCircle2 className="w-4 h-4" />
                      <span>E. Analyst Review Workflow</span>
                    </div>
                    <div className="flex items-center gap-2 text-[11px] font-mono">
                      <span>Priority:</span>
                      <select
                        aria-label="Update investigation priority"
                        value={priorityDraft}
                        onChange={(e) => setPriorityDraft(e.target.value)}
                        className="aml-input text-xs font-mono py-1"
                      >
                        <option value="CRITICAL">CRITICAL</option>
                        <option value="HIGH">HIGH</option>
                        <option value="MEDIUM">MEDIUM</option>
                        <option value="LOW">LOW</option>
                      </select>
                    </div>
                  </div>

                  <textarea
                    rows={3}
                    value={noteDraft}
                    onChange={(e) => setNoteDraft(e.target.value)}
                    placeholder="Record investigation evidence, merchant verification, or rationale..."
                    className="aml-input w-full text-xs font-mono"
                  />

                  <div className="flex flex-wrap items-center gap-2">
                    <Button size="sm" variant="secondary" disabled={savingReview} onClick={() => void handleSaveNote()}>
                      Save Note
                    </Button>
                    <Button size="sm" variant="secondary" disabled={savingReview} onClick={() => void handleStatusUpdate('PENDING')}>
                      Pending
                    </Button>
                    <Button size="sm" variant="secondary" disabled={savingReview} onClick={() => void handleStatusUpdate('UNDER_REVIEW')}>
                      Under Review
                    </Button>
                    <Button size="sm" variant="danger" disabled={savingReview} onClick={() => void handleStatusUpdate('CONFIRMED_FRAUD')}>
                      Confirmed Fraud
                    </Button>
                    <Button size="sm" variant="primary" disabled={savingReview} onClick={() => void handleStatusUpdate('FALSE_POSITIVE')}>
                      False Positive
                    </Button>
                    <Button size="sm" variant="outline" disabled={savingReview} onClick={() => void handleStatusUpdate('INCONCLUSIVE')}>
                      Inconclusive
                    </Button>
                  </div>
                </div>

                {/* F. Investigation History Timeline */}
                <div className="p-4 rounded-sm border border-border bg-surface-elevated space-y-2">
                  <div className="flex items-center gap-2 text-xs font-mono font-semibold text-text-primary uppercase">
                    <Clock className="w-4 h-4 text-teal" />
                    <span>F. Audit History Timeline</span>
                  </div>
                  <div className="space-y-2 max-h-48 overflow-y-auto">
                    {detail.history.map((h) => (
                      <div key={h.id} className="p-2.5 rounded-sm bg-sidebar border border-border-subtle text-[11px] font-mono space-y-0.5">
                        <div className="flex items-center justify-between text-text-secondary">
                          <span>
                            <strong className="text-teal">{h.action_type}</strong> by {h.actor_username || `User #${h.actor_user_id ?? '—'}`}
                          </span>
                          <span>{new Date(h.created_at).toLocaleString()}</span>
                        </div>
                        {(h.previous_status || h.new_status) && (
                          <div className="text-text-primary">
                            Status: {h.previous_status || '—'} → <strong>{h.new_status || '—'}</strong> · Priority:{' '}
                            {h.previous_priority || '—'} → <strong>{h.new_priority || '—'}</strong>
                          </div>
                        )}
                        {h.notes && (
                          <div className="text-text-secondary flex items-start gap-1">
                            <FileText className="w-3 h-3 mt-0.5 shrink-0" />
                            <span>{h.notes}</span>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
