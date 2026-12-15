import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate, useSearchParams } from 'react-router-dom';
import {
  Crosshair,
  ExternalLink,
  Eye,
  FileText,
  Filter,
  RotateCcw,
  Search,
  User,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { extractErrorMessage } from '../services/api';
import { predictionHistoryService } from '../services/predictionHistoryService';
import { transactionService } from '../services/transactionService';
import type {
  PredictionResponseItem,
  TransactionDetailResponse,
  TransactionResponseItem,
} from '../types/api';
import { AlertStatusBadge, Badge, RiskBadge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { PageHeader } from '../components/common/PageHeader';
import { Pagination } from '../components/common/Pagination';
import { SectionCard } from '../components/common/SectionCard';
import { useToast } from '../components/common/ToastProvider';

const PAGE_SIZE = 15;

interface ServerFilterState {
  senderId: string;
  receiverId: string;
  status: string;
  minAmount: string;
  maxAmount: string;
}

const EMPTY_FILTERS: ServerFilterState = {
  senderId: '',
  receiverId: '',
  status: '',
  minAmount: '',
  maxAmount: '',
};

export const Transactions: React.FC = () => {
  const navigate = useNavigate();
  const toast = useToast();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';
  const [searchParams] = useSearchParams();
  const urlQuery = searchParams.get('search') || '';

  const [transactions, setTransactions] = useState<TransactionResponseItem[]>([]);
  const [predictions, setPredictions] = useState<PredictionResponseItem[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [offset, setOffset] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Server-side query parameters vs draft inputs
  const [draftFilters, setDraftFilters] = useState<ServerFilterState>({
    ...EMPTY_FILTERS,
    senderId: urlQuery && !urlQuery.toUpperCase().startsWith('TXN_') ? urlQuery : '',
  });
  const [appliedFilters, setAppliedFilters] = useState<ServerFilterState>({
    ...EMPTY_FILTERS,
    senderId: urlQuery && !urlQuery.toUpperCase().startsWith('TXN_') ? urlQuery : '',
  });

  // Direct server-side exact TxID lookup + explicit loaded-page substring filter
  const [exactTxnLookup, setExactTxnLookup] = useState<string>(
    urlQuery && urlQuery.toUpperCase().startsWith('TXN_') ? urlQuery : ''
  );
  const [pageSliceFilter, setPageSliceFilter] = useState<string>(urlQuery);

  // Accessible Detail Modal
  const [selectedTxnId, setSelectedTxnId] = useState<string | null>(null);
  const [detailData, setDetailData] = useState<TransactionDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState<boolean>(false);
  const [detailError, setDetailError] = useState<string | null>(null);
  const modalRef = useRef<HTMLDivElement | null>(null);
  const modalCloseBtnRef = useRef<HTMLButtonElement | null>(null);
  const modalOpenerRef = useRef<HTMLElement | null>(null);

  const fetchTransactions = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const parsedMin = appliedFilters.minAmount ? parseFloat(appliedFilters.minAmount) : undefined;
      const parsedMax = appliedFilters.maxAmount ? parseFloat(appliedFilters.maxAmount) : undefined;

      const [res, predRes] = await Promise.all([
        transactionService.listTransactions({
          limit: PAGE_SIZE,
          offset,
          sender_id: appliedFilters.senderId.trim() || undefined,
          receiver_id: appliedFilters.receiverId.trim() || undefined,
          transaction_status: appliedFilters.status.trim() || undefined,
          min_amount: Number.isFinite(parsedMin) ? parsedMin : undefined,
          max_amount: Number.isFinite(parsedMax) ? parsedMax : undefined,
        }),
        predictionHistoryService.listPredictions({ limit: 100 }),
      ]);

      setTransactions(res.transactions);
      setPredictions(predRes.predictions);
      setTotal(res.total);
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [offset, appliedFilters]);

  useEffect(() => {
    fetchTransactions();
  }, [fetchTransactions]);

  // Accessible modal dialog lifecycle (Escape, scroll lock, inert #root, Tab trap, focus restore)
  useEffect(() => {
    if (!selectedTxnId) return;

    modalOpenerRef.current = document.activeElement as HTMLElement | null;
    const rootEl = document.getElementById('root');
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (rootEl) {
      rootEl.setAttribute('inert', '');
      rootEl.setAttribute('aria-hidden', 'true');
    }

    const focusTimer = window.setTimeout(() => {
      modalCloseBtnRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setSelectedTxnId(null);
        return;
      }

      if (e.key === 'Tab' && modalRef.current) {
        const focusables = Array.from(
          modalRef.current.querySelectorAll<HTMLElement>(
            'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey) {
          if (document.activeElement === first || !modalRef.current.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last || !modalRef.current.contains(document.activeElement)) {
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
      modalOpenerRef.current?.focus();
    };
  }, [selectedTxnId]);

  const predByTxn = useMemo(() => {
    const map = new Map<string, PredictionResponseItem>();
    predictions.forEach((p) => {
      if (!map.has(p.transaction_id)) map.set(p.transaction_id, p);
    });
    return map;
  }, [predictions]);

  const displayedPageRows = useMemo(() => {
    const needle = pageSliceFilter.trim().toLowerCase();
    if (!needle) return transactions;
    return transactions.filter(
      (t) =>
        t.transaction_id.toLowerCase().includes(needle) ||
        (t.sender_id && t.sender_id.toLowerCase().includes(needle)) ||
        (t.receiver_id && t.receiver_id.toLowerCase().includes(needle))
    );
  }, [transactions, pageSliceFilter]);

  const handleApplyServerFilters = (e: React.FormEvent) => {
    e.preventDefault();
    const minVal = draftFilters.minAmount ? parseFloat(draftFilters.minAmount) : null;
    const maxVal = draftFilters.maxAmount ? parseFloat(draftFilters.maxAmount) : null;
    if (minVal !== null && maxVal !== null && minVal > maxVal) {
      toast.error('Minimum amount cannot exceed maximum amount.');
      return;
    }
    setOffset(0);
    setAppliedFilters({ ...draftFilters });
  };

  const handleResetFilters = () => {
    setDraftFilters(EMPTY_FILTERS);
    setAppliedFilters(EMPTY_FILTERS);
    setPageSliceFilter('');
    setExactTxnLookup('');
    setOffset(0);
    toast.info('Cleared all ledger filters.');
  };

  const handleOpenDetail = async (txnId: string) => {
    const cleanedId = txnId.trim();
    if (!cleanedId) return;
    setSelectedTxnId(cleanedId);
    setDetailData(null);
    try {
      setDetailLoading(true);
      setDetailError(null);
      const res = await transactionService.getTransactionDetail(cleanedId);
      setDetailData(res);
    } catch (err: unknown) {
      setDetailError(extractErrorMessage(err));
    } finally {
      setDetailLoading(false);
    }
  };

  const handleExactLookupSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!exactTxnLookup.trim()) {
      toast.warning('Enter an exact Transaction ID (e.g. TXN_...) to query PostgreSQL.');
      return;
    }
    handleOpenDetail(exactTxnLookup.trim());
  };

  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  const columns: DataTableColumn<TransactionResponseItem>[] = [
    {
      key: 'txn_id',
      header: 'Transaction ID',
      render: (txn) => (
        <span className="font-mono font-medium text-text-primary whitespace-nowrap">
          {txn.transaction_id}
        </span>
      ),
    },
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (txn) => (
        <span className="font-mono text-[11px] text-text-secondary whitespace-nowrap">
          {new Date(txn.transaction_timestamp).toLocaleString()}
        </span>
      ),
    },
    {
      key: 'amount',
      header: 'Amount',
      align: 'right',
      render: (txn) => (
        <span className="font-mono font-semibold text-text-primary tabular-nums whitespace-nowrap">
          ₹{txn.transaction_amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </span>
      ),
    },
    {
      key: 'entities',
      header: 'Sender → Receiver',
      render: (txn) => (
        <span className="font-mono text-[11px] text-text-secondary">
          {txn.sender_id || txn.sender_bank || '—'} → {txn.receiver_id || txn.receiver_bank || '—'}
        </span>
      ),
    },
    {
      key: 'channel',
      header: 'Channel',
      render: (txn) => (
        <Badge variant="default" label={txn.transaction_channel || 'UPI'} />
      ),
    },
    {
      key: 'risk',
      header: 'Risk',
      render: (txn) => {
        const pred = predByTxn.get(txn.transaction_id);
        return pred ? <RiskBadge level={pred.risk_level} /> : <span className="text-text-muted">—</span>;
      },
    },
    {
      key: 'probability',
      header: 'Probability',
      align: 'right',
      render: (txn) => {
        const pred = predByTxn.get(txn.transaction_id);
        if (!pred) return <span className="font-mono text-text-muted">—</span>;
        return (
          <span
            className={`font-mono font-semibold tabular-nums ${
              pred.predicted_class === 1 ? 'text-fraud' : 'text-teal'
            }`}
          >
            {(pred.calibrated_probability * 100).toFixed(2)}%
          </span>
        );
      },
    },
    {
      key: 'actions',
      header: 'Actions',
      align: 'right',
      render: (txn) => (
        <div className="inline-flex items-center gap-1.5">
          <Button
            size="sm"
            variant="secondary"
            leftIcon={<Eye className="w-3 h-3" aria-hidden="true" />}
            onClick={(e) => {
              e.stopPropagation();
              handleOpenDetail(txn.transaction_id);
            }}
          >
            Quick View
          </Button>
          <Button
            size="sm"
            variant="outline"
            leftIcon={<ExternalLink className="w-3 h-3 text-teal" aria-hidden="true" />}
            onClick={(e) => {
              e.stopPropagation();
              navigate(`/investigations/${encodeURIComponent(txn.transaction_id)}`);
            }}
          >
            Investigate
          </Button>
        </div>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Transaction Monitoring // PostgreSQL Ledger"
        title="Transaction Monitoring & Audit Ledger"
        description="Owner-scoped PostgreSQL transaction history with server-side entity/amount queries, direct Transaction ID lookup, and prediction inspection."
        actions={
          !isViewer ? (
            <Button
              variant="primary"
              size="sm"
              leftIcon={<Crosshair className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={() => navigate('/predict')}
            >
              Score New Transaction
            </Button>
          ) : undefined
        }
      />

      {error && (
        <ErrorBanner
          message={error}
          onRetry={fetchTransactions}
          onDismiss={() => setError(null)}
        />
      )}

      {/* Server-Side Query Controls & Direct Exact TxID Lookup */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <SectionCard
          className="xl:col-span-8"
          eyebrow="Global PostgreSQL Query"
          title="Server-Side Ledger Filters"
          description="Queries all permitted database records matching exact Sender ID, exact Receiver ID, status, or amount bounds."
        >
          <form onSubmit={handleApplyServerFilters} className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
            <div className="lg:col-span-2 relative">
              <User
                className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                placeholder="Exact Sender ID..."
                aria-label="Exact Sender ID filter"
                value={draftFilters.senderId}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, senderId: e.target.value }))
                }
                className="aml-input pl-9 font-mono"
              />
            </div>

            <div className="lg:col-span-2 relative">
              <User
                className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                placeholder="Exact Receiver ID..."
                aria-label="Exact Receiver ID filter"
                value={draftFilters.receiverId}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, receiverId: e.target.value }))
                }
                className="aml-input pl-9 font-mono"
              />
            </div>

            <div>
              <input
                type="number"
                min="0"
                step="any"
                placeholder="Min ₹"
                aria-label="Minimum amount filter"
                value={draftFilters.minAmount}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, minAmount: e.target.value }))
                }
                className="aml-input font-mono"
              />
            </div>

            <div>
              <input
                type="number"
                min="0"
                step="any"
                placeholder="Max ₹"
                aria-label="Maximum amount filter"
                value={draftFilters.maxAmount}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, maxAmount: e.target.value }))
                }
                className="aml-input font-mono"
              />
            </div>

            <div className="sm:col-span-2 lg:col-span-6 flex flex-wrap items-center justify-between gap-2 pt-1">
              <span className="text-[11px] font-mono text-text-secondary">
                {total.toLocaleString()} total matching PostgreSQL record(s)
              </span>
              <div className="flex items-center gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  leftIcon={<RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />}
                  onClick={handleResetFilters}
                >
                  Reset
                </Button>
                <Button
                  type="submit"
                  size="sm"
                  variant="primary"
                  leftIcon={<Filter className="w-3.5 h-3.5" aria-hidden="true" />}
                >
                  Apply Server Filters
                </Button>
              </div>
            </div>
          </form>
        </SectionCard>

        <SectionCard
          className="xl:col-span-4"
          eyebrow="Direct Record Retrieval"
          title="Exact Transaction ID Lookup"
          description="Fetches any permitted transaction across all pages directly via GET /transactions/{id}."
        >
          <form onSubmit={handleExactLookupSubmit} className="space-y-3">
            <div className="relative">
              <Search
                className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                placeholder="Enter exact TxID (e.g. TXN_...)..."
                aria-label="Exact Transaction ID lookup"
                value={exactTxnLookup}
                onChange={(e) => setExactTxnLookup(e.target.value)}
                className="aml-input pl-9 font-mono"
              />
            </div>
            <Button type="submit" size="sm" variant="secondary" fullWidth>
              Lookup Exact Transaction ID
            </Button>
          </form>
        </SectionCard>
      </div>

      {/* Paginated Ledger Table with Honest Loaded-Page Substring Filter */}
      <SectionCard
        noPadding
        eyebrow={`Ledger Page ${currentPage} of ${totalPages}`}
        title={`Evaluated Transactions (${displayedPageRows.length} shown on this page)`}
        description="Note: Quick text filter searches only the 15 rows currently loaded on this page; use Server-Side Filters or Exact TxID Lookup above to search across all pages."
        actions={
          <div className="relative w-full sm:w-64">
            <Search
              className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              placeholder={`Filter current ${transactions.length} page rows...`}
              aria-label="Filter currently loaded page rows"
              value={pageSliceFilter}
              onChange={(e) => setPageSliceFilter(e.target.value)}
              className="aml-input pl-9 font-mono"
            />
          </div>
        }
      >
        <DataTable
          columns={columns}
          data={displayedPageRows}
          keyExtractor={(txn) => txn.id}
          loading={loading}
          skeletonRows={6}
          caption="PostgreSQL transaction monitoring ledger"
          emptyTitle="No Transactions on This Page"
          emptyMessage={
            pageSliceFilter
              ? `No rows on page ${currentPage} match "${pageSliceFilter}". Clear the page filter or query directly above.`
              : 'No transaction records match the active server-side query filters.'
          }
          emptyActionText={pageSliceFilter ? 'Clear Page Filter' : undefined}
          onEmptyAction={pageSliceFilter ? () => setPageSliceFilter('') : undefined}
          onRowClick={(txn) => handleOpenDetail(txn.transaction_id)}
          className="border-0 shadow-none rounded-none"
        />

        {total > 0 && (
          <Pagination
            currentPage={currentPage}
            totalPages={totalPages}
            totalItems={total}
            pageSize={PAGE_SIZE}
            onPageChange={(nextPage) => setOffset((nextPage - 1) * PAGE_SIZE)}
          />
        )}
      </SectionCard>

      {/* Accessible Quick Detail Modal */}
      {selectedTxnId &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-[#071321]/80 p-4 backdrop-blur-sm"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) {
                setSelectedTxnId(null);
              }
            }}
          >
            <div
              ref={modalRef}
              role="dialog"
              aria-modal="true"
              aria-labelledby="txn-detail-modal-title"
              className="aml-modal-surface w-full max-w-2xl p-6 space-y-5 max-h-[90vh] overflow-y-auto"
            >
              <div className="flex items-start justify-between border-b border-border pb-3">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-teal block">
                    PostgreSQL Record Detail
                  </span>
                  <h2
                    id="txn-detail-modal-title"
                    className="font-heading text-base font-semibold text-text-primary flex items-center gap-2 mt-0.5"
                  >
                    <FileText className="h-4 w-4 text-teal shrink-0" aria-hidden="true" />
                    <span>{selectedTxnId}</span>
                  </h2>
                </div>
                <button
                  ref={modalCloseBtnRef}
                  type="button"
                  onClick={() => setSelectedTxnId(null)}
                  aria-label="Close transaction detail modal"
                  className="min-h-[34px] min-w-[34px] inline-flex items-center justify-center rounded-sm text-text-secondary hover:bg-surface-elevated hover:text-text-primary transition-colors"
                >
                  <X className="h-5 w-5" aria-hidden="true" />
                </button>
              </div>

              {detailLoading ? (
                <LoadingSpinner message="Loading transaction detail..." />
              ) : detailError ? (
                <ErrorBanner message={detailError} />
              ) : detailData ? (
                <div className="space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 rounded-sm bg-surface-elevated border border-border p-4 text-xs font-mono">
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Amount</span>
                      <p className="text-base font-semibold text-text-primary tabular-nums mt-0.5">
                        ₹{detailData.transaction.transaction_amount.toLocaleString()}
                      </p>
                    </div>
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Sender</span>
                      <p className="text-text-primary truncate mt-0.5">
                        {detailData.transaction.sender_id || '—'}
                      </p>
                    </div>
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Receiver</span>
                      <p className="text-text-primary truncate mt-0.5">
                        {detailData.transaction.receiver_id || '—'}
                      </p>
                    </div>
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Channel</span>
                      <p className="text-text-primary mt-0.5">
                        {detailData.transaction.transaction_channel || 'UPI'}
                      </p>
                    </div>
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Status</span>
                      <p className="text-text-primary mt-0.5">
                        {detailData.transaction.transaction_status}
                      </p>
                    </div>
                    <div>
                      <span className="text-text-secondary text-[10px] uppercase block">Timestamp</span>
                      <p className="text-text-primary text-[11px] mt-0.5">
                        {new Date(detailData.transaction.transaction_timestamp).toLocaleString()}
                      </p>
                    </div>
                  </div>

                  {detailData.predictions.length > 0 && (
                    <div className="space-y-2">
                      <span className="font-mono text-[10px] uppercase tracking-wider text-text-secondary block">
                        Evaluated Predictions ({detailData.predictions.length})
                      </span>
                      {detailData.predictions.map((p) => (
                        <div
                          key={p.id}
                          className="rounded-sm border border-border bg-surface-elevated p-3.5 text-xs font-mono flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                        >
                          <div className="space-y-1">
                            <div className="flex flex-wrap items-center gap-2">
                              <span className="font-semibold text-text-primary">{p.model_name}</span>
                              <RiskBadge level={p.risk_level} />
                            </div>
                            <div className="text-[11px] text-text-secondary tabular-nums">
                              Calibrated: {(p.calibrated_probability * 100).toFixed(2)}% · Margin:{' '}
                              {p.raw_model_score.toFixed(4)} log-odds
                            </div>
                          </div>
                          <Button
                            size="sm"
                            variant="primary"
                            rightIcon={<ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />}
                            onClick={() => {
                              const id = detailData.transaction.transaction_id;
                              setSelectedTxnId(null);
                              navigate(`/investigations/${encodeURIComponent(id)}`);
                            }}
                          >
                            Open Investigation
                          </Button>
                        </div>
                      ))}
                    </div>
                  )}

                  {detailData.alerts.length > 0 && (
                    <div className="space-y-2">
                      <span className="font-mono text-[10px] uppercase tracking-wider text-text-secondary block">
                        Associated Fraud Alerts ({detailData.alerts.length})
                      </span>
                      {detailData.alerts.map((a) => (
                        <div
                          key={a.id}
                          className="rounded-sm border border-border bg-sidebar p-3 text-xs flex items-center justify-between gap-3"
                        >
                          <span className="text-text-secondary truncate">{a.alert_description}</span>
                          <AlertStatusBadge status={a.alert_status} />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              ) : null}
            </div>
          </div>,
          document.body
        )}
    </div>
  );
};
