import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Activity, Calendar, Search, ShieldAlert, X } from 'lucide-react';
import type { AuditLogItem, UserPublic } from '../../types/auth';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { DataTable, type DataTableColumn } from '../common/DataTable';
import { Pagination } from '../common/Pagination';
import { SectionCard } from '../common/SectionCard';
import {
  auditOutcomeBadgeVariant,
  buildUserLookupMap,
  formatUserIdentity,
  isSecurityAuditEvent,
} from './auditClassification';

export interface AuditLogViewerPanelProps {
  logs: AuditLogItem[];
  totalServerCount: number;
  users: UserPublic[];
  loading: boolean;
  inspectedLog: AuditLogItem | null;
  onInspectLog: (log: AuditLogItem | null) => void;
}

const LOGS_PER_PAGE = 15;
type AuditCategory = 'ALL' | 'SECURITY' | 'ACTIVITY';
type AuditDateRange = 'ALL' | '24H' | '7D' | 'CUSTOM';

export const AuditLogViewerPanel: React.FC<AuditLogViewerPanelProps> = ({
  logs,
  totalServerCount,
  users,
  loading,
  inspectedLog,
  onInspectLog,
}) => {
  const [categoryFilter, setCategoryFilter] = useState<AuditCategory>('ALL');
  const [eventTypeFilter, setEventTypeFilter] = useState<string>('ALL');
  const [userFilter, setUserFilter] = useState<string>('ALL');
  const [dateRange, setDateRange] = useState<AuditDateRange>('ALL');
  const [fromDate, setFromDate] = useState<string>('');
  const [toDate, setToDate] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [page, setPage] = useState<number>(1);
  const [referenceNowMs, setReferenceNowMs] = useState<number>(() => Date.now());

  const modalRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setReferenceNowMs(Date.now());
    }, 0);
    return () => window.clearTimeout(t);
  }, [logs, dateRange]);

  const userMap = useMemo(() => buildUserLookupMap(users), [users]);

  const distinctEventTypes = useMemo(() => {
    const set = new Set<string>();
    logs.forEach((l) => {
      if (l.event_type) set.add(l.event_type);
    });
    return Array.from(set).sort();
  }, [logs]);

  const filteredLogs = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();

    return logs.filter((log) => {
      const isSecurity = isSecurityAuditEvent(log);
      if (categoryFilter === 'SECURITY' && !isSecurity) return false;
      if (categoryFilter === 'ACTIVITY' && isSecurity) return false;
      if (eventTypeFilter !== 'ALL' && log.event_type !== eventTypeFilter) return false;

      if (userFilter !== 'ALL') {
        const uid = Number(userFilter);
        if (log.user_id !== uid && log.actor_user_id !== uid) return false;
      }

      const logMs = new Date(log.created_at).getTime();
      if (dateRange === '24H' && referenceNowMs - logMs > 24 * 60 * 60 * 1000) return false;
      if (dateRange === '7D' && referenceNowMs - logMs > 7 * 24 * 60 * 60 * 1000) return false;
      if (dateRange === 'CUSTOM') {
        if (fromDate) {
          const start = new Date(fromDate).getTime();
          if (!Number.isNaN(start) && logMs < start) return false;
        }
        if (toDate) {
          const end = new Date(`${toDate}T23:59:59`).getTime();
          if (!Number.isNaN(end) && logMs > end) return false;
        }
      }

      if (!q) return true;
      const userStr = formatUserIdentity(log.user_id, userMap).toLowerCase();
      const actorStr = formatUserIdentity(log.actor_user_id, userMap).toLowerCase();
      const detailsStr = log.details_json ? JSON.stringify(log.details_json).toLowerCase() : '';
      return (
        log.event_type.toLowerCase().includes(q) ||
        log.outcome.toLowerCase().includes(q) ||
        userStr.includes(q) ||
        actorStr.includes(q) ||
        (log.ip_address || '').toLowerCase().includes(q) ||
        detailsStr.includes(q)
      );
    });
  }, [
    logs,
    categoryFilter,
    eventTypeFilter,
    userFilter,
    dateRange,
    fromDate,
    toDate,
    searchQuery,
    userMap,
    referenceNowMs,
  ]);

  const totalPages = Math.max(1, Math.ceil(filteredLogs.length / LOGS_PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const paginatedLogs = useMemo(() => {
    const start = (safePage - 1) * LOGS_PER_PAGE;
    return filteredLogs.slice(start, start + LOGS_PER_PAGE);
  }, [filteredLogs, safePage]);

  useEffect(() => {
    if (!inspectedLog) return;
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    const rootEl = document.getElementById('root');
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (rootEl) {
      rootEl.setAttribute('inert', '');
      rootEl.setAttribute('aria-hidden', 'true');
    }

    const focusTimer = window.setTimeout(() => {
      closeBtnRef.current?.focus();
    }, 0);

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onInspectLog(null);
      } else if (e.key === 'Tab' && modalRef.current) {
        const focusables = Array.from(
          modalRef.current.querySelectorAll<HTMLElement>(
            'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      document.removeEventListener('keydown', onKeyDown);
      document.body.style.overflow = prevOverflow;
      if (rootEl) {
        rootEl.removeAttribute('inert');
        rootEl.removeAttribute('aria-hidden');
      }
      prevFocusRef.current?.focus();
    };
  }, [inspectedLog, onInspectLog]);

  const columns: DataTableColumn<AuditLogItem>[] = [
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (log) => (
        <span className="font-mono text-[11px] text-text-secondary whitespace-nowrap">
          {new Date(log.created_at).toLocaleString()}
        </span>
      ),
    },
    {
      key: 'category',
      header: 'Class',
      render: (log) =>
        isSecurityAuditEvent(log) ? (
          <Badge variant="HIGH" label="Security Event" />
        ) : (
          <Badge variant="UNDER_REVIEW" label="Account Activity" />
        ),
    },
    {
      key: 'event_type',
      header: 'Event Type',
      render: (log) => (
        <span className="font-mono text-xs font-semibold text-text-primary">{log.event_type}</span>
      ),
    },
    {
      key: 'outcome',
      header: 'Outcome',
      render: (log) => <Badge variant={auditOutcomeBadgeVariant(log.outcome)} label={log.outcome} />,
    },
    {
      key: 'user_actor',
      header: 'User / Actor',
      render: (log) => (
        <div className="font-mono text-[11px] text-text-secondary">
          <div>User: {formatUserIdentity(log.user_id, userMap)}</div>
          <div className="text-[10px] text-text-muted">
            Actor: {formatUserIdentity(log.actor_user_id, userMap)}
          </div>
        </div>
      ),
    },
    {
      key: 'ip',
      header: 'IP Address',
      render: (log) => (
        <span className="font-mono text-[11px] text-text-secondary">{log.ip_address || '—'}</span>
      ),
    },
    {
      key: 'inspect',
      header: 'Inspect',
      align: 'right',
      render: (log) => (
        <Button
          size="sm"
          variant="outline"
          onClick={(e) => {
            e.stopPropagation();
            onInspectLog(log);
          }}
        >
          Details
        </Button>
      ),
    },
  ];

  const clearAuditFilters = () => {
    setCategoryFilter('ALL');
    setEventTypeFilter('ALL');
    setUserFilter('ALL');
    setDateRange('ALL');
    setFromDate('');
    setToDate('');
    setSearchQuery('');
    setPage(1);
  };

  return (
    <div className="space-y-4">
      <SectionCard
        eyebrow="Immutable Security & Authentication Trail"
        title="Security Audit Log Viewer"
        description={`Showing ${filteredLogs.length} matching events from the ${logs.length} most recent PostgreSQL audit entries (${totalServerCount.toLocaleString()} total in log). Zero passwords, hashes, session secrets, or recovery tokens are logged.`}
        noPadding
        actions={
          <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs">
            {(
              [
                { id: 'ALL', label: 'All Events' },
                { id: 'SECURITY', label: 'Security Events' },
                { id: 'ACTIVITY', label: 'Account Activity' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  setCategoryFilter(tab.id);
                  setPage(1);
                }}
                className={`px-2.5 py-1.5 rounded-sm transition border ${
                  categoryFilter === tab.id
                    ? tab.id === 'SECURITY'
                      ? 'bg-amber/20 text-amber border-amber/50 font-semibold'
                      : 'bg-teal text-canvas border-teal font-semibold'
                    : 'bg-surface border-border text-text-secondary hover:text-text-primary'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        }
      >
        {/* Multi-Facet Filter Bar */}
        <div className="p-4 border-b border-border bg-sidebar/70 space-y-2.5">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs font-mono">
            <div className="relative">
              <Search
                className="w-3.5 h-3.5 text-text-secondary absolute left-3 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="text"
                aria-label="Search audit logs"
                placeholder="Search event, IP, user, details..."
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setPage(1);
                }}
                className="aml-input pl-9"
              />
            </div>

            <select
              aria-label="Filter by audit event type"
              value={eventTypeFilter}
              onChange={(e) => {
                setEventTypeFilter(e.target.value);
                setPage(1);
              }}
              className="aml-input"
            >
              <option value="ALL">All Event Types ({distinctEventTypes.length})</option>
              {distinctEventTypes.map((ev) => (
                <option key={ev} value={ev}>
                  {ev}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter audit logs by user"
              value={userFilter}
              onChange={(e) => {
                setUserFilter(e.target.value);
                setPage(1);
              }}
              className="aml-input"
            >
              <option value="ALL">All Users &amp; Actors</option>
              {users.map((u) => (
                <option key={u.id} value={String(u.id)}>
                  @{u.username} (#{u.id})
                </option>
              ))}
            </select>

            <select
              aria-label="Filter audit logs by date window"
              value={dateRange}
              onChange={(e) => {
                setDateRange(e.target.value as AuditDateRange);
                setPage(1);
              }}
              className="aml-input"
            >
              <option value="ALL">All Loaded Dates</option>
              <option value="24H">Last 24 Hours</option>
              <option value="7D">Last 7 Days</option>
              <option value="CUSTOM">Custom Date Range</option>
            </select>
          </div>

          {dateRange === 'CUSTOM' && (
            <div className="flex flex-wrap items-center gap-3 pt-1 text-xs font-mono">
              <label className="inline-flex items-center gap-1.5 text-text-secondary">
                <Calendar className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />
                From:
                <input
                  type="date"
                  value={fromDate}
                  onChange={(e) => {
                    setFromDate(e.target.value);
                    setPage(1);
                  }}
                  className="aml-input w-auto"
                />
              </label>
              <label className="inline-flex items-center gap-1.5 text-text-secondary">
                To:
                <input
                  type="date"
                  value={toDate}
                  onChange={(e) => {
                    setToDate(e.target.value);
                    setPage(1);
                  }}
                  className="aml-input w-auto"
                />
              </label>
            </div>
          )}
        </div>

        <DataTable
          columns={columns}
          data={paginatedLogs}
          keyExtractor={(log) => log.id}
          loading={loading && logs.length === 0}
          skeletonRows={6}
          caption="PostgreSQL authentication and RBAC audit logs"
          emptyTitle="No Matching Audit Events"
          emptyMessage="No authentication or governance events match the selected filters."
          emptyActionText="Clear Audit Filters"
          onEmptyAction={clearAuditFilters}
          onRowClick={(log) => onInspectLog(log)}
          className="border-0 shadow-none rounded-none"
        />

        {filteredLogs.length > 0 && (
          <div className="px-4 py-3 border-t border-border bg-surface-elevated">
            <Pagination
              currentPage={safePage}
              totalPages={totalPages}
              totalItems={filteredLogs.length}
              pageSize={LOGS_PER_PAGE}
              onPageChange={(next) => setPage(next)}
            />
          </div>
        )}
      </SectionCard>

      {/* Accessible Audit Event Detail Modal */}
      {inspectedLog &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="fixed inset-0 z-50 bg-[#071321]/80 backdrop-blur-sm flex items-center justify-center p-4"
            onMouseDown={(e) => {
              if (e.target === e.currentTarget) {
                onInspectLog(null);
              }
            }}
          >
            <div
              ref={modalRef}
              role="dialog"
              aria-modal="true"
              aria-labelledby="audit-detail-title"
              className="aml-modal-surface max-w-xl w-full max-h-[85vh] overflow-y-auto p-6 space-y-4"
            >
              <div className="flex items-start justify-between border-b border-border pb-3">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-cyan">
                    Audit Log Event #{inspectedLog.id}
                  </span>
                  <h3
                    id="audit-detail-title"
                    className="text-base font-bold font-mono text-text-primary mt-0.5 flex items-center gap-2"
                  >
                    {isSecurityAuditEvent(inspectedLog) ? (
                      <ShieldAlert className="w-4 h-4 text-amber" aria-hidden="true" />
                    ) : (
                      <Activity className="w-4 h-4 text-teal" aria-hidden="true" />
                    )}
                    {inspectedLog.event_type}
                  </h3>
                </div>
                <button
                  ref={closeBtnRef}
                  type="button"
                  onClick={() => onInspectLog(null)}
                  aria-label="Close audit event details"
                  className="p-1.5 text-text-secondary hover:text-text-primary rounded-sm hover:bg-surface-elevated"
                >
                  <X className="w-4 h-4" aria-hidden="true" />
                </button>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">
                    Classification
                  </span>
                  <div className="mt-1">
                    {isSecurityAuditEvent(inspectedLog) ? (
                      <Badge variant="HIGH" label="Security Event" />
                    ) : (
                      <Badge variant="UNDER_REVIEW" label="Account Activity" />
                    )}
                  </div>
                </div>
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">Outcome</span>
                  <div className="mt-1">
                    <Badge
                      variant={auditOutcomeBadgeVariant(inspectedLog.outcome)}
                      label={inspectedLog.outcome}
                    />
                  </div>
                </div>
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">
                    Target Account
                  </span>
                  <span className="text-text-primary mt-0.5 block">
                    {formatUserIdentity(inspectedLog.user_id, userMap)}
                  </span>
                </div>
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">
                    Acting Principal
                  </span>
                  <span className="text-text-primary mt-0.5 block">
                    {formatUserIdentity(inspectedLog.actor_user_id, userMap)}
                  </span>
                </div>
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">
                    Client IP Address
                  </span>
                  <span className="text-text-primary mt-0.5 block">
                    {inspectedLog.ip_address || 'Not recorded'}
                  </span>
                </div>
                <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                  <span className="text-[10px] uppercase text-text-secondary block">Timestamp</span>
                  <span className="text-text-primary mt-0.5 block">
                    {new Date(inspectedLog.created_at).toLocaleString()}
                  </span>
                </div>
              </div>

              <div className="space-y-1.5">
                <span className="font-mono text-[10px] uppercase text-text-secondary block">
                  Recorded Audit Metadata (Sensitive Secrets Excluded)
                </span>
                <pre className="p-3 rounded-sm bg-sidebar border border-border text-[11px] font-mono text-text-primary overflow-x-auto">
                  {inspectedLog.details_json
                    ? JSON.stringify(inspectedLog.details_json, null, 2)
                    : 'No structured details payload recorded for this event.'}
                </pre>
              </div>

              <div className="flex justify-end pt-2 border-t border-border">
                <Button size="sm" variant="secondary" onClick={() => onInspectLog(null)}>
                  Close
                </Button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
};
