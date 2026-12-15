import React, { useMemo, useState } from 'react';
import { CheckCircle2, ShieldCheck, XCircle } from 'lucide-react';
import type { RecoveryRequestItem, UserPublic } from '../../types/auth';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { ConfirmDialog } from '../common/ConfirmDialog';
import { EmptyState } from '../common/EmptyState';
import { ErrorBanner } from '../common/ErrorBanner';
import { Pagination } from '../common/Pagination';
import { SectionCard } from '../common/SectionCard';
import { buildUserLookupMap } from './auditClassification';

export interface RecoveryManagementPanelProps {
  items: RecoveryRequestItem[];
  users: UserPublic[];
  statusFilter: string;
  onStatusFilterChange: (nextStatus: string) => void;
  typeFilter: string;
  onTypeFilterChange: (nextType: string) => void;
  loading: boolean;
  error: string | null;
  onDismissError: () => void;
  onDecideRequest: (
    requestId: number,
    decision: 'APPROVED' | 'REJECTED',
    decisionNotes: string,
    newEmail?: string
  ) => Promise<void>;
}

const REQUESTS_PER_PAGE = 8;

export const RecoveryManagementPanel: React.FC<RecoveryManagementPanelProps> = ({
  items,
  users,
  statusFilter,
  onStatusFilterChange,
  typeFilter,
  onTypeFilterChange,
  loading,
  error,
  onDismissError,
  onDecideRequest,
}) => {
  const [decisionNotes, setDecisionNotes] = useState<Record<number, string>>({});
  const [newEmailMap, setNewEmailMap] = useState<Record<number, string>>({});
  const [page, setPage] = useState<number>(1);
  const [submittingId, setSubmittingId] = useState<number | null>(null);
  const [pendingConfirm, setPendingConfirm] = useState<{
    req: RecoveryRequestItem;
    decision: 'APPROVED' | 'REJECTED';
    notes: string;
    newEmail?: string;
  } | null>(null);

  const userMap = useMemo(() => buildUserLookupMap(users), [users]);

  const totalPages = Math.max(1, Math.ceil(items.length / REQUESTS_PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const pagedItems = useMemo(() => {
    const start = (safePage - 1) * REQUESTS_PER_PAGE;
    return items.slice(start, start + REQUESTS_PER_PAGE);
  }, [items, safePage]);

  const requestDecisionConfirm = (
    req: RecoveryRequestItem,
    decision: 'APPROVED' | 'REJECTED'
  ) => {
    const notes = (
      decisionNotes[req.id] || `Reviewed and ${decision.toLowerCase()} by administrator.`
    ).trim();
    const emailCandidate = newEmailMap[req.id]?.trim() || undefined;
    setPendingConfirm({ req, decision, notes, newEmail: emailCandidate });
  };

  return (
    <SectionCard
      eyebrow="Manual Verification Workflow // Zero Raw Tokens Exposed"
      title="Account Recovery & Reactivation Queue"
      description="Verify user identity out-of-band before approving lost-email changes or reactivating disabled accounts. Tokens remain hashed and inaccessible."
      actions={
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Filter recovery request type"
            value={typeFilter}
            onChange={(e) => {
              onTypeFilterChange(e.target.value);
              setPage(1);
            }}
            className="aml-input w-auto font-mono"
          >
            <option value="ALL">All Types</option>
            <option value="LOST_EMAIL">Lost Email</option>
            <option value="ACCOUNT_REACTIVATION">Reactivation</option>
          </select>
          <select
            aria-label="Filter recovery queue status"
            value={statusFilter}
            onChange={(e) => {
              onStatusFilterChange(e.target.value);
              setPage(1);
            }}
            className="aml-input w-auto font-mono"
          >
            <option value="PENDING">Pending Review</option>
            <option value="APPROVED">Approved</option>
            <option value="REJECTED">Rejected</option>
            <option value="ALL">All Statuses</option>
          </select>
        </div>
      }
    >
      <div className="space-y-4">
        {error && <ErrorBanner message={error} onDismiss={onDismissError} />}

        {loading && items.length === 0 ? (
          <div className="py-10 text-center font-mono text-xs text-text-secondary">
            Loading recovery queue...
          </div>
        ) : pagedItems.length === 0 ? (
          <EmptyState
            icon={<ShieldCheck className="h-8 w-8 text-teal" aria-hidden="true" />}
            title="No Recovery Requests Found"
            message={`No account recovery or reactivation requests match status "${statusFilter}" and type "${typeFilter}".`}
          />
        ) : (
          <div className="space-y-3">
            {pagedItems.map((req) => {
              const matchedUser = req.user_id ? userMap.get(req.user_id) : undefined;
              const reviewer = req.reviewed_by_user_id
                ? userMap.get(req.reviewed_by_user_id)
                : undefined;

              return (
                <div
                  key={req.id}
                  className="rounded-sm border border-border bg-sidebar p-4 space-y-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border-subtle pb-2.5">
                    <div className="flex flex-wrap items-center gap-2 font-semibold text-text-primary">
                      <span className="font-mono text-cyan">#{req.id}</span>
                      <Badge variant="UNDER_REVIEW" label={req.request_type} />
                      <span className="font-mono text-text-primary">
                        {req.submitted_identifier}
                      </span>
                      {matchedUser && (
                        <span className="font-mono text-[11px] text-teal">
                          ({matchedUser.full_name} · {matchedUser.role})
                        </span>
                      )}
                    </div>
                    <Badge
                      variant={
                        req.status === 'PENDING'
                          ? 'MEDIUM'
                          : req.status === 'APPROVED'
                          ? 'RESOLVED'
                          : 'FRAUD'
                      }
                      label={req.status}
                    />
                  </div>

                  <div className="p-3 rounded-sm bg-surface-elevated/60 border border-border-subtle">
                    <span className="font-mono text-[10px] uppercase text-text-secondary block mb-1">
                      Submitted Evidence &amp; Explanation
                    </span>
                    <p className="text-text-primary leading-relaxed">{req.reason}</p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-text-secondary">
                    <span>
                      Contact Email: <strong className="text-text-primary">{req.contact_email || 'None supplied'}</strong>
                    </span>
                    <span>
                      Submitted: {new Date(req.created_at).toLocaleString()}
                    </span>
                  </div>

                  {req.status === 'PENDING' ? (
                    <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 pt-2.5 border-t border-border-subtle">
                      {req.request_type === 'LOST_EMAIL' && (
                        <input
                          type="email"
                          aria-label={`Verified new email for request #${req.id}`}
                          value={newEmailMap[req.id] || ''}
                          onChange={(e) =>
                            setNewEmailMap((p) => ({ ...p, [req.id]: e.target.value }))
                          }
                          placeholder="Verified new email (optional on approve)"
                          className="md:col-span-4 aml-input font-mono"
                        />
                      )}
                      <input
                        type="text"
                        aria-label={`Decision notes for request #${req.id}`}
                        value={decisionNotes[req.id] || ''}
                        onChange={(e) =>
                          setDecisionNotes((p) => ({ ...p, [req.id]: e.target.value }))
                        }
                        placeholder="Administrative verification decision notes..."
                        className={`${
                          req.request_type === 'LOST_EMAIL' ? 'md:col-span-4' : 'md:col-span-8'
                        } aml-input`}
                      />
                      <div className="md:col-span-4 flex flex-wrap items-center justify-end gap-2">
                        <Button
                          size="sm"
                          variant="primary"
                          disabled={submittingId === req.id}
                          leftIcon={<CheckCircle2 className="w-3.5 h-3.5" aria-hidden="true" />}
                          onClick={() => requestDecisionConfirm(req, 'APPROVED')}
                        >
                          Approve
                        </Button>
                        <Button
                          size="sm"
                          variant="danger"
                          disabled={submittingId === req.id}
                          leftIcon={<XCircle className="w-3.5 h-3.5" aria-hidden="true" />}
                          onClick={() => requestDecisionConfirm(req, 'REJECTED')}
                        >
                          Reject
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <div className="pt-2 border-t border-border-subtle flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-text-secondary">
                      <span>
                        Decision Note:{' '}
                        <strong className="text-text-primary">
                          {req.decision_notes || 'Recorded'}
                        </strong>
                      </span>
                      <span>
                        {reviewer ? `Reviewed by @${reviewer.username}` : 'Reviewed by Admin'}
                        {req.reviewed_at ? ` · ${new Date(req.reviewed_at).toLocaleString()}` : ''}
                      </span>
                    </div>
                  )}
                </div>
              );
            })}

            {items.length > REQUESTS_PER_PAGE && (
              <div className="pt-2">
                <Pagination
                  currentPage={safePage}
                  totalPages={totalPages}
                  totalItems={items.length}
                  pageSize={REQUESTS_PER_PAGE}
                  onPageChange={(next) => setPage(next)}
                />
              </div>
            )}
          </div>
        )}
      </div>

      <ConfirmDialog
        open={Boolean(pendingConfirm)}
        title={
          pendingConfirm?.decision === 'APPROVED'
            ? 'Confirm Recovery Request Approval'
            : 'Confirm Recovery Request Rejection'
        }
        description={
          pendingConfirm
            ? `${pendingConfirm.decision === 'APPROVED' ? 'Approve' : 'Reject'} ${
                pendingConfirm.req.request_type
              } request #${pendingConfirm.req.id} for "${
                pendingConfirm.req.submitted_identifier
              }"? This decision is logged permanently in PostgreSQL auth audit logs.`
            : ''
        }
        confirmLabel={pendingConfirm?.decision === 'APPROVED' ? 'Approve Request' : 'Reject Request'}
        variant={pendingConfirm?.decision === 'APPROVED' ? 'primary' : 'danger'}
        loading={Boolean(pendingConfirm && submittingId === pendingConfirm.req.id)}
        onCancel={() => setPendingConfirm(null)}
        onConfirm={async () => {
          if (!pendingConfirm) return;
          const target = pendingConfirm;
          setPendingConfirm(null);
          setSubmittingId(target.req.id);
          try {
            await onDecideRequest(
              target.req.id,
              target.decision,
              target.notes,
              target.newEmail
            );
          } finally {
            setSubmittingId(null);
          }
        }}
      />
    </SectionCard>
  );
};
