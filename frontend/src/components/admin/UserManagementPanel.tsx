import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  CheckCircle2,
  Eye,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  UserCheck,
  UserX,
  X,
} from 'lucide-react';
import { useAuth } from '../../context/AuthContext';
import { extractErrorMessage } from '../../services/api';
import { authService } from '../../services/authService';
import type { UserPublic, UserRole } from '../../types/auth';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { ConfirmDialog } from '../common/ConfirmDialog';
import { DataTable, type DataTableColumn } from '../common/DataTable';
import { ErrorBanner } from '../common/ErrorBanner';
import { Pagination } from '../common/Pagination';
import { SectionCard } from '../common/SectionCard';
import { useToast } from '../common/ToastProvider';
import { roleBadgeStyle } from './auditClassification';

export interface UserManagementPanelProps {
  onUsersUpdated?: () => void | Promise<void>;
  activeAdminCount?: number;
  inspectedUserFromParent?: UserPublic | null;
  onClearInspectedUserFromParent?: () => void;
}

interface PendingRoleChange {
  user: UserPublic;
  nextRole: UserRole;
  reason: string;
}

interface PendingStatusChange {
  user: UserPublic;
  nextActive: boolean;
  reason: string;
}

const USERS_PER_PAGE = 10;

export const UserManagementPanel: React.FC<UserManagementPanelProps> = ({
  onUsersUpdated,
  activeAdminCount: activeAdminCountProp,
  inspectedUserFromParent = null,
  onClearInspectedUserFromParent,
}) => {
  const { user: currentUser } = useAuth();
  const toast = useToast();

  const [users, setUsers] = useState<UserPublic[]>([]);
  const [total, setTotal] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [searchInput, setSearchInput] = useState<string>('');
  const [roleFilter, setRoleFilter] = useState<'ALL' | UserRole>('ALL');
  const [statusFilter, setStatusFilter] = useState<'ALL' | 'active' | 'inactive'>('ALL');
  const [page, setPage] = useState<number>(1);
  const [reloadTick, setReloadTick] = useState<number>(0);

  const [inspectedUser, setInspectedUser] = useState<UserPublic | null>(null);
  const [pendingRoleChange, setPendingRoleChange] = useState<PendingRoleChange | null>(null);
  const [pendingStatusChange, setPendingStatusChange] = useState<PendingStatusChange | null>(null);
  const [submittingAction, setSubmittingAction] = useState<boolean>(false);

  const detailDialogRef = useRef<HTMLDivElement | null>(null);
  const detailCloseRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  const activeModalUser = inspectedUserFromParent || inspectedUser;

  const closeDetailModal = () => {
    setInspectedUser(null);
    if (inspectedUserFromParent && onClearInspectedUserFromParent) {
      onClearInspectedUserFromParent();
    }
  };

  useEffect(() => {
    let cancelled = false;
    const trimmedSearch = searchInput.trim();
    const timer = window.setTimeout(() => {
      void (async () => {
        setLoading(true);
        setError(null);
        try {
          const data = await authService.listUsers({
            search: trimmedSearch || undefined,
            role: roleFilter === 'ALL' ? undefined : roleFilter,
            status_filter: statusFilter === 'ALL' ? undefined : statusFilter,
            limit: 200,
            offset: 0,
          });
          if (!cancelled) {
            setUsers(data.items);
            setTotal(data.total);
            setPage(1);
          }
        } catch (err) {
          if (!cancelled) {
            setError(extractErrorMessage(err));
          }
        } finally {
          if (!cancelled) {
            setLoading(false);
          }
        }
      })();
    }, 180);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [searchInput, roleFilter, statusFilter, reloadTick]);

  // Accessible modal focus trap + inert management for User Details Modal
  useEffect(() => {
    if (!activeModalUser) return;

    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const rootEl = document.getElementById('root');
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    if (rootEl) {
      rootEl.setAttribute('inert', '');
      rootEl.setAttribute('aria-hidden', 'true');
    }

    const focusTimer = window.setTimeout(() => {
      detailCloseRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeDetailModal();
        return;
      }
      if (e.key === 'Tab' && detailDialogRef.current) {
        const focusables = Array.from(
          detailDialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])'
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

    document.addEventListener('keydown', handleKeyDown);
    return () => {
      window.clearTimeout(focusTimer);
      document.removeEventListener('keydown', handleKeyDown);
      document.body.style.overflow = prevOverflow;
      if (rootEl) {
        rootEl.removeAttribute('inert');
        rootEl.removeAttribute('aria-hidden');
      }
      previousFocusRef.current?.focus();
    };
  });

  const resolvedActiveAdminCount = useMemo(() => {
    if (typeof activeAdminCountProp === 'number') {
      return activeAdminCountProp;
    }
    return users.filter((u) => u.role === 'admin' && u.is_active).length;
  }, [activeAdminCountProp, users]);

  const totalPages = Math.max(1, Math.ceil(users.length / USERS_PER_PAGE));
  const safePage = Math.min(page, totalPages);
  const paginatedUsers = useMemo(() => {
    const start = (safePage - 1) * USERS_PER_PAGE;
    return users.slice(start, start + USERS_PER_PAGE);
  }, [users, safePage]);

  const hasFilters = Boolean(searchInput.trim()) || roleFilter !== 'ALL' || statusFilter !== 'ALL';

  const handleConfirmRoleChange = async () => {
    if (!pendingRoleChange) return;
    const { user: targetUser, nextRole, reason } = pendingRoleChange;
    setSubmittingAction(true);
    setError(null);
    try {
      const res = await authService.updateUserRole(
        targetUser.id,
        nextRole,
        reason.trim() || 'Role updated via Admin Console'
      );
      setUsers((prev) =>
        prev.map((u) => (u.id === targetUser.id ? { ...u, role: nextRole } : u))
      );
      if (inspectedUser?.id === targetUser.id) {
        setInspectedUser((prev) => (prev ? { ...prev, role: nextRole } : null));
      }
      toast.success(
        res.message || `Role for @${targetUser.username} updated to ${nextRole.toUpperCase()}.`,
        'Role Updated'
      );
      setPendingRoleChange(null);
      setReloadTick((t) => t + 1);
      if (onUsersUpdated) {
        await onUsersUpdated();
      }
    } catch (err) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg, 'Role Update Blocked');
    } finally {
      setSubmittingAction(false);
    }
  };

  const handleConfirmStatusChange = async () => {
    if (!pendingStatusChange) return;
    const { user: targetUser, nextActive, reason } = pendingStatusChange;
    setSubmittingAction(true);
    setError(null);
    try {
      const res = await authService.updateUserStatus(
        targetUser.id,
        nextActive,
        reason.trim() || 'Status updated via Admin Console'
      );
      setUsers((prev) =>
        prev.map((u) => (u.id === targetUser.id ? { ...u, is_active: nextActive } : u))
      );
      if (inspectedUser?.id === targetUser.id) {
        setInspectedUser((prev) => (prev ? { ...prev, is_active: nextActive } : null));
      }
      toast.success(
        res.message ||
          (nextActive
            ? `Account @${targetUser.username} has been reactivated.`
            : `Account @${targetUser.username} deactivated and active sessions revoked.`),
        nextActive ? 'Account Activated' : 'Account Deactivated'
      );
      setPendingStatusChange(null);
      setReloadTick((t) => t + 1);
      if (onUsersUpdated) {
        await onUsersUpdated();
      }
    } catch (err) {
      const msg = extractErrorMessage(err);
      setError(msg);
      toast.error(msg, 'Account Status Change Blocked');
    } finally {
      setSubmittingAction(false);
    }
  };

  const columns: DataTableColumn<UserPublic>[] = [
    {
      key: 'user',
      header: 'Account Identity',
      render: (row) => {
        const isSelf = currentUser?.id === row.id;
        const isLastActiveAdmin =
          row.role === 'admin' && row.is_active && resolvedActiveAdminCount <= 1;
        return (
          <div className="min-w-[180px]">
            <div className="flex flex-wrap items-center gap-1.5 font-medium text-text-primary">
              <span>{row.full_name}</span>
              {isSelf && (
                <span className="rounded-sm border border-cyan/35 bg-cyan/10 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-cyan">
                  You
                </span>
              )}
              {isLastActiveAdmin && (
                <span
                  className="inline-flex items-center gap-1 rounded-sm border border-amber/35 bg-amber/10 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-amber"
                  title="At least one active administrator must remain in the system."
                >
                  <Shield className="h-2.5 w-2.5" />
                  Last Admin
                </span>
              )}
            </div>
            <div className="mt-0.5 font-mono text-[11px] text-text-secondary">
              @{row.username} · ID #{row.id}
            </div>
          </div>
        );
      },
    },
    {
      key: 'email',
      header: 'Email & Verification',
      render: (row) => (
        <div className="min-w-[190px]">
          <div className="font-mono text-xs text-text-primary">{row.email}</div>
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {row.is_verified ? (
              <span className="inline-flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-teal">
                <CheckCircle2 className="h-3 w-3" /> Verified
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-amber">
                <ShieldAlert className="h-3 w-3" /> Unverified
              </span>
            )}
            {row.require_password_reset && (
              <span className="rounded-sm border border-amber/35 bg-amber/10 px-1.5 py-0.5 font-mono text-[10px] text-amber">
                Reset Required
              </span>
            )}
          </div>
        </div>
      ),
    },
    {
      key: 'role',
      header: 'Role Assignment',
      render: (row) => {
        const isSelf = currentUser?.id === row.id;
        const isLastActiveAdmin =
          row.role === 'admin' && row.is_active && resolvedActiveAdminCount <= 1;
        const roleLocked = isSelf || isLastActiveAdmin;

        return (
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <span
                className={`inline-flex items-center rounded-sm border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider ${roleBadgeStyle(
                  row.role
                )}`}
              >
                {row.role}
              </span>
              <select
                aria-label={`Change role for ${row.username}`}
                value={row.role}
                disabled={roleLocked || submittingAction}
                title={
                  isSelf
                    ? 'Self role demotion is blocked for administrator safety.'
                    : isLastActiveAdmin
                    ? 'Cannot demote the last active administrator.'
                    : `Change role for @${row.username}`
                }
                onChange={(e) => {
                  const nextRole = e.target.value as UserRole;
                  if (nextRole !== row.role) {
                    setPendingRoleChange({
                      user: row,
                      nextRole,
                      reason: `Reassigned role from ${row.role} to ${nextRole} via Admin Console`,
                    });
                  }
                }}
                className="rounded-sm border border-border bg-base px-2 py-1 font-mono text-[11px] uppercase text-text-primary focus:border-teal focus:outline-none disabled:cursor-not-allowed disabled:opacity-50"
              >
                <option value="viewer">Viewer</option>
                <option value="analyst">Analyst</option>
                <option value="admin">Admin</option>
              </select>
            </div>
          </div>
        );
      },
    },
    {
      key: 'status',
      header: 'Status',
      render: (row) => (
        <Badge
          variant={row.is_active ? 'RESOLVED' : 'FRAUD'}
          label={row.is_active ? 'Active' : 'Inactive'}
        />
      ),
    },
    {
      key: 'activity',
      header: 'Registration & Last Login',
      render: (row) => (
        <div className="min-w-[140px] font-mono text-[11px] text-text-secondary">
          <div>Joined: {new Date(row.created_at).toLocaleDateString()}</div>
          <div className="mt-0.5 text-[10px]">
            Last login: {row.last_login_at ? new Date(row.last_login_at).toLocaleString() : 'Never'}
          </div>
        </div>
      ),
    },
    {
      key: 'actions',
      header: 'Actions',
      align: 'right',
      render: (row) => {
        const isSelf = currentUser?.id === row.id;
        const isLastActiveAdmin =
          row.role === 'admin' && row.is_active && resolvedActiveAdminCount <= 1;
        const deactivateBlocked = row.is_active && (isSelf || isLastActiveAdmin);

        return (
          <div className="flex items-center justify-end gap-2">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              leftIcon={<Eye className="h-3.5 w-3.5" />}
              onClick={() => setInspectedUser(row)}
              aria-label={`Inspect user ${row.username}`}
            >
              Details
            </Button>
            <Button
              type="button"
              variant={row.is_active ? 'danger' : 'outline'}
              size="sm"
              disabled={deactivateBlocked || submittingAction}
              title={
                isSelf && row.is_active
                  ? 'Self-deactivation is disabled to prevent lockouts.'
                  : isLastActiveAdmin && row.is_active
                  ? 'Cannot deactivate the last active administrator.'
                  : row.is_active
                  ? `Deactivate @${row.username} and revoke active sessions`
                  : `Reactivate @${row.username}`
              }
              leftIcon={
                row.is_active ? (
                  <UserX className="h-3.5 w-3.5" />
                ) : (
                  <UserCheck className="h-3.5 w-3.5" />
                )
              }
              onClick={() =>
                setPendingStatusChange({
                  user: row,
                  nextActive: !row.is_active,
                  reason: !row.is_active
                    ? 'Account reactivated via Admin Console'
                    : 'Account deactivated via Admin Console',
                })
              }
            >
              {row.is_active ? 'Deactivate' : 'Activate'}
            </Button>
          </div>
        );
      },
    },
  ];

  return (
    <div className="space-y-4">
      <SectionCard
        title="User Directory & Role Access Control"
        description={`Showing ${users.length} of ${total} registered PostgreSQL accounts. Role updates and account status changes are confirmation-gated and recorded in auth_audit_logs.`}
        actions={
          <Button
            type="button"
            variant="secondary"
            size="sm"
            leftIcon={<RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />}
            onClick={() => setReloadTick((t) => t + 1)}
            disabled={loading}
          >
            Refresh Directory
          </Button>
        }
      >
        <div className="space-y-4">
          {/* Search & Filters */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
            <div className="relative md:col-span-6">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-text-secondary" />
              <input
                type="text"
                aria-label="Search users"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search by full name, username, or email..."
                className="w-full rounded-sm border border-border bg-base py-2 pl-9 pr-3 text-sm text-text-primary placeholder:text-text-secondary/60 focus:border-teal focus:outline-none"
              />
            </div>

            <div className="md:col-span-3">
              <select
                aria-label="Filter users by role"
                value={roleFilter}
                onChange={(e) => setRoleFilter(e.target.value as 'ALL' | UserRole)}
                className="w-full rounded-sm border border-border bg-base px-3 py-2 text-sm text-text-primary focus:border-teal focus:outline-none"
              >
                <option value="ALL">All Roles</option>
                <option value="admin">Admin</option>
                <option value="analyst">Analyst</option>
                <option value="viewer">Viewer</option>
              </select>
            </div>

            <div className="md:col-span-3">
              <select
                aria-label="Filter users by account status"
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value as 'ALL' | 'active' | 'inactive')}
                className="w-full rounded-sm border border-border bg-base px-3 py-2 text-sm text-text-primary focus:border-teal focus:outline-none"
              >
                <option value="ALL">All Account Statuses</option>
                <option value="active">Active Only</option>
                <option value="inactive">Inactive Only</option>
              </select>
            </div>
          </div>

          {hasFilters && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-sm border border-border bg-surface-elevated/60 px-3 py-2 text-xs text-text-secondary">
              <span>
                Filtered results: <strong className="text-text-primary">{users.length}</strong>{' '}
                accounts matched
              </span>
              <button
                type="button"
                onClick={() => {
                  setSearchInput('');
                  setRoleFilter('ALL');
                  setStatusFilter('ALL');
                }}
                className="font-mono text-[11px] text-cyan hover:underline"
              >
                Clear Directory Filters
              </button>
            </div>
          )}

          {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

          <DataTable
            columns={columns}
            data={paginatedUsers}
            keyExtractor={(row) => row.id}
            loading={loading}
            skeletonRows={6}
            emptyTitle="No Matching Accounts"
            emptyMessage="No registered users match your current search or role/status filter criteria."
            emptyActionText={hasFilters ? 'Reset Filters' : undefined}
            onEmptyAction={
              hasFilters
                ? () => {
                    setSearchInput('');
                    setRoleFilter('ALL');
                    setStatusFilter('ALL');
                  }
                : undefined
            }
          />

          <Pagination
            currentPage={safePage}
            totalPages={totalPages}
            totalItems={users.length}
            pageSize={USERS_PER_PAGE}
            onPageChange={setPage}
          />
        </div>
      </SectionCard>

      {/* Role Change Confirm Dialog */}
      <ConfirmDialog
        open={Boolean(pendingRoleChange)}
        title="Confirm Role Assignment Change"
        description={
          pendingRoleChange
            ? `Reassign @${pendingRoleChange.user.username} (${pendingRoleChange.user.full_name}) from ${pendingRoleChange.user.role.toUpperCase()} to ${pendingRoleChange.nextRole.toUpperCase()}? Permission enforcement applies immediately across API routes.`
            : ''
        }
        confirmLabel={`Change to ${pendingRoleChange?.nextRole.toUpperCase() || ''}`}
        variant={pendingRoleChange?.nextRole === 'admin' ? 'danger' : 'primary'}
        loading={submittingAction}
        onConfirm={handleConfirmRoleChange}
        onCancel={() => {
          if (!submittingAction) setPendingRoleChange(null);
        }}
      >
        {pendingRoleChange && (
          <div className="space-y-2">
            {pendingRoleChange.nextRole === 'admin' && (
              <div className="rounded-sm border border-amber/40 bg-amber/10 p-2.5 text-xs text-amber">
                Granting <strong>Admin</strong> privileges enables user management, recovery approval,
                and audit log access.
              </div>
            )}
            <label className="block text-[11px] font-mono uppercase tracking-wider text-text-secondary">
              Audit Reason Note
              <input
                type="text"
                value={pendingRoleChange.reason}
                onChange={(e) =>
                  setPendingRoleChange((prev) =>
                    prev ? { ...prev, reason: e.target.value } : null
                  )
                }
                maxLength={240}
                className="mt-1.5 w-full rounded-sm border border-border bg-base px-3 py-2 text-xs text-text-primary focus:border-teal focus:outline-none"
              />
            </label>
          </div>
        )}
      </ConfirmDialog>

      {/* Activate / Deactivate Confirm Dialog */}
      <ConfirmDialog
        open={Boolean(pendingStatusChange)}
        title={
          pendingStatusChange?.nextActive
            ? 'Reactivate User Account'
            : 'Deactivate User Account & Revoke Sessions'
        }
        description={
          pendingStatusChange
            ? pendingStatusChange.nextActive
              ? `Restore portal access for @${pendingStatusChange.user.username} (${pendingStatusChange.user.email})?`
              : `Deactivate @${pendingStatusChange.user.username} (${pendingStatusChange.user.email})? The backend will immediately revoke all active sessions for this user and block new sign-ins.`
            : ''
        }
        confirmLabel={pendingStatusChange?.nextActive ? 'Activate Account' : 'Deactivate & Revoke'}
        variant={pendingStatusChange?.nextActive ? 'primary' : 'danger'}
        loading={submittingAction}
        onConfirm={handleConfirmStatusChange}
        onCancel={() => {
          if (!submittingAction) setPendingStatusChange(null);
        }}
      >
        {pendingStatusChange && (
          <label className="block text-[11px] font-mono uppercase tracking-wider text-text-secondary">
            Audit Reason Note
            <input
              type="text"
              value={pendingStatusChange.reason}
              onChange={(e) =>
                setPendingStatusChange((prev) =>
                  prev ? { ...prev, reason: e.target.value } : null
                )
              }
              maxLength={240}
              className="mt-1.5 w-full rounded-sm border border-border bg-base px-3 py-2 text-xs text-text-primary focus:border-teal focus:outline-none"
            />
          </label>
        )}
      </ConfirmDialog>

      {/* Accessible Non-Sensitive User Details Modal */}
      {activeModalUser &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-[1px]"
            onClick={(e) => {
              if (e.target === e.currentTarget) closeDetailModal();
            }}
          >
            <div
              ref={detailDialogRef}
              role="dialog"
              aria-modal="true"
              aria-labelledby="user-detail-modal-title"
              className="w-full max-w-xl rounded-md border border-border bg-surface shadow-elevated"
            >
              <div className="flex items-start justify-between gap-3 border-b border-border px-5 py-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2
                      id="user-detail-modal-title"
                      className="text-base font-semibold text-text-primary"
                    >
                      {activeModalUser.full_name}
                    </h2>
                    <span
                      className={`rounded-sm border px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider ${roleBadgeStyle(
                        activeModalUser.role
                      )}`}
                    >
                      {activeModalUser.role}
                    </span>
                    <Badge
                      variant={activeModalUser.is_active ? 'RESOLVED' : 'FRAUD'}
                      label={activeModalUser.is_active ? 'Active' : 'Inactive'}
                    />
                  </div>
                  <p className="mt-1 font-mono text-xs text-text-secondary">
                    @{activeModalUser.username} · User #{activeModalUser.id}
                  </p>
                </div>
                <button
                  ref={detailCloseRef}
                  type="button"
                  onClick={closeDetailModal}
                  aria-label="Close user details dialog"
                  className="rounded-sm p-1.5 text-text-secondary transition-colors hover:bg-surface-elevated hover:text-text-primary"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <div className="space-y-4 p-5 text-sm">
                <div className="grid grid-cols-1 gap-3 rounded-sm border border-border bg-base/50 p-3.5 sm:grid-cols-2">
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Registered Email
                    </div>
                    <div className="mt-0.5 break-all font-mono text-xs text-text-primary">
                      {activeModalUser.email}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Email Verification
                    </div>
                    <div className="mt-0.5 text-xs text-text-primary">
                      {activeModalUser.is_verified ? 'Verified' : 'Unverified'}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Password Reset Flag
                    </div>
                    <div className="mt-0.5 text-xs text-text-primary">
                      {activeModalUser.require_password_reset
                        ? 'Forced reset required on next login'
                        : 'Normal credential state'}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Last Sign-In
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-text-primary">
                      {activeModalUser.last_login_at
                        ? new Date(activeModalUser.last_login_at).toLocaleString()
                        : 'No recorded login yet'}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Account Created
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-text-primary">
                      {new Date(activeModalUser.created_at).toLocaleString()}
                    </div>
                  </div>
                  <div>
                    <div className="font-mono text-[10px] uppercase tracking-wider text-text-secondary">
                      Last Updated
                    </div>
                    <div className="mt-0.5 font-mono text-xs text-text-primary">
                      {new Date(activeModalUser.updated_at).toLocaleString()}
                    </div>
                  </div>
                </div>

                {(currentUser?.id === activeModalUser.id ||
                  (activeModalUser.role === 'admin' &&
                    activeModalUser.is_active &&
                    resolvedActiveAdminCount <= 1)) && (
                  <div className="rounded-sm border border-cyan/30 bg-cyan/10 p-3 text-xs text-cyan">
                    {currentUser?.id === activeModalUser.id
                      ? 'Self-protection active: you cannot deactivate your own account or demote your own Admin role.'
                      : 'Last-admin safeguard active: at least one active Administrator must remain enabled.'}
                  </div>
                )}

                <p className="text-[11px] text-text-secondary">
                  Security note: password hashes, session tokens, and recovery secrets are never
                  returned or exposed to administrative interfaces.
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-end gap-2 border-t border-border bg-surface-elevated/40 px-5 py-3.5">
                {!(
                  activeModalUser.is_active &&
                  (currentUser?.id === activeModalUser.id ||
                    (activeModalUser.role === 'admin' &&
                      activeModalUser.is_active &&
                      resolvedActiveAdminCount <= 1))
                ) && (
                  <Button
                    type="button"
                    variant={activeModalUser.is_active ? 'danger' : 'outline'}
                    size="sm"
                    onClick={() => {
                      const target = activeModalUser;
                      closeDetailModal();
                      setPendingStatusChange({
                        user: target,
                        nextActive: !target.is_active,
                        reason: !target.is_active
                          ? 'Account reactivated from user details dialog'
                          : 'Account deactivated from user details dialog',
                      });
                    }}
                  >
                    {activeModalUser.is_active ? 'Deactivate Account' : 'Activate Account'}
                  </Button>
                )}
                <Button type="button" variant="secondary" size="sm" onClick={closeDetailModal}>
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
