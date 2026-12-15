import React, { useMemo } from 'react';
import {
  Activity,
  ClipboardCheck,
  ShieldAlert,
  ShieldCheck,
  UserPlus,
  Users,
} from 'lucide-react';
import type { AuditLogItem, RecoveryRequestItem, UserPublic } from '../../types/auth';
import { Badge } from '../common/Badge';
import { Button } from '../common/Button';
import { EmptyState } from '../common/EmptyState';
import { SectionCard } from '../common/SectionCard';
import {
  auditOutcomeBadgeVariant,
  buildUserLookupMap,
  formatUserIdentity,
  isAccountChangeEvent,
  isSecurityAuditEvent,
  roleBadgeStyle,
} from './auditClassification';

export interface AdminOverviewPanelProps {
  users: UserPublic[];
  totalUsers: number;
  recoveryRequests: RecoveryRequestItem[];
  pendingRecoveryCount: number;
  auditLogs: AuditLogItem[];
  auditTotal: number;
  onNavigateTab: (tab: 'overview' | 'users' | 'recovery' | 'audit') => void;
  onInspectUser: (user: UserPublic) => void;
  onInspectAuditLog: (log: AuditLogItem) => void;
}

export const AdminOverviewPanel: React.FC<AdminOverviewPanelProps> = ({
  users,
  totalUsers,
  recoveryRequests,
  pendingRecoveryCount,
  auditLogs,
  auditTotal,
  onNavigateTab,
  onInspectUser,
  onInspectAuditLog,
}) => {
  const userMap = useMemo(() => buildUserLookupMap(users), [users]);

  const roleBreakdown = useMemo(() => {
    let admin = 0;
    let analyst = 0;
    let viewer = 0;
    let active = 0;
    let inactive = 0;
    let verified = 0;

    users.forEach((u) => {
      const r = (u.role || 'analyst').toLowerCase();
      if (r === 'admin') admin += 1;
      else if (r === 'viewer') viewer += 1;
      else analyst += 1;
      if (u.is_active) active += 1;
      else inactive += 1;
      if (u.is_verified) verified += 1;
    });

    return { admin, analyst, viewer, active, inactive, verified };
  }, [users]);

  const recentRegistrations = useMemo(
    () =>
      [...users]
        .sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime())
        .slice(0, 5),
    [users]
  );

  const recentAccountChanges = useMemo(
    () => auditLogs.filter(isAccountChangeEvent).slice(0, 5),
    [auditLogs]
  );

  const recentRecoveries = useMemo(() => recoveryRequests.slice(0, 5), [recoveryRequests]);

  const recentSecurityEvents = useMemo(
    () => auditLogs.filter(isSecurityAuditEvent).slice(0, 5),
    [auditLogs]
  );

  return (
    <div className="space-y-5">
      {/* Role Breakdown & Account Directory Summary Bar */}
      <SectionCard
        eyebrow="Identity Distribution // Live PostgreSQL Directory"
        title="Role & Verification Posture"
        description={`Computed directly from ${totalUsers.toLocaleString()} registered PostgreSQL account(s) and ${auditTotal.toLocaleString()} recorded audit events.`}
        actions={
          <Button size="sm" variant="outline" onClick={() => onNavigateTab('users')}>
            Open User Directory →
          </Button>
        }
      >
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 font-mono text-xs">
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">Administrators</span>
            <span className="text-lg font-bold text-cyan mt-0.5 block">
              {roleBreakdown.admin}
            </span>
          </div>
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">Analysts</span>
            <span className="text-lg font-bold text-teal mt-0.5 block">
              {roleBreakdown.analyst}
            </span>
          </div>
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">Viewers</span>
            <span className="text-lg font-bold text-amber mt-0.5 block">
              {roleBreakdown.viewer}
            </span>
          </div>
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">Active</span>
            <span className="text-lg font-bold text-teal mt-0.5 block">
              {roleBreakdown.active}
            </span>
          </div>
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">Inactive</span>
            <span className="text-lg font-bold text-fraud mt-0.5 block">
              {roleBreakdown.inactive}
            </span>
          </div>
          <div className="p-3 rounded-sm bg-surface-elevated border border-border">
            <span className="text-[10px] uppercase text-text-secondary block">
              Email Verified
            </span>
            <span className="text-lg font-bold text-text-primary mt-0.5 block">
              {roleBreakdown.verified}
            </span>
          </div>
        </div>
      </SectionCard>

      {/* 2x2 Real Activity Feeds */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* 1. Recent User Registrations */}
        <SectionCard
          eyebrow="Directory Onboarding"
          title="Recent User Registrations"
          description="Newest registered user identities in PostgreSQL."
          actions={
            <Button size="sm" variant="ghost" onClick={() => onNavigateTab('users')}>
              View All ({totalUsers})
            </Button>
          }
        >
          {recentRegistrations.length === 0 ? (
            <EmptyState
              icon={<UserPlus className="h-7 w-7 text-text-secondary" aria-hidden="true" />}
              title="No Users Registered"
              message="No user accounts are present in the PostgreSQL directory."
            />
          ) : (
            <div className="divide-y divide-border-subtle">
              {recentRegistrations.map((u) => (
                <button
                  key={u.id}
                  type="button"
                  onClick={() => onInspectUser(u)}
                  className="w-full text-left py-2.5 px-2 hover:bg-surface-elevated/70 rounded-sm transition flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-text-primary truncate">
                        {u.full_name}
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded-xs border font-mono text-[9px] uppercase ${roleBadgeStyle(
                          u.role
                        )}`}
                      >
                        {u.role}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-text-secondary block truncate">
                      @{u.username} · {u.email}
                    </span>
                  </div>
                  <div className="text-right shrink-0">
                    <Badge
                      variant={u.is_active ? 'RESOLVED' : 'FRAUD'}
                      label={u.is_active ? 'Active' : 'Inactive'}
                    />
                    <span className="font-mono text-[10px] text-text-muted block mt-1">
                      {new Date(u.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </SectionCard>

        {/* 2. Recent Security Events */}
        <SectionCard
          eyebrow="Threat & Access Telemetry"
          title="Recent Security Events"
          description="Failed logins, lockouts, denied permissions, role/deactivation actions, and session revocations."
          actions={
            <Button size="sm" variant="ghost" onClick={() => onNavigateTab('audit')}>
              Audit Viewer →
            </Button>
          }
        >
          {recentSecurityEvents.length === 0 ? (
            <EmptyState
              icon={<ShieldCheck className="h-7 w-7 text-teal" aria-hidden="true" />}
              title="No Recent Security Incidents"
              message="No security denials, lockouts, or privilege alterations appear in loaded audit logs."
            />
          ) : (
            <div className="divide-y divide-border-subtle">
              {recentSecurityEvents.map((log) => (
                <button
                  key={log.id}
                  type="button"
                  onClick={() => onInspectAuditLog(log)}
                  className="w-full text-left py-2.5 px-2 hover:bg-surface-elevated/70 rounded-sm transition flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 font-mono text-xs">
                      <ShieldAlert className="w-3.5 h-3.5 text-amber shrink-0" aria-hidden="true" />
                      <span className="font-semibold text-text-primary truncate">
                        {log.event_type}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-text-secondary block truncate">
                      Target: {formatUserIdentity(log.user_id, userMap)} · IP:{' '}
                      {log.ip_address || '—'}
                    </span>
                  </div>
                  <div className="text-right shrink-0">
                    <Badge variant={auditOutcomeBadgeVariant(log.outcome)} label={log.outcome} />
                    <span className="font-mono text-[10px] text-text-muted block mt-1">
                      {new Date(log.created_at).toLocaleTimeString()}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </SectionCard>

        {/* 3. Recent Account Changes */}
        <SectionCard
          eyebrow="Governance Trail"
          title="Recent Account & Role Changes"
          description="Role updates, activations/deactivations, password resets, and recovery approvals."
          actions={
            <Button size="sm" variant="ghost" onClick={() => onNavigateTab('audit')}>
              Full Audit →
            </Button>
          }
        >
          {recentAccountChanges.length === 0 ? (
            <EmptyState
              icon={<Users className="h-7 w-7 text-text-secondary" aria-hidden="true" />}
              title="No Recent Account Changes"
              message="No role changes, status toggles, or password changes recorded in loaded events."
            />
          ) : (
            <div className="divide-y divide-border-subtle">
              {recentAccountChanges.map((log) => (
                <button
                  key={log.id}
                  type="button"
                  onClick={() => onInspectAuditLog(log)}
                  className="w-full text-left py-2.5 px-2 hover:bg-surface-elevated/70 rounded-sm transition flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <span className="font-mono text-xs font-semibold text-cyan block truncate">
                      {log.event_type}
                    </span>
                    <span className="font-mono text-[11px] text-text-secondary block truncate">
                      User: {formatUserIdentity(log.user_id, userMap)} · Actor:{' '}
                      {formatUserIdentity(log.actor_user_id, userMap)}
                    </span>
                  </div>
                  <div className="text-right shrink-0">
                    <Badge variant={auditOutcomeBadgeVariant(log.outcome)} label={log.outcome} />
                    <span className="font-mono text-[10px] text-text-muted block mt-1">
                      {new Date(log.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </SectionCard>

        {/* 4. Recent Recovery Requests */}
        <SectionCard
          eyebrow="Identity Verification Queue"
          title="Recent Recovery Requests"
          description={`${pendingRecoveryCount} pending manual review in queue.`}
          actions={
            <Button size="sm" variant="ghost" onClick={() => onNavigateTab('recovery')}>
              Review Queue →
            </Button>
          }
        >
          {recentRecoveries.length === 0 ? (
            <EmptyState
              icon={<ClipboardCheck className="h-7 w-7 text-teal" aria-hidden="true" />}
              title="No Recovery Requests"
              message="No lost-email or account reactivation requests exist right now."
            />
          ) : (
            <div className="divide-y divide-border-subtle">
              {recentRecoveries.map((req) => (
                <button
                  key={req.id}
                  type="button"
                  onClick={() => onNavigateTab('recovery')}
                  className="w-full text-left py-2.5 px-2 hover:bg-surface-elevated/70 rounded-sm transition flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2 font-mono text-xs">
                      <Activity className="w-3.5 h-3.5 text-cyan shrink-0" aria-hidden="true" />
                      <span className="font-semibold text-text-primary truncate">
                        #{req.id} · {req.request_type} · {req.submitted_identifier}
                      </span>
                    </div>
                    <p className="text-[11px] text-text-secondary truncate mt-0.5">{req.reason}</p>
                  </div>
                  <div className="text-right shrink-0">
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
                    <span className="font-mono text-[10px] text-text-muted block mt-1">
                      {new Date(req.created_at).toLocaleDateString()}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </SectionCard>
      </div>
    </div>
  );
};
