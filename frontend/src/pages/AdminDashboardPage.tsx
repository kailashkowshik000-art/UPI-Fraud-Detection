import React, { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  LayoutDashboard,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
  Users,
  UserX,
} from 'lucide-react';
import { AdminOverviewPanel } from '../components/admin/AdminOverviewPanel';
import { AuditLogViewerPanel } from '../components/admin/AuditLogViewerPanel';
import { isSecurityAuditEvent } from '../components/admin/auditClassification';
import { RecoveryManagementPanel } from '../components/admin/RecoveryManagementPanel';
import { UserManagementPanel } from '../components/admin/UserManagementPanel';
import { Button } from '../components/common/Button';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';
import { extractErrorMessage } from '../services/api';
import { authService } from '../services/authService';
import type { AuditLogItem, RecoveryRequestItem, UserPublic } from '../types/auth';

type AdminTab = 'overview' | 'users' | 'recovery' | 'audit';

export const AdminDashboardPage: React.FC = () => {
  const toast = useToast();
  const [activeTab, setActiveTab] = useState<AdminTab>('overview');

  // Shared governance dataset (all real PostgreSQL records via admin endpoints)
  const [directoryUsers, setDirectoryUsers] = useState<UserPublic[]>([]);
  const [userDirectoryTotal, setUserDirectoryTotal] = useState<number>(0);
  const [overviewRecoveryItems, setOverviewRecoveryItems] = useState<RecoveryRequestItem[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogItem[]>([]);
  const [auditTotal, setAuditTotal] = useState<number>(0);
  const [loadingGovernance, setLoadingGovernance] = useState<boolean>(true);
  const [governanceError, setGovernanceError] = useState<string | null>(null);
  const [governanceTick, setGovernanceTick] = useState<number>(0);

  // Filtered Recovery queue state
  const [recoveryItems, setRecoveryItems] = useState<RecoveryRequestItem[]>([]);
  const [recoveryStatusFilter, setRecoveryStatusFilter] = useState<string>('PENDING');
  const [recoveryTypeFilter, setRecoveryTypeFilter] = useState<string>('ALL');
  const [loadingRecovery, setLoadingRecovery] = useState<boolean>(true);
  const [recoveryError, setRecoveryError] = useState<string | null>(null);
  const [recoveryTick, setRecoveryTick] = useState<number>(0);

  // Cross-tab inspection state (Overview -> User Details / Audit Event Detail)
  const [inspectedUserFromOverview, setInspectedUserFromOverview] = useState<UserPublic | null>(
    null
  );
  const [inspectedAuditLog, setInspectedAuditLog] = useState<AuditLogItem | null>(null);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      setLoadingGovernance(true);
      setGovernanceError(null);
      try {
        const [usersRes, allRecoveryRes, auditRes] = await Promise.all([
          authService.listUsers({ limit: 200, offset: 0 }),
          authService.listRecoveryRequests(),
          authService.listAuditLogs(200),
        ]);
        if (!cancelled) {
          setDirectoryUsers(usersRes.items);
          setUserDirectoryTotal(usersRes.total);
          setOverviewRecoveryItems(allRecoveryRes.items);
          setAuditLogs(auditRes.items);
          setAuditTotal(auditRes.total);
        }
      } catch (err) {
        if (!cancelled) {
          setGovernanceError(extractErrorMessage(err));
        }
      } finally {
        if (!cancelled) {
          setLoadingGovernance(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [governanceTick]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      setLoadingRecovery(true);
      setRecoveryError(null);
      try {
        const normalizedStatus =
          recoveryStatusFilter && recoveryStatusFilter !== 'ALL' ? recoveryStatusFilter : undefined;
        const normalizedType =
          recoveryTypeFilter && recoveryTypeFilter !== 'ALL' ? recoveryTypeFilter : undefined;
        const res = await authService.listRecoveryRequests(normalizedStatus, normalizedType);
        if (!cancelled) {
          setRecoveryItems(res.items);
        }
      } catch (err) {
        if (!cancelled) {
          setRecoveryError(extractErrorMessage(err));
        }
      } finally {
        if (!cancelled) {
          setLoadingRecovery(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [recoveryStatusFilter, recoveryTypeFilter, recoveryTick]);

  const metrics = useMemo(() => {
    const activeUsers = directoryUsers.filter((u) => u.is_active).length;
    const inactiveUsers = directoryUsers.filter((u) => !u.is_active).length;
    const verifiedUsers = directoryUsers.filter((u) => u.is_verified).length;
    const activeAdminCount = directoryUsers.filter(
      (u) => u.role === 'admin' && u.is_active
    ).length;
    const adminCount = directoryUsers.filter((u) => u.role === 'admin').length;
    const analystCount = directoryUsers.filter((u) => u.role === 'analyst').length;
    const viewerCount = directoryUsers.filter((u) => u.role === 'viewer').length;
    const pendingRecoveryCount = overviewRecoveryItems.filter(
      (r) => r.status === 'PENDING'
    ).length;
    const securityEventsCount = auditLogs.filter(isSecurityAuditEvent).length;

    return {
      activeUsers,
      inactiveUsers,
      verifiedUsers,
      activeAdminCount,
      adminCount,
      analystCount,
      viewerCount,
      pendingRecoveryCount,
      securityEventsCount,
    };
  }, [directoryUsers, overviewRecoveryItems, auditLogs]);

  const triggerFullRefresh = () => {
    setGovernanceTick((t) => t + 1);
    setRecoveryTick((t) => t + 1);
  };

  const handleDecideRecovery = async (
    requestId: number,
    decision: 'APPROVED' | 'REJECTED',
    decisionNotes: string,
    newEmail?: string
  ) => {
    const res = await authService.decideRecoveryRequest(
      requestId,
      decision,
      decisionNotes,
      newEmail
    );
    toast.success(
      res.message || `Recovery request #${requestId} marked as ${decision}.`,
      decision === 'APPROVED' ? 'Recovery Request Approved' : 'Recovery Request Rejected'
    );
    triggerFullRefresh();
  };

  const tabs: Array<{
    id: AdminTab;
    label: string;
    icon: React.ReactNode;
    badge?: number | string;
  }> = [
    {
      id: 'overview',
      label: 'Overview',
      icon: <LayoutDashboard className="h-4 w-4" />,
    },
    {
      id: 'users',
      label: 'User Management',
      icon: <Users className="h-4 w-4" />,
      badge: userDirectoryTotal,
    },
    {
      id: 'recovery',
      label: 'Account Recovery',
      icon: <ShieldAlert className="h-4 w-4" />,
      badge: metrics.pendingRecoveryCount,
    },
    {
      id: 'audit',
      label: 'Audit Logs',
      icon: <Activity className="h-4 w-4" />,
      badge: auditTotal,
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="ADMINISTRATION & PLATFORM GOVERNANCE"
        title="Security & Administration Centre"
        description="Manage PostgreSQL user accounts, role-based access control, verified recovery approvals, and immutable authentication audit trails."
        breadcrumbs={[
          { label: 'Dashboard', to: '/dashboard' },
          { label: 'Administration' },
        ]}
        actions={
          <Button
            type="button"
            variant="secondary"
            size="sm"
            leftIcon={<RefreshCw className={`h-4 w-4 ${loadingGovernance ? 'animate-spin' : ''}`} />}
            onClick={triggerFullRefresh}
            disabled={loadingGovernance}
          >
            Refresh All Data
          </Button>
        }
      />

      {governanceError && (
        <ErrorBanner message={governanceError} onDismiss={() => setGovernanceError(null)} />
      )}

      {/* Real PostgreSQL Governance KPIs */}
      <section aria-label="Administration overview KPIs" className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <StatCard
          title="Total Registered Users"
          value={userDirectoryTotal}
          subtitle={`${metrics.verifiedUsers} email-verified accounts`}
          accent="cyan"
          icon={<Users className="h-4 w-4" />}
          loading={loadingGovernance && directoryUsers.length === 0}
        />
        <StatCard
          title="Active Accounts"
          value={metrics.activeUsers}
          subtitle={`${metrics.adminCount} Admin · ${metrics.analystCount} Analyst · ${metrics.viewerCount} Viewer`}
          accent="teal"
          icon={<UserCheck className="h-4 w-4" />}
          loading={loadingGovernance && directoryUsers.length === 0}
        />
        <StatCard
          title="Inactive Accounts"
          value={metrics.inactiveUsers}
          subtitle="Deactivated / revoked access"
          accent={metrics.inactiveUsers > 0 ? 'amber' : 'slate'}
          icon={<UserX className="h-4 w-4" />}
          loading={loadingGovernance && directoryUsers.length === 0}
        />
        <StatCard
          title="Pending Recovery"
          value={metrics.pendingRecoveryCount}
          subtitle={`${overviewRecoveryItems.length} total recovery requests`}
          accent={metrics.pendingRecoveryCount > 0 ? 'amber' : 'teal'}
          icon={<ShieldCheck className="h-4 w-4" />}
          loading={loadingGovernance && overviewRecoveryItems.length === 0}
        />
        <StatCard
          title="Security Audit Logs"
          value={auditTotal}
          subtitle={`${metrics.securityEventsCount} security events in latest ${auditLogs.length}`}
          accent="cyan"
          icon={<Activity className="h-4 w-4" />}
          loading={loadingGovernance && auditLogs.length === 0}
        />
      </section>

      {/* Primary Workspace Tabs */}
      <div
        role="tablist"
        aria-label="Administration sections"
        className="flex flex-wrap gap-2 border-b border-border pb-3"
      >
        {tabs.map((tab) => {
          const isSelected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              role="tab"
              id={`admin-tab-${tab.id}`}
              aria-selected={isSelected}
              aria-controls={`admin-panel-${tab.id}`}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`inline-flex items-center gap-2 rounded-sm border px-3.5 py-2 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal ${
                isSelected
                  ? 'border-teal/50 bg-teal/15 text-teal'
                  : 'border-border bg-surface text-text-secondary hover:bg-surface-elevated hover:text-text-primary'
              }`}
            >
              {tab.icon}
              <span>{tab.label}</span>
              {tab.badge !== undefined && (
                <span
                  className={`rounded-sm px-1.5 py-0.5 font-mono text-[10px] ${
                    isSelected
                      ? 'bg-teal/20 text-teal'
                      : 'bg-surface-elevated text-text-secondary'
                  }`}
                >
                  {tab.badge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      {/* Active Tab Panel */}
      <div
        role="tabpanel"
        id={`admin-panel-${activeTab}`}
        aria-labelledby={`admin-tab-${activeTab}`}
      >
        {activeTab === 'overview' && (
          <AdminOverviewPanel
            users={directoryUsers}
            totalUsers={userDirectoryTotal}
            recoveryRequests={overviewRecoveryItems}
            pendingRecoveryCount={metrics.pendingRecoveryCount}
            auditLogs={auditLogs}
            auditTotal={auditTotal}
            onNavigateTab={setActiveTab}
            onInspectUser={(targetUser) => {
              setInspectedUserFromOverview(targetUser);
              setActiveTab('users');
            }}
            onInspectAuditLog={(targetLog) => {
              setInspectedAuditLog(targetLog);
              setActiveTab('audit');
            }}
          />
        )}

        {activeTab === 'users' && (
          <UserManagementPanel
            activeAdminCount={metrics.activeAdminCount}
            onUsersUpdated={() => setGovernanceTick((t) => t + 1)}
            inspectedUserFromParent={inspectedUserFromOverview}
            onClearInspectedUserFromParent={() => setInspectedUserFromOverview(null)}
          />
        )}

        {activeTab === 'recovery' && (
          <RecoveryManagementPanel
            items={recoveryItems}
            users={directoryUsers}
            statusFilter={recoveryStatusFilter}
            onStatusFilterChange={setRecoveryStatusFilter}
            typeFilter={recoveryTypeFilter}
            onTypeFilterChange={setRecoveryTypeFilter}
            loading={loadingRecovery}
            error={recoveryError}
            onDismissError={() => setRecoveryError(null)}
            onDecideRequest={handleDecideRecovery}
          />
        )}

        {activeTab === 'audit' && (
          <AuditLogViewerPanel
            logs={auditLogs}
            totalServerCount={auditTotal}
            users={directoryUsers}
            loading={loadingGovernance}
            inspectedLog={inspectedAuditLog}
            onInspectLog={setInspectedAuditLog}
          />
        )}
      </div>
    </div>
  );
};

export default AdminDashboardPage;
