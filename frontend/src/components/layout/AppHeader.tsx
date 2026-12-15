import React, { useEffect, useRef, useState } from 'react';
import { Link, NavLink } from 'react-router-dom';
import {
  Bell,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  ShieldAlert,
  ShieldCheck,
  UserCircle,
  X,
} from 'lucide-react';
import { LogoutButton } from '../auth/LogoutButton';
import type { DateRangePreset } from '../../context/CommandFilterContext';
import type { UserPublic } from '../../types/auth';
import type { RouteMeta } from './navigationConfig';

interface AppHeaderProps {
  user: UserPublic | null;
  routeMeta: RouteMeta;
  sidebarCollapsed: boolean;
  onToggleSidebar: () => void;
  mobileMenuOpen: boolean;
  onToggleMobileMenu: () => void;
  mobileMenuTriggerRef: React.RefObject<HTMLButtonElement | null>;
  searchQuery: string;
  onSearchQueryChange: (value: string) => void;
  onSearchSubmit: (e: React.FormEvent) => void;
  dateRange: DateRangePreset;
  onDateRangeChange: (value: DateRangePreset) => void;
  apiHealthy: boolean;
  isDbConnected: boolean;
  modelsLoaded: number;
  openAlertsCount: number;
  pathname: string;
}

export const AppHeader: React.FC<AppHeaderProps> = ({
  user,
  routeMeta,
  sidebarCollapsed,
  onToggleSidebar,
  mobileMenuOpen,
  onToggleMobileMenu,
  mobileMenuTriggerRef,
  searchQuery,
  onSearchQueryChange,
  onSearchSubmit,
  dateRange,
  onDateRangeChange,
  apiHealthy,
  isDbConnected,
  modelsLoaded,
  openAlertsCount,
  pathname,
}) => {
  const [menuOpenPath, setMenuOpenPath] = useState<string | null>(null);
  const profileMenuOpen = menuOpenPath === pathname;
  const profileMenuRef = useRef<HTMLDivElement | null>(null);
  const profileTriggerRef = useRef<HTMLButtonElement | null>(null);

  const userRole = (user?.role || 'analyst').toLowerCase();
  const isAdmin = userRole === 'admin';

  const roleBadgeStyles =
    userRole === 'admin'
      ? 'bg-cyan/15 text-cyan border-cyan/40'
      : userRole === 'analyst'
      ? 'bg-teal/15 text-teal border-teal/40'
      : 'bg-amber/15 text-amber border-amber/40';

  useEffect(() => {
    if (!profileMenuOpen) return;

    const handleOutside = (e: MouseEvent) => {
      if (profileMenuRef.current && !profileMenuRef.current.contains(e.target as Node)) {
        setMenuOpenPath(null);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setMenuOpenPath(null);
        profileTriggerRef.current?.focus();
      }
    };

    document.addEventListener('mousedown', handleOutside);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [profileMenuOpen]);

  return (
    <header className="sticky top-0 z-40 bg-canvas/95 backdrop-blur-md border-b border-border">
      {/* Primary Toolbar Row */}
      <div className="h-14 px-3 sm:px-4 lg:px-6 flex items-center justify-between gap-2 sm:gap-3">
        {/* Left: Navigation Toggles + Compact Mobile Identity / Desktop Page Context */}
        <div className="flex items-center gap-2 sm:gap-3 min-w-0 flex-1 lg:flex-initial">
          <button
            ref={mobileMenuTriggerRef}
            type="button"
            onClick={onToggleMobileMenu}
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-nav-drawer"
            aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            className="lg:hidden min-h-[38px] min-w-[38px] inline-flex items-center justify-center rounded-sm border border-border-subtle bg-surface text-text-secondary hover:text-text-primary hover:border-teal/60 transition-colors shrink-0"
          >
            {mobileMenuOpen ? (
              <X className="w-4 h-4" aria-hidden="true" />
            ) : (
              <Menu className="w-4 h-4" aria-hidden="true" />
            )}
          </button>

          <button
            type="button"
            onClick={onToggleSidebar}
            aria-expanded={!sidebarCollapsed}
            aria-label={sidebarCollapsed ? 'Expand sidebar navigation' : 'Collapse sidebar navigation'}
            title={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden lg:inline-flex min-h-[36px] min-w-[36px] items-center justify-center rounded-sm border border-border bg-surface text-text-secondary hover:text-teal hover:border-teal/60 transition-colors shrink-0"
          >
            {sidebarCollapsed ? (
              <PanelLeftOpen className="w-4 h-4" aria-hidden="true" />
            ) : (
              <PanelLeftClose className="w-4 h-4" aria-hidden="true" />
            )}
          </button>

          {/* Mobile Brand Mark (fits safely on 390px without crowding right controls) */}
          <NavLink
            to="/dashboard"
            className="lg:hidden flex items-center gap-2 min-w-0 group"
          >
            <div className="w-8 h-8 rounded-sm bg-surface border border-border flex items-center justify-center text-teal shrink-0">
              <ShieldAlert className="w-4 h-4 text-teal" aria-hidden="true" />
            </div>
            <span className="font-heading font-bold text-xs tracking-wide text-text-primary truncate">
              UPI FRAUD INTEL
            </span>
          </NavLink>

          {/* Desktop Active Page Title & Context */}
          <div className="hidden lg:flex items-center gap-2.5 min-w-0">
            <span className="font-heading text-xs font-semibold text-text-primary whitespace-nowrap">
              {routeMeta.title}
            </span>
            <span className="text-border hidden xl:inline" aria-hidden="true">
              |
            </span>
            <span className="text-[11px] text-text-secondary truncate max-w-[280px] hidden xl:inline">
              {routeMeta.pageContext}
            </span>
          </div>
        </div>

        {/* Center: Global Search */}
        <div className="hidden md:flex flex-1 min-w-0 max-w-sm lg:max-w-md items-center">
          <form onSubmit={onSearchSubmit} className="relative flex-1 min-w-0">
            <Search
              className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              placeholder="Search TxID or VPA..."
              value={searchQuery}
              onChange={(e) => onSearchQueryChange(e.target.value)}
              aria-label="Global transaction search"
              className="w-full min-w-0 min-h-[36px] rounded-sm border border-border bg-surface pl-9 pr-3 py-1.5 text-xs text-text-primary placeholder:text-text-secondary/60 focus:border-teal font-mono transition-colors"
            />
          </form>
        </div>

        {/* Right: Telemetry, Alerts Notification Queue & User Menu */}
        <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
          <div
            className="hidden sm:flex min-h-[34px] items-center gap-1.5 px-2.5 py-1 rounded-sm bg-surface border border-border text-[11px] font-mono text-text-secondary"
            title="FastAPI Backend Status"
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${apiHealthy ? 'bg-teal' : 'bg-fraud'}`}
              aria-hidden="true"
            />
            <span className={apiHealthy ? 'text-text-primary' : 'text-fraud'}>
              {apiHealthy ? 'API Online' : 'API Offline'}
            </span>
          </div>

          <div
            className="hidden 2xl:flex min-h-[34px] items-center gap-1.5 px-2.5 py-1 rounded-sm bg-surface border border-border text-[11px] font-mono text-text-secondary"
            title="PostgreSQL 18 Relational Persistence"
          >
            <Database
              className={`w-3.5 h-3.5 ${isDbConnected ? 'text-cyan' : 'text-fraud'}`}
              aria-hidden="true"
            />
            <span>{isDbConnected ? 'PG 18 Ready' : 'PG Offline'}</span>
          </div>

          <NavLink
            to="/models"
            className="hidden 2xl:flex min-h-[34px] items-center gap-1.5 px-2.5 py-1 rounded-sm bg-surface border border-border hover:border-teal/60 text-[11px] font-mono text-text-primary transition-colors"
            title="Loaded ML Inference Checkpoints"
          >
            <Cpu className="w-3.5 h-3.5 text-teal" aria-hidden="true" />
            <span className="tabular-nums">{modelsLoaded}/6 Models</span>
          </NavLink>

          <NavLink
            to="/alerts"
            aria-label={`Fraud Alerts queue (${openAlertsCount} open)`}
            title={`${openAlertsCount} Open Fraud Alerts`}
            className="min-h-[36px] flex items-center gap-1.5 px-2 sm:px-2.5 py-1 rounded-sm bg-surface border border-border hover:border-fraud/60 transition-colors text-[11px] font-mono text-text-primary"
          >
            <Bell
              className={`w-3.5 h-3.5 ${openAlertsCount > 0 ? 'text-fraud' : 'text-text-secondary'}`}
              aria-hidden="true"
            />
            <span
              className={`px-1.5 py-0.5 rounded-sm text-[10px] font-bold tabular-nums leading-none ${
                openAlertsCount > 0 ? 'bg-fraud text-canvas' : 'text-text-secondary'
              }`}
            >
              {openAlertsCount}
            </span>
          </NavLink>

          {user && (
            <div className="relative" ref={profileMenuRef}>
              <button
                ref={profileTriggerRef}
                type="button"
                onClick={() => setMenuOpenPath((prev) => (prev === pathname ? null : pathname))}
                aria-expanded={profileMenuOpen}
                aria-haspopup="menu"
                aria-label={`User menu for ${user.full_name}`}
                className="min-h-[36px] flex items-center gap-1.5 sm:gap-2 px-1.5 sm:px-2.5 py-1 rounded-sm bg-surface border border-border hover:border-teal/60 transition-colors text-xs text-text-primary"
              >
                <span className="w-6 h-6 rounded-sm bg-teal/20 border border-teal/40 text-teal font-mono text-[10px] font-bold flex items-center justify-center shrink-0">
                  {user.full_name.slice(0, 2).toUpperCase()}
                </span>
                <span className="hidden md:inline font-medium max-w-[110px] truncate">
                  {user.full_name}
                </span>
                <span
                  className={`hidden sm:inline px-1.5 py-0.5 rounded-sm border font-mono text-[9px] font-bold uppercase ${roleBadgeStyles}`}
                >
                  {userRole}
                </span>
                <ChevronDown className="w-3.5 h-3.5 text-text-secondary shrink-0" aria-hidden="true" />
              </button>

              {profileMenuOpen && (
                <div
                  role="menu"
                  aria-label="Account actions"
                  className="aml-dropdown-surface absolute right-0 mt-2 w-64 max-w-[calc(100vw-1.5rem)] z-50 overflow-hidden"
                >
                  <div className="px-3.5 py-3 bg-surface border-b border-border space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-text-primary truncate">
                        {user.full_name}
                      </span>
                      <span
                        className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded-sm text-[10px] font-medium shrink-0 ${
                          user.is_verified
                            ? 'bg-teal/15 text-teal'
                            : 'bg-amber/15 text-amber'
                        }`}
                      >
                        {user.is_verified && <CheckCircle2 className="w-2.5 h-2.5" aria-hidden="true" />}
                        {user.is_verified ? 'Verified' : 'Unverified'}
                      </span>
                    </div>
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-[11px] font-mono text-text-secondary truncate">{user.email}</p>
                      <span
                        className={`px-1.5 py-0.5 rounded-sm border font-mono text-[9px] font-bold uppercase shrink-0 ${roleBadgeStyles}`}
                      >
                        {userRole}
                      </span>
                    </div>
                  </div>

                  <div className="p-2 space-y-1">
                    {isAdmin && (
                      <NavLink
                        to="/admin"
                        role="menuitem"
                        onClick={() => setMenuOpenPath(null)}
                        className="min-h-[36px] flex items-center gap-2 px-2.5 py-2 rounded-sm text-xs text-cyan hover:bg-surface transition-colors font-medium"
                      >
                        <ShieldCheck className="w-4 h-4 text-cyan shrink-0" aria-hidden="true" />
                        <span>User Management</span>
                      </NavLink>
                    )}
                    <NavLink
                      to="/profile"
                      role="menuitem"
                      onClick={() => setMenuOpenPath(null)}
                      className="min-h-[36px] flex items-center gap-2 px-2.5 py-2 rounded-sm text-xs text-text-primary hover:bg-surface hover:text-teal transition-colors"
                    >
                      <UserCircle className="w-4 h-4 text-teal shrink-0" aria-hidden="true" />
                      <span>User Profile &amp; Security</span>
                    </NavLink>
                    <LogoutButton
                      className="w-full min-h-[36px] flex items-center gap-2 px-2.5 py-2 rounded-sm text-xs text-fraud hover:bg-fraud/10 transition-colors"
                      onAfterLogout={() => setMenuOpenPath(null)}
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Sub-Row: Route-Aware Breadcrumbs + Scoped Dashboard Date Filter */}
      <div className="min-h-[38px] px-3 sm:px-4 lg:px-6 py-1.5 border-t border-border-subtle bg-sidebar/45 flex flex-wrap items-center justify-between gap-2">
        <nav
          aria-label="Breadcrumb"
          className="flex flex-wrap items-center gap-1.5 text-[11px] font-mono text-text-secondary min-w-0"
        >
          {routeMeta.breadcrumbs.map((crumb, idx) => {
            const isLast = idx === routeMeta.breadcrumbs.length - 1;
            return (
              <React.Fragment key={`${crumb.label}-${idx}`}>
                {idx > 0 && (
                  <ChevronRight className="w-3 h-3 opacity-60 shrink-0" aria-hidden="true" />
                )}
                {crumb.to && !isLast ? (
                  <Link
                    to={crumb.to}
                    className="hover:text-teal transition-colors rounded-sm px-0.5 truncate"
                  >
                    {crumb.label}
                  </Link>
                ) : (
                  <span
                    aria-current={isLast ? 'page' : undefined}
                    className={`truncate ${
                      isLast ? 'text-text-primary font-medium' : 'text-text-secondary'
                    }`}
                  >
                    {crumb.label}
                  </span>
                )}
              </React.Fragment>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 shrink-0">
          {routeMeta.supportsDateFilter ? (
            <div
              className="flex items-center gap-1.5 rounded-sm border border-border bg-surface px-2.5 py-1 text-[11px] font-mono text-text-secondary focus-within:border-teal"
              title="Filters Dashboard analytics telemetry, alerts window, and 3D transaction network"
            >
              <Calendar className="w-3.5 h-3.5 text-cyan shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline text-[10px] uppercase tracking-wider text-text-secondary">
                Dashboard Window:
              </span>
              <select
                aria-label="Dashboard date range filter"
                value={dateRange}
                onChange={(e) => onDateRangeChange(e.target.value as DateRangePreset)}
                className="bg-transparent text-text-primary cursor-pointer rounded-sm"
              >
                <option value="ALL" className="bg-sidebar">
                  All History
                </option>
                <option value="24H" className="bg-sidebar">
                  Last 24h
                </option>
                <option value="7D" className="bg-sidebar">
                  Last 7 Days
                </option>
                <option value="30D" className="bg-sidebar">
                  Last 30 Days
                </option>
              </select>
            </div>
          ) : (
            <span className="hidden md:inline font-mono text-[10px] uppercase tracking-wider text-text-muted">
              {routeMeta.section}
            </span>
          )}
        </div>
      </div>
    </header>
  );
};
