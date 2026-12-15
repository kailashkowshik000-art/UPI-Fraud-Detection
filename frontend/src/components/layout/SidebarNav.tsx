import React, { useEffect, useRef, useState } from 'react';
import { NavLink } from 'react-router-dom';
import { Search, ShieldAlert, X } from 'lucide-react';
import { LogoutButton } from '../auth/LogoutButton';
import type { UserPublic } from '../../types/auth';
import {
  filterNavGroupsByRole,
  isNavItemActive,
  type NavItemConfig,
} from './navigationConfig';

interface SidebarBaseProps {
  user: UserPublic | null;
  pathname: string;
  hash: string;
  openAlertsCount: number;
  modelsLoaded: number;
  apiHealthy: boolean;
  isDbConnected: boolean;
}

interface DesktopSidebarProps extends SidebarBaseProps {
  collapsed: boolean;
}

export const DesktopSidebar: React.FC<DesktopSidebarProps> = ({
  user,
  pathname,
  hash,
  openAlertsCount,
  modelsLoaded,
  collapsed,
}) => {
  const userRole = (user?.role || 'analyst').toLowerCase();
  const groups = filterNavGroupsByRole(userRole);
  const primaryGroups = groups.filter((g) => g.sectionType === 'primary');
  const adminGroups = groups.filter((g) => g.sectionType === 'admin');

  const [tooltip, setTooltip] = useState<{ label: string; top: number; left: number } | null>(null);

  const showTooltip = (e: React.SyntheticEvent<HTMLElement>, label: string) => {
    if (!collapsed) return;
    const rect = e.currentTarget.getBoundingClientRect();
    setTooltip({
      label,
      top: rect.top + rect.height / 2,
      left: rect.right + 10,
    });
  };

  const hideTooltip = () => setTooltip(null);

  const renderNavItem = (item: NavItemConfig) => {
    const active = isNavItemActive(item, pathname, hash);
    const Icon = item.icon;
    const badgeCount = item.id === 'fraud-alerts' && openAlertsCount > 0 ? openAlertsCount : undefined;

    const activeStyles = item.isAdminAccent
      ? 'bg-cyan/15 text-cyan font-semibold border-l-2 border-cyan'
      : 'bg-teal/15 text-teal font-semibold border-l-2 border-teal';

    return (
      <NavLink
        key={item.id}
        to={item.path}
        title={collapsed ? item.label : undefined}
        aria-label={item.label}
        onMouseEnter={(e) => showTooltip(e, item.label)}
        onMouseLeave={hideTooltip}
        onFocus={(e) => showTooltip(e, item.label)}
        onBlur={hideTooltip}
        className={`group relative flex items-center ${
          collapsed ? 'justify-center px-2' : 'justify-between px-3'
        } min-h-[38px] py-2 text-xs font-medium rounded-sm transition-colors ${
          active
            ? activeStyles
            : 'text-text-secondary hover:text-text-primary hover:bg-surface'
        }`}
      >
        <div className={`flex items-center ${collapsed ? 'justify-center' : 'gap-2.5 min-w-0'}`}>
          <Icon
            className={`w-4 h-4 shrink-0 ${
              active
                ? item.isAdminAccent
                  ? 'text-cyan'
                  : 'text-teal'
                : item.isAdminAccent
                ? 'text-cyan/80 group-hover:text-cyan'
                : 'text-text-secondary group-hover:text-text-primary'
            }`}
            aria-hidden="true"
          />
          {!collapsed && <span className="truncate">{item.label}</span>}
        </div>

        {!collapsed && badgeCount !== undefined && (
          <span className="px-1.5 py-0.5 rounded-sm bg-fraud/20 text-fraud border border-fraud/35 font-mono text-[10px] font-bold tabular-nums">
            {badgeCount}
          </span>
        )}

        {collapsed && badgeCount !== undefined && (
          <span
            aria-hidden="true"
            className="absolute top-1.5 right-2 h-2 w-2 rounded-full bg-fraud ring-2 ring-sidebar"
          />
        )}
      </NavLink>
    );
  };

  return (
    <aside
      aria-label="Primary sidebar navigation"
      className={`hidden lg:flex shrink-0 bg-sidebar border-r border-border flex-col justify-between transition-[width] duration-200 ${
        collapsed ? 'w-[72px]' : 'w-64'
      }`}
    >
      {/* Top Brand Block & Primary Navigation */}
      <div className="flex flex-col min-h-0 flex-1 overflow-y-auto">
        <div
          className={`h-14 shrink-0 border-b border-border flex items-center ${
            collapsed ? 'justify-center px-2' : 'px-4 gap-3'
          }`}
        >
          <NavLink
            to="/dashboard"
            aria-label="UPI Fraud Intelligence Dashboard"
            className="flex items-center gap-2.5 group min-w-0 rounded-sm"
          >
            <div className="w-9 h-9 rounded-sm bg-surface border border-border flex items-center justify-center text-teal group-hover:border-teal transition-colors shrink-0">
              <ShieldAlert className="w-5 h-5 text-teal" aria-hidden="true" />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <span className="font-heading font-bold text-xs tracking-wide text-text-primary truncate">
                    UPI FRAUD INTEL
                  </span>
                  <span className="text-[9px] font-mono font-medium px-1.5 py-0.5 rounded-sm bg-teal/15 text-teal border border-teal/30 shrink-0">
                    AML
                  </span>
                </div>
                <p className="text-[10px] text-text-secondary truncate">
                  Transaction Risk Centre
                </p>
              </div>
            )}
          </NavLink>
        </div>

        <nav className="flex-1 py-4 space-y-5 px-2" aria-label="Workspace modules">
          {primaryGroups.map((group, idx) => (
            <div
              key={group.id}
              className={idx > 0 ? 'pt-3 border-t border-border-subtle' : ''}
            >
              {!collapsed ? (
                <div className="px-2.5 mb-1.5">
                  <span className="font-mono text-[10px] font-semibold uppercase tracking-widest text-text-muted">
                    {group.label}
                  </span>
                </div>
              ) : (
                <span className="sr-only">{group.label}</span>
              )}
              <div className="space-y-0.5">{group.items.map(renderNavItem)}</div>
            </div>
          ))}
        </nav>
      </div>

      {/* Separated Account / Administration & Telemetry Footer */}
      <div className="shrink-0 border-t border-border bg-sidebar">
        {adminGroups.map((group) => (
          <nav
            key={group.id}
            aria-label="Account and administration"
            className="px-2 py-3 space-y-0.5"
          >
            {!collapsed ? (
              <div className="px-2.5 mb-1.5">
                <span className="font-mono text-[10px] font-semibold uppercase tracking-widest text-cyan/80">
                  {group.label}
                </span>
              </div>
            ) : (
              <span className="sr-only">{group.label}</span>
            )}
            {group.items.map(renderNavItem)}
          </nav>
        ))}

        {!collapsed ? (
          <div className="px-4 py-3 border-t border-border-subtle space-y-1.5 text-[10px] font-mono text-text-secondary">
            <div className="flex items-center justify-between">
              <span>Models Ready</span>
              <span className="text-teal font-semibold tabular-nums">{modelsLoaded} / 6</span>
            </div>
            <div className="flex items-center justify-between">
              <span>Thresholds</span>
              <span className="text-text-primary tabular-nums">t* = 0.16 / 0.95</span>
            </div>
          </div>
        ) : (
          <div
            className="py-2.5 border-t border-border-subtle flex flex-col items-center text-[10px] font-mono text-teal"
            title={`${modelsLoaded}/6 Models Loaded • Thresholds t* = 0.16 / 0.95`}
          >
            <span className="tabular-nums">{modelsLoaded}/6</span>
          </div>
        )}
      </div>

      {/* Floating Compact Tooltip */}
      {collapsed && tooltip && (
        <div
          role="tooltip"
          style={{ top: tooltip.top, left: tooltip.left }}
          className="pointer-events-none fixed z-50 -translate-y-1/2 rounded-sm border border-border bg-surface-elevated px-2.5 py-1.5 text-xs font-medium text-text-primary shadow-dropdown whitespace-nowrap"
        >
          {tooltip.label}
        </div>
      )}
    </aside>
  );
};

interface MobileNavDrawerProps extends SidebarBaseProps {
  open: boolean;
  onClose: () => void;
  triggerRef: React.RefObject<HTMLButtonElement | null>;
  searchQuery: string;
  onSearchQueryChange: (value: string) => void;
  onSearchSubmit: (e: React.FormEvent) => void;
}

const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), textarea:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])';

export const MobileNavDrawer: React.FC<MobileNavDrawerProps> = ({
  open,
  onClose,
  triggerRef,
  user,
  pathname,
  hash,
  openAlertsCount,
  apiHealthy,
  isDbConnected,
  searchQuery,
  onSearchQueryChange,
  onSearchSubmit,
}) => {
  const drawerRef = useRef<HTMLDivElement | null>(null);
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const wasOpenRef = useRef(false);

  const userRole = (user?.role || 'analyst').toLowerCase();
  const groups = filterNavGroupsByRole(userRole);

  useEffect(() => {
    if (!open) {
      if (wasOpenRef.current) {
        wasOpenRef.current = false;
        triggerRef.current?.focus();
      }
      return;
    }

    wasOpenRef.current = true;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const focusTimer = window.setTimeout(() => {
      closeButtonRef.current?.focus();
    }, 0);

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key === 'Tab' && drawerRef.current) {
        const focusables = Array.from(
          drawerRef.current.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)
        );
        if (focusables.length === 0) return;

        const first = focusables[0];
        const last = focusables[focusables.length - 1];

        if (e.shiftKey) {
          if (document.activeElement === first || !drawerRef.current.contains(document.activeElement)) {
            e.preventDefault();
            last.focus();
          }
        } else if (document.activeElement === last || !drawerRef.current.contains(document.activeElement)) {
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
    };
  }, [open, onClose, triggerRef]);

  if (!open) return null;

  return (
    <div
      className="lg:hidden fixed inset-0 z-50 bg-[#071321]/80 backdrop-blur-sm flex"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        id="mobile-nav-drawer"
        ref={drawerRef}
        role="dialog"
        aria-modal="true"
        aria-label="Primary navigation"
        className="w-[290px] max-w-[85vw] bg-sidebar border-r border-border h-full flex flex-col justify-between p-3 overflow-y-auto shadow-modal"
      >
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 pb-3 border-b border-border px-1">
            <div className="flex items-center gap-2 min-w-0">
              <div className="w-8 h-8 rounded-sm bg-surface border border-border flex items-center justify-center text-teal shrink-0">
                <ShieldAlert className="w-4 h-4 text-teal" aria-hidden="true" />
              </div>
              <div className="min-w-0">
                <span className="block font-heading font-bold text-xs text-text-primary truncate">
                  UPI FRAUD INTEL
                </span>
                <span className="block text-[10px] font-mono text-text-secondary truncate">
                  AML Command Shell
                </span>
              </div>
            </div>
            <button
              ref={closeButtonRef}
              type="button"
              onClick={onClose}
              className="min-h-[38px] min-w-[38px] inline-flex items-center justify-center rounded-sm text-text-secondary hover:text-text-primary hover:bg-surface transition-colors"
              aria-label="Close navigation menu"
            >
              <X className="w-5 h-5" aria-hidden="true" />
            </button>
          </div>

          <form
            onSubmit={(e) => {
              onSearchSubmit(e);
              onClose();
            }}
          >
            <div className="relative">
              <Search
                className="absolute left-3 top-2.5 h-3.5 w-3.5 text-text-secondary"
                aria-hidden="true"
              />
              <input
                type="text"
                placeholder="Search TxID or VPA..."
                value={searchQuery}
                onChange={(e) => onSearchQueryChange(e.target.value)}
                aria-label="Search transaction or VPA"
                className="aml-input pl-9 pr-3 font-mono"
              />
            </div>
          </form>

          <nav className="space-y-4" aria-label="Mobile workspace navigation">
            {groups.map((group) => (
              <div
                key={group.id}
                className={
                  group.sectionType === 'admin'
                    ? 'pt-3 border-t border-border'
                    : 'pt-1'
                }
              >
                <span
                  className={`px-2.5 mb-1.5 block font-mono text-[10px] font-semibold uppercase tracking-widest ${
                    group.sectionType === 'admin' ? 'text-cyan/80' : 'text-text-muted'
                  }`}
                >
                  {group.label}
                </span>
                <div className="space-y-0.5">
                  {group.items.map((item) => {
                    const active = isNavItemActive(item, pathname, hash);
                    const Icon = item.icon;
                    const badgeCount =
                      item.id === 'fraud-alerts' && openAlertsCount > 0 ? openAlertsCount : undefined;
                    return (
                      <NavLink
                        key={item.id}
                        to={item.path}
                        onClick={onClose}
                        className={`flex items-center justify-between min-h-[40px] px-3 py-2 text-xs font-medium rounded-sm transition-colors ${
                          active
                            ? item.isAdminAccent
                              ? 'bg-cyan/15 text-cyan font-semibold border-l-2 border-cyan'
                              : 'bg-teal/15 text-teal font-semibold border-l-2 border-teal'
                            : 'text-text-secondary hover:text-text-primary hover:bg-surface'
                        }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                          <span className="truncate">{item.label}</span>
                        </div>
                        {badgeCount !== undefined && (
                          <span className="px-1.5 py-0.5 rounded-sm bg-fraud text-canvas font-mono text-[10px] font-bold tabular-nums">
                            {badgeCount}
                          </span>
                        )}
                      </NavLink>
                    );
                  })}
                </div>
              </div>
            ))}
          </nav>
        </div>

        <div className="mt-4 pt-3 border-t border-border space-y-2.5 px-1">
          {user && (
            <div className="flex items-center justify-between gap-2 text-xs">
              <div className="min-w-0">
                <p className="font-medium text-text-primary truncate">{user.full_name}</p>
                <p className="text-[10px] font-mono uppercase text-text-secondary">
                  {userRole}
                </p>
              </div>
              <LogoutButton label="Sign Out" onAfterLogout={onClose} />
            </div>
          )}
          <div className="text-[10px] font-mono text-text-secondary flex items-center justify-between">
            <span>{apiHealthy ? 'API Online' : 'API Offline'}</span>
            <span>{isDbConnected ? 'PG 18 Connected' : 'PG Offline'}</span>
          </div>
        </div>
      </div>
    </div>
  );
};
