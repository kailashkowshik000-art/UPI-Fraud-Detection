import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { alertService } from '../../services/alertService';
import { analyticsService } from '../../services/analyticsService';
import { useCommandFilter } from '../../context/CommandFilterContext';
import { useAuth } from '../../context/AuthContext';
import { AppHeader } from './AppHeader';
import { DesktopSidebar, MobileNavDrawer } from './SidebarNav';
import { getRouteMeta } from './navigationConfig';

interface AppLayoutProps {
  children: React.ReactNode;
}

const SIDEBAR_STORAGE_KEY = 'upi_shell_sidebar_collapsed';

function getInitialSidebarCollapsed(): boolean {
  if (typeof window === 'undefined') return false;
  try {
    const saved = window.localStorage.getItem(SIDEBAR_STORAGE_KEY);
    if (saved === 'true') return true;
    if (saved === 'false') return false;
  } catch {
    // Ignore storage read failures in restricted environments
  }
  // Compact icon rail by default on 1024px-1279px tablet breakpoints; expanded on wide desktops
  return window.innerWidth >= 1024 && window.innerWidth < 1280;
}

export const AppLayout: React.FC<AppLayoutProps> = ({ children }) => {
  const location = useLocation();
  const navigate = useNavigate();
  const currentRouteKey = `${location.pathname}${location.hash}`;
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(getInitialSidebarCollapsed);
  const [mobileMenuRouteKey, setMobileMenuRouteKey] = useState<string | null>(null);
  const mobileMenuOpen = mobileMenuRouteKey === currentRouteKey;
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [openAlertsCount, setOpenAlertsCount] = useState<number>(0);
  const [apiHealthy, setApiHealthy] = useState<boolean>(true);
  const [isDbConnected, setIsDbConnected] = useState<boolean>(true);
  const [modelsLoaded, setModelsLoaded] = useState<number>(6);

  const mobileMenuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const { dateRange, setDateRange } = useCommandFilter();
  const { user } = useAuth();

  const routeMeta = useMemo(
    () => getRouteMeta(location.pathname, location.hash),
    [location.pathname, location.hash]
  );

  // Sync browser document title with active route and restore default on shell unmount
  useEffect(() => {
    const baseTitle = 'UPI Fraud Intelligence';
    document.title =
      routeMeta.title && routeMeta.title !== baseTitle
        ? `${routeMeta.title} — ${baseTitle}`
        : `${baseTitle} — AI-Powered Transaction Risk & Investigation Centre`;
  }, [routeMeta.title]);

  useEffect(() => {
    return () => {
      document.title = 'UPI Fraud Intelligence — AI-Powered Transaction Risk & Investigation Centre';
    };
  }, []);

  // Fetch live shell telemetry & open fraud alerts counter
  useEffect(() => {
    let active = true;
    const fetchStatus = async () => {
      try {
        const [alertData, healthData] = await Promise.allSettled([
          alertService.listAlerts({ alert_status: 'OPEN', limit: 1 }),
          analyticsService.getHealth(),
        ]);

        if (!active) return;

        if (alertData.status === 'fulfilled') {
          setOpenAlertsCount(alertData.value.total || 0);
        }
        if (healthData.status === 'fulfilled') {
          setApiHealthy(healthData.value.status === 'healthy');
          setIsDbConnected(healthData.value.database_connected);
          setModelsLoaded(healthData.value.models_loaded ?? 0);
        } else {
          setApiHealthy(false);
          setIsDbConnected(false);
        }
      } catch {
        if (!active) return;
        setApiHealthy(false);
        setIsDbConnected(false);
      }
    };
    fetchStatus();
    return () => {
      active = false;
    };
  }, [location.pathname]);

  const handleToggleSidebar = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(SIDEBAR_STORAGE_KEY, String(next));
      } catch {
        // Ignore storage write failures
      }
      return next;
    });
  };

  const handleGlobalSearch = (e: React.FormEvent) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) return;
    if (q.toUpperCase().startsWith('TXN_') || q.toUpperCase().startsWith('BATCH_')) {
      navigate(`/investigations/${encodeURIComponent(q)}`);
    } else {
      navigate(`/transactions?search=${encodeURIComponent(q)}`);
    }
    setSearchQuery('');
  };

  return (
    <div className="min-h-screen bg-canvas text-text-primary flex font-sans selection:bg-teal/25 selection:text-teal">
      {/* Desktop Collapsible AML Sidebar (inert while mobile overlay open) */}
      <DesktopSidebar
        user={user}
        pathname={location.pathname}
        hash={location.hash}
        openAlertsCount={openAlertsCount}
        modelsLoaded={modelsLoaded}
        apiHealthy={apiHealthy}
        isDbConnected={isDbConnected}
        collapsed={sidebarCollapsed}
      />

      {/* Main Column: Header + Content + Footer */}
      <div
        className="flex-1 flex flex-col min-w-0 min-h-screen"
        inert={mobileMenuOpen || undefined}
        aria-hidden={mobileMenuOpen || undefined}
      >
        <AppHeader
          user={user}
          routeMeta={routeMeta}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={handleToggleSidebar}
          mobileMenuOpen={mobileMenuOpen}
          onToggleMobileMenu={() =>
            setMobileMenuRouteKey((prev) => (prev === currentRouteKey ? null : currentRouteKey))
          }
          mobileMenuTriggerRef={mobileMenuTriggerRef}
          searchQuery={searchQuery}
          onSearchQueryChange={setSearchQuery}
          onSearchSubmit={handleGlobalSearch}
          dateRange={dateRange}
          onDateRangeChange={setDateRange}
          apiHealthy={apiHealthy}
          isDbConnected={isDbConnected}
          modelsLoaded={modelsLoaded}
          openAlertsCount={openAlertsCount}
          pathname={location.pathname}
        />

        <main className="flex-1 p-4 lg:p-6 bg-canvas min-w-0">
          <div className="max-w-[1640px] mx-auto space-y-6">{children}</div>

          {/* Academic Sandbox Disclaimer Footer */}
          <footer className="mt-12 pt-6 pb-4 border-t border-border max-w-[1640px] mx-auto text-xs text-text-secondary">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 text-[11px]">
              <div className="flex items-center gap-2">
                <span className="font-heading font-semibold text-text-primary">
                  UPI FRAUD INTELLIGENCE
                </span>
                <span className="text-teal" aria-hidden="true">
                  •
                </span>
                <span>AI-Powered Transaction Risk &amp; Investigation Centre</span>
              </div>
              <div className="font-mono text-text-secondary">
                LightGBM App (t*=0.1600) • CatBoost Combined (t*=0.9500) • TreeSHAP • WebGL 3D Network
              </div>
            </div>
            <p className="mt-2 text-[10px] text-text-secondary/80 leading-relaxed">
              <strong className="text-teal font-medium uppercase tracking-wider">
                Academic Research Prototype Disclaimer:{' '}
              </strong>
              All predictions, probability calibrations, and TreeSHAP explanations are computed using synthetic UPI transaction models trained on simulated attack archetypes. This platform does not connect to real NPCI clearing-house infrastructure or live commercial banking networks.
            </p>
          </footer>
        </main>
      </div>

      {/* Mobile Navigation Drawer */}
      <MobileNavDrawer
        open={mobileMenuOpen}
        onClose={() => setMobileMenuRouteKey(null)}
        triggerRef={mobileMenuTriggerRef}
        user={user}
        pathname={location.pathname}
        hash={location.hash}
        openAlertsCount={openAlertsCount}
        modelsLoaded={modelsLoaded}
        apiHealthy={apiHealthy}
        isDbConnected={isDbConnected}
        searchQuery={searchQuery}
        onSearchQueryChange={setSearchQuery}
        onSearchSubmit={handleGlobalSearch}
      />
    </div>
  );
};
