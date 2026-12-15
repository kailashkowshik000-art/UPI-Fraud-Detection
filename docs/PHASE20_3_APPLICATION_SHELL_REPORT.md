# Phase 20.3 Application Shell Redesign Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 8, 2026  
**Scope:** Global Application Shell (`AppLayout`, Collapsible Desktop Sidebar, Mobile Drawer, Application Header, Route Breadcrumbs & Titles, Scoped Date Filter, Accessibility & `Alerts` Incident Dossier Dialog, Multi-Role Browser Verification)

---

## 1. Files Modified and Created

### Created (3 files + report)
- [`frontend/src/components/layout/navigationConfig.ts`](frontend/src/components/layout/navigationConfig.ts) — Typed navigation groups, role visibility rules (`filterNavGroupsByRole`), active-route matching including `/dashboard#transaction-network` (`isNavItemActive`), and route-aware metadata (`getRouteMeta`: titles, breadcrumbs, page context, `supportsDateFilter`).
- [`frontend/src/components/layout/SidebarNav.tsx`](frontend/src/components/layout/SidebarNav.tsx) — `DesktopSidebar` (expanded `256px` / compact `72px` icon rail with floating pointer/focus tooltips) and `MobileNavDrawer` (accessible slide-out dialog drawer with backdrop click, `Escape` dismissal, focus trap, and body scroll lock).
- [`frontend/src/components/layout/AppHeader.tsx`](frontend/src/components/layout/AppHeader.tsx) — Compact responsive global header with sidebar toggles, page context, search, live alerts link, accessible user profile menu (`Escape` + outside click), route breadcrumb bar, and Dashboard-scoped date filter.
- `docs/PHASE20_3_APPLICATION_SHELL_REPORT.md` — This verification report.

### Modified (4 files)
- [`frontend/src/components/layout/AppLayout.tsx`](frontend/src/components/layout/AppLayout.tsx) — Decomposed monolithic 667-line shell into `AppLayout`, `DesktopSidebar`, `MobileNavDrawer`, and `AppHeader`; added persistent `upi_shell_sidebar_collapsed` toggle state (compact default at `1024px–1279px` tablet width), `document.title` sync and unmount cleanup, `inert` background locking while the mobile drawer is open, and telemetry polling (`alertService.listAlerts`, `analyticsService.getHealth`).
- [`frontend/src/pages/Dashboard.tsx`](frontend/src/pages/Dashboard.tsx) — Added `<section id="transaction-network">` wrapper and hash scroll effect for `#transaction-network` navigation without inventing new router paths.
- [`frontend/src/pages/ProfilePage.tsx`](frontend/src/pages/ProfilePage.tsx) — Adopted shared `<PageHeader>` while preserving exact `User Profile & Security Settings` heading text.
- [`frontend/src/pages/Alerts.tsx`](frontend/src/pages/Alerts.tsx) — Hardened the existing Incident Dossier modal with `createPortal(..., document.body)`, `role="dialog"`, `aria-modal="true"`, `aria-labelledby="incident-dossier-title"`, `aria-describedby="incident-dossier-desc"`, `Escape` key & backdrop dismissal, body scroll lock, `#root` `inert`/`aria-hidden`, `Tab`/`Shift+Tab` focus trap, and focus restoration.

*No backend routes, PostgreSQL schemas, authentication cookies/CSRF, `RoleGuard` rules, or ML models/thresholds were altered.*

---

## 2. Sidebar Improvements

- **Structured AML Navigation Groups (`NAV_GROUPS`):**
  - `OVERVIEW`: Dashboard (`/dashboard`)
  - `TRANSACTION INTELLIGENCE`: Transactions (`/transactions`), Fraud Detection (`/predict`), Batch Analysis (`/batch`), Transaction Network (`/dashboard#transaction-network`), Payment Instruments (`/instruments`)
  - `DATA & MACHINE LEARNING`: Dataset Studio (`/datasets`), Supervised Learning (`/supervised`), Unsupervised Learning (`/unsupervised`), Model Analytics (`/models`), Explainability (`/explain`)
  - `INVESTIGATIONS`: Investigations (`/investigations`), Fraud Alerts (`/alerts` with live open alert counter)
  - `ADMINISTRATION` (visually separated footer block above telemetry readout): System Status (`/status`), User Management (`/admin`, Admin-only), User Profile (`/profile`)
- **Collapsible Desktop Modes (`DesktopSidebar`):**
  - Expanded (`w-64` / `256px`) displays brand header, uppercase mono group headings, active left-border indicators (`border-teal` / `border-cyan`), and telemetry counters (`Models Ready`, `t* = 0.16 / 0.95`).
  - Compact (`w-[72px]`) displays centered Lucide icons, compact alert dot indicator, native `title`/`aria-label`, and fixed-position `[role="tooltip"]` overlays on hover and keyboard focus (avoiding overflow clipping).
  - Tablet default (`1024px–1279px`) initializes collapsed unless the user overrides `localStorage` (`upi_shell_sidebar_collapsed`).
- **Role-Aware Filtering (`filterNavGroupsByRole`):** Links to restricted views (`Fraud Detection`, `Batch Analysis`, `Dataset Studio`, `Supervised Learning`, `Unsupervised Learning`, `Explainability`, and `User Management`) are rendered strictly according to `user.role`, mirroring existing `RoleGuard` policies in `App.tsx`.

---

## 3. Header Improvements

- **Navigation Controls:** Left mobile menu trigger (`lg:hidden`, `min-h-[38px] min-w-[38px]`, `aria-expanded`, `aria-controls="mobile-nav-drawer"`) and desktop collapse/expand button (`PanelLeftClose` / `PanelLeftOpen`, `aria-expanded={!sidebarCollapsed}`).
- **Mobile `390px` Clipping Resolution:** Streamlined left brand label (`UPI FRAUD INTEL`) with `min-w-0 truncate` and compact alert + profile button spacing so the top-right user menu (`PH` initials button) sits cleanly inside `390px` (`right: 372.8px <= 390px`).
- **Real Telemetry & Notifications Only:** Kept only verified backend-backed controls: `API Online/Offline` (`analyticsService.getHealth`), `PG 18 Ready`, `X/6 Models`, Open Fraud Alerts bell linking to `/alerts` (`openAlertsCount`), and the User Profile dropdown menu (`User Management` for Admin, `User Profile & Security`, and `LogoutButton` preserving `manualLogout`).

---

## 4. Breadcrumb & Page Title Implementation

- **Route-Aware Breadcrumbs (`getRouteMeta` + `AppHeader`):** Every authenticated route displays `<nav aria-label="Breadcrumb">` in the header sub-bar (e.g., `Workspace > Overview > Dashboard`, `Workspace > Data & Machine Learning > Dataset Studio`, `Workspace > Investigations > <TXN_ID>`), with `aria-current="page"` on the final segment.
- **Dynamic `document.title`:** Automatically updates per active route (e.g., `"Dashboard — UPI Fraud Intelligence"`, `"Dataset Studio — UPI Fraud Intelligence"`, `"Transaction Network — UPI Fraud Intelligence"`), and resets cleanly to `"UPI Fraud Intelligence — AI-Powered Transaction Risk & Investigation Centre"` on shell unmount (such as signing out to `/login`).
- **Heading Stability:** Preserved all existing page `<h1>` labels across feature pages (`ProfilePage.tsx` uses `<PageHeader>` with identical `User Profile & Security Settings` heading text; header context row avoids duplicate `<h1>` headings).

---

## 5. Date-Filter Behavior

- Audited all consumers of `CommandFilterContext` / `useCommandFilter`: `Dashboard.tsx` is the only consumer (`listRecentPredictionsPaged` bounds).
- Added `supportsDateFilter: boolean` to `RouteMeta` (`true` exclusively for `/`, `/dashboard`, and `/dashboard#transaction-network`; `false` on all other routes).
- `AppHeader` renders the `Dashboard Window` selector (`All History`, `Last 24h`, `Last 7 Days`, `Last 30 Days`) **only** on Dashboard routes, removing the misleading global dropdown from `/transactions`, `/datasets`, `/predict`, `/investigations`, `/alerts`, and `/admin`.

---

## 6. Responsive Improvements

- **Desktop (`1440x900`):** Expanded collapsible sidebar (`256px` <-> `72px`), full header search, page context, breadcrumbs, telemetry badges, and scoped Dashboard date window.
- **Tablet (`1024x768`):** Compact sidebar rail behavior with zero horizontal page overflow (`htmlWidth = 1018.4px <= 1024`) and clean non-overlapping header spacing.
- **Mobile (`390x844`):** Zero horizontal overflow (`htmlWidth = 384.8px <= 390`), zero clipped header buttons (`headerRight = 384.8px`, `profileTriggerRight = 372.8px`), accessible slide-out drawer (`290px` / `max-w-[85vw]`) containing search, grouped links, sign out, and API/PG status.

---

## 7. Accessibility Improvements

- **Mobile Drawer Dialog Semantics (`MobileNavDrawer`):** Renders with `role="dialog"`, `aria-modal="true"`, `aria-label="Primary navigation"`, `aria-controls` / `aria-expanded` synchronization on trigger button, `inert` + `aria-hidden="true"` on the main shell column while open, body scroll lock (`overflow: hidden`), `Tab`/`Shift+Tab` focus trap, `Escape` and backdrop dismissal, and focus restoration to the menu button on close.
- **User Profile Menu (`AppHeader`):** Includes `aria-expanded`, `aria-haspopup="menu"`, `role="menu"`, `role="menuitem"`, `Escape` closure returning focus to the profile trigger, and `36px+` menu item heights.
- **Alerts Incident Dossier Modal (`Alerts.tsx`):** Converted to React Portal modal with `role="dialog"`, `aria-modal="true"`, `aria-labelledby="incident-dossier-title"`, `aria-describedby="incident-dossier-desc"`, `Escape` and backdrop click dismissal (while not submitting), `#root` `inert` masking, `Tab`/`Shift+Tab` focus trapping, and focus restoration to the clicked `Triage / Edit` trigger button.

---

## 8. Role-Based Verification

| Role Tested | Visible Sidebar Scope | Restricted Routes Verification |
| --- | --- | --- |
| **Admin** (`p18admin`) | All groups including `Fraud Detection`, `Batch Analysis`, `Dataset Studio`, `Supervised Learning`, `Unsupervised Learning`, `Explainability`, and `User Management` (`/admin`) | Full shell & `/admin` access confirmed |
| **Analyst** (`p20analyst`) | Operational, ML Studio, and Investigations groups visible; `User Management` (`/admin`) hidden (`count: 0`) | Direct navigation to `/admin` redirected via `RoleGuard` to `/unauthorized` (`Insufficient Permissions`, `Your Active Role: ANALYST`) |
| **Viewer** (`p20viewer`) | Read-only routes visible (`Dashboard`, `Transactions`, `Transaction Network`, `Payment Instruments`, `Model Analytics`, `Investigations`, `Fraud Alerts`, `System Status`, `User Profile`); `Fraud Detection`, `Batch Analysis`, `Dataset Studio`, `Supervised Learning`, `Unsupervised Learning`, `Explainability`, and `User Management` hidden (`count: 0`) | Direct navigation to `/predict`, `/datasets`, and `/admin` redirected via `RoleGuard` to `/unauthorized`; `/alerts` displayed read-only queue |

---

## 9. TypeScript, Lint, Build & Regression Test Results

Executed after the final edit to `AppLayout.tsx` (and prior Python test suite verification):

| Check | Command | Exit Code | Observed Output |
| --- | --- | --- | --- |
| TypeScript | `npx tsc -b` | `0` | Passed cleanly with zero type errors |
| Linter | `npm run lint` (`oxlint`) | `0` | `Found 43 warnings and 0 errors. Finished in 263ms` (0 warnings/errors in `components/layout/*` and `ProfilePage.tsx`) |
| Production Bundle | `npm run build` (`vite build`) | `0` | `✓ 3136 modules transformed`, `✓ built in 4.59s` |
| Backend Auth / RBAC / Security Tests | `python -m pytest tests/test_auth_stage16.py tests/test_rbac_isolation_phase18.py tests/test_security_reliability_phase19.py -q` | `0` | `16 passed, 10 warnings in 29.77s` |

---

## 10. Browser Verification Summary

Verified live against FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`):
- **Desktop (`1440x900`):** Verified sidebar expand/collapse (`256px` <-> `72px`) + hover tooltip (`[role="tooltip"]`), breadcrumbs and `document.title` across `/dashboard`, `/datasets`, `/predict`, `/investigations`, `/alerts`, `/admin`, `/profile`, scoped date filter (`count: 1` on `/dashboard`, `count: 0` on `/datasets`, `/predict`, `/investigations`, `/alerts`, `/admin`), `#transaction-network` hash scrolling, `/alerts` Incident Dossier `[role="dialog"]` `Escape` closure + focus restoration to `Triage / Edit`, and post-logout `document.title` reset on `/login`.
- **Tablet (`1024x768`):** Verified `/dashboard`, `/datasets`, `/predict`, `/investigations`, `/alerts`, `/admin` (`htmlWidth = 1018.4px <= 1024`, `headerWidth = 762.4px`, `0` clipped or overlapping header controls).
- **Mobile (`390x844`):** Verified `/dashboard`, `/datasets`, `/investigations`, `/alerts`, `/admin` (`htmlWidth = 384.8px <= 390`, `button[aria-label^="User menu"]` `right = 372.8px`, `0` clipped elements), mobile drawer open + `overflow: hidden` body scroll lock + `Escape` close/focus restore + backdrop dismissal.
- **Console / Network State:** `0` console errors, `0` uncaught JS exceptions, `0` unexpected HTTP `>= 400` responses (only expected `GET /api/v1/auth/me -> 401` during unauthenticated `/login` session check).

---

## 11. Remaining Issues (Queued for Phases 20.4–20.5)

1. **Modal & Confirmation Adoption Beyond Shell / Alerts:** Custom overlays in `Transactions.tsx` and `UnsupervisedLab.tsx` still use local overlay markup rather than full `role="dialog"` / `Escape` handling, and destructive admin/profile controls (`UserManagementPanel.tsx` user deactivation, `UserProfile.tsx` session revocation) still await `ConfirmDialog` wrapping in Phases 20.4–20.5.
2. **Page-Level Design System & Error Extraction Consolidation:** `PageHeader`, `SectionCard`, `DataTable`, `Pagination`, `Skeleton`, and `extractErrorMessage(err)` rollout across monolithic pages (`Dashboard`, `DatasetManagement`, `SupervisedLab`, `UnsupervisedLab`, `Investigations`, `FraudDetection`, `Transactions`, `AdminDashboardPage`) remains scoped for Phases 20.4–20.5.
3. **Public Auth Page Specific Titles:** Public authentication pages (`/login`, `/register`, `/forgot-password`, `/reset-password`, `/verify-email`, `/recover-username`, `/account-recovery`) currently share the default platform title restored when leaving the authenticated shell.
