# Phase 20.5D – Administration Experience Report

**Platform:** UPI Fraud Detection and Intelligence Platform  
**Date:** 2026-12-10  
**Scope:** Frontend Administration Workspace Upgrade (`AdminDashboardPage`, User Management, Account Recovery Queue, Audit Log Viewer) while strictly preserving existing backend security controls, RBAC, PostgreSQL schemas, and frozen ML artifacts.

---

## 1. Executive Summary & Verification Status

Phase 20.5D upgrades the existing `/admin` workspace into a structured security and platform governance console built on the Phase 20.2 dark AML design system and shared UI primitives (`PageHeader`, `SectionCard`, `StatCard`, `DataTable`, `Pagination`, `ConfirmDialog`, `Badge`, `Button`, `ErrorBanner`, `EmptyState`, and `ToastProvider`).

During initial live browser testing, a reproducible query-parameter bug was caught in the **Account Recovery** tab (`ALL` filters sent literally to `/api/v1/auth/admin/recovery-requests`). The bug was fixed in `frontend/src/pages/AdminDashboardPage.tsx`, and all frontend builds, lints, backend regression tests, and live browser workflows were re-verified after the final edit.

| Check Category | Status | Summary |
| :--- | :--- | :--- |
| TypeScript (`npx tsc -b`) | **PASSED** | Exit code `0`, `0` errors |
| Production Build (`npm run build`) | **PASSED** | `vite build` succeeded in `3.98s` (`AdminDashboardPage` chunk `52.08 kB`) |
| Targeted Admin Lint (`npx oxlint` on 6 admin files) | **PASSED** | `0` warnings, `0` errors (`116` rules) |
| Repository-Wide Lint (`npm run lint`) | **PASSED** | `0` errors, `28` pre-existing warnings in unrelated files |
| Backend Regression Suite (`pytest`) | **PASSED** | `21 passed, 0 failed` (`29.56s`) across auth, recovery, RBAC, and security tests |
| Live Browser & Responsive Verification (`Admin`, `Analyst`, `Viewer`) | **PASSED** | Verified on `http://127.0.0.1:5173` across `1440x900`, `1024x768`, and `390x844`; `0` console errors and `0` failed HTTP requests |

---

## 2. Components Modified and Created

### Files Created
1. `frontend/src/components/admin/auditClassification.ts`
   - Exports `isSecurityAuditEvent`, `isAccountChangeEvent`, `buildUserLookupMap`, `formatUserIdentity`, `roleBadgeStyle`, and `auditOutcomeBadgeVariant`.
   - Categorizes persisted `auth_audit_logs` records into high-visibility security events (`DENIED` outcomes, failed/blocked logins, account lockouts, permission denials, deactivations, role changes, password resets, and session revocations) versus general account activity without modifying backend log payloads.
2. `frontend/src/components/admin/AdminOverviewPanel.tsx`
   - Renders the live PostgreSQL **Role & Verification Posture** summary grid (`Administrators`, `Analysts`, `Viewers`, `Active`, `Inactive`, `Email Verified`) and a 2x2 real-data feed layout (**Recent User Registrations**, **Recent Security Events**, **Recent Account & Role Changes**, and **Recent Recovery Requests**).
3. `frontend/src/components/admin/RecoveryManagementPanel.tsx`
   - Renders the filterable, paginated (`8` items/page) manual account recovery verification queue (`LOST_EMAIL` and `ACCOUNT_REACTIVATION`) with identity lookups, submitted reason inspection, administrative decision notes, optional `newEmail` entry for `LOST_EMAIL`, and `ConfirmDialog`-gated `Approve` / `Reject` actions.
4. `frontend/src/components/admin/AuditLogViewerPanel.tsx`
   - Renders the multi-facet authentication and security audit log viewer (`All Events` / `Security Events` / `Account Activity` category tabs, Event Type dropdown, User/Actor dropdown, Date Range presets `24H` / `7D` / `Custom Date Range`, keyword search, `DataTable`, `Pagination` at `15` items/page, and an accessible portal-rendered Event Detail dialog).

### Files Modified
1. `frontend/src/components/admin/UserManagementPanel.tsx`
   - Upgraded to use `SectionCard`, `Button`, `DataTable`, `Pagination` (`10` accounts/page), `Badge`, `ErrorBanner`, `ConfirmDialog`, `useToast`, and `useAuth`.
2. `frontend/src/pages/AdminDashboardPage.tsx`
   - Upgraded to use `PageHeader`, 5 real PostgreSQL KPI `StatCard`s, a `role="tablist"` 4-tab workspace (`Overview`, `User Management`, `Account Recovery`, `Audit Logs`), cross-tab detail inspection, `ToastProvider` notifications, and normalized recovery filter parameters (`'ALL'` -> `undefined`).

---

## 3. Feature Details & Defect Fixed During Browser Testing

### 3.1 Administration Overview Dashboard (`AdminDashboardPage.tsx`, `AdminOverviewPanel.tsx`)
All metrics originate strictly from live backend responses (`/auth/admin/users`, `/auth/admin/recovery-requests`, and `/auth/admin/audit-logs`), with zero hardcoded counts:
- **KPI Strip (5 `StatCard` metrics):**
  - `Total Registered Users` (`userDirectoryTotal`, with verified email subtitle)
  - `Active Accounts` (`activeUsers`, with Admin / Analyst / Viewer counts)
  - `Inactive Accounts` (`inactiveUsers`)
  - `Pending Recovery` (`pendingRecoveryCount`, derived from unfiltered `/auth/admin/recovery-requests` alongside total recovery count)
  - `Security Audit Logs` (`auditTotal`, showing count of security-classified events in the loaded buffer)
- **Posture & Live Activity Feeds:**
  - Displays Administrators, Analysts, Viewers, Active, Inactive, and Email Verified counts.
  - Clicking an entry in **Recent User Registrations** jumps to `User Management` and opens that user's detail dialog; clicking an event in **Recent Security Events** or **Recent Account & Role Changes** jumps to `Audit Logs` and opens that event's detail dialog; clicking **Recent Recovery Requests** navigates to `Account Recovery`.

### 3.2 User Management Enhancements (`UserManagementPanel.tsx`)
- **Search & Filtering:** Server-backed filtering via `authService.listUsers` supporting debounced keyword search (`name`, `username`, `email`), Role filter (`admin`, `analyst`, `viewer`), and Status filter (`active`, `inactive`), plus filter clear/reset controls.
- **Paginated User Table:** Displays `Account Identity`, `Email & Verification`, `Role Assignment`, `Status`, `Registration & Last Login`, and `Actions` paginated at `10` rows per page.
- **User Details Modal (`role="dialog"`, `aria-modal="true"`):** Portal-rendered accessible modal with `#root` `inert` background handling, focus trap, Escape dismissal, and focus restoration. Displays strictly non-sensitive `UserPublic` fields (`id`, `full_name`, `username`, `email`, `role`, `is_active`, `is_verified`, `require_password_reset`, `created_at`, `updated_at`, `last_login_at`) and never displays password hashes or session/recovery tokens.
- **Confirmation-Gated Sensitive Changes & Safeguards:**
  - Role reassignment and account activation/deactivation require confirmation through `ConfirmDialog` with an editable audit reason note (`Audit Reason Note`); cancelling leaves user state untouched.
  - Frontend self-protection (`You` badge) and `Last Admin` safeguard indicators disable self-deactivation, self-demotion, and last-active-admin deactivation/demotion in the UI while preserving backend enforcement (`400`/`409`).
  - Deactivation confirmations explicitly warn administrators that backend logic revokes all active user sessions immediately upon deactivation.
  - All updates trigger `ToastProvider` feedback and refresh directory/governance metrics.

### 3.3 Account Recovery Management (`RecoveryManagementPanel.tsx`) & Browser Defect Fix
- **Reproducible Defect Found & Fixed:** During initial browser verification, selecting `All Types` or `All Statuses` in the Account Recovery tab passed `'ALL'` literally as query parameters (`?status_filter=PENDING&request_type=ALL` and `?status_filter=ALL&request_type=ALL`), causing the backend filter to return `0` items even though `1` pending `LOST_EMAIL` request (`#1`, `p17_usr_1796730656891`) existed.
- **Fix Applied (`frontend/src/pages/AdminDashboardPage.tsx`):** Initialized `recoveryTypeFilter` to `'ALL'` and normalized `'ALL'` / empty strings to `undefined` before calling `authService.listRecoveryRequests(normalizedStatus, normalizedType)`.
- **Features:** Server-backed status (`PENDING`, `APPROVED`, `REJECTED`, `ALL`) and request type (`ALL`, `LOST_EMAIL`, `ACCOUNT_REACTIVATION`) filters with pagination (`8` items/page), identity/evidence inspection, `LOST_EMAIL` verified email input, and `ConfirmDialog`-gated `Approve` / `Reject` actions without exposing raw tokens.

### 3.4 Audit Log Viewer (`AuditLogViewerPanel.tsx`)
- **Security vs. Account Activity Distinction:** Dedicated category filter tabs (`All Events`, `Security Events`, `Account Activity`) and row/modal classification badges (`Security Event` vs. `Account Activity`).
- **Multi-Facet Filtering & Pagination:** Filters the loaded audit buffer (fetched with the backend max `limit=200`) by Event Type dropdown, User/Actor dropdown, Date Range (`ALL`, `24H`, `7D`, and `CUSTOM` From/To date inputs), and text search (`event_type`, `outcome`, user/actor identity, `ip_address`, serialized `details_json`), paginated at `15` rows/page.
- **Audit Event Detail Modal:** Portal-rendered dialog (`role="dialog"`, `aria-modal="true"`, Escape & Tab-trap accessible, `#root` `inert` handling) displaying classification, outcome badge, target user, acting principal, client IP address, timestamp, and formatted `details_json` metadata (excluding secrets).

---

## 4. Security and RBAC Preservation

- **No Backend API or Policy Changes:** No backend endpoints, PostgreSQL tables, Alembic migrations, rate-limiting rules, CSRF protections, or ML artifacts/thresholds were modified.
- **Route & Role Enforcement Preserved:**
  - `/admin` and `/admin/*` remain wrapped in `RoleGuard` (`allowedRoles={['admin']}`) in `frontend/src/App.tsx`.
  - Backend `/auth/admin/*` endpoints remain gated by `Depends(require_admin_user)` in `src/backend/api/routes/auth.py` and self/last-admin guards remain enforced in `src/backend/services/admin_user_service.py`.
- **Zero Secret Exposure:** Password hashes, session tokens, and recovery tokens are never requested, logged, or rendered in any admin view.

---

## 5. Verification Results (Post-Final-Edit)

### 5.1 Frontend Checks
- **TypeScript (`npx tsc -b`):** Passed (`0` errors).
- **Production Build (`npm run build` / `tsc -b && vite build`):** Passed (`built in 3.98s`).
- **Targeted Admin Lint (`npx oxlint` on all 6 admin files):**
  - Files: `src/pages/AdminDashboardPage.tsx`, `src/components/admin/UserManagementPanel.tsx`, `src/components/admin/AdminOverviewPanel.tsx`, `src/components/admin/RecoveryManagementPanel.tsx`, `src/components/admin/AuditLogViewerPanel.tsx`, `src/components/admin/auditClassification.ts`
  - Result: **`0` warnings, `0` errors** (`116` rules).
- **Repository-Wide Lint (`npm run lint` / `oxlint`):** **`0` errors**, `28` pre-existing warnings in unrelated files across `91` files.

### 5.2 Backend Regression Suite
Executed command:
```powershell
python -m pytest tests/test_auth_stage16.py tests/test_recovery_phase17.py tests/test_rbac_isolation_phase18.py tests/test_security_reliability_phase19.py -q
```
- **Result:** **`21 passed, 0 failed`** (`10` warnings, completed in `29.56s`).

### 5.3 Live Browser & Responsive Verification
- **Host-Verified Origin:** `http://127.0.0.1:5173` (backend on `http://127.0.0.1:8000`; `blocked_origins: none`).
- **Host-Verified Latest Evidence Screenshot:** `<ARTIFACT_DIR>/browser_evidence_screenshot.png (preceded by `final_step_66.png`).
- **Admin (`p18admin`) Workflows Verified:**
  - **Overview Tab:** Verified `Security & Administration Centre` `PageHeader`, 5 PostgreSQL KPI cards (`Total Registered Users: 10`, `Active Accounts: 10`, `Inactive Accounts: 0`, `Pending Recovery: 1`, `Security Audit Logs: 15` initially / `19` after admin test actions), `Role & Verification Posture` strip (`Administrators: 1`, `Analysts: 7`, `Viewers: 2`, `Active: 10`, `Inactive: 0`, `Email Verified: 8`), all 4 feeds, and click-through from `Recent User Registrations` (`P20 Analyst`) into `User Management` modal + `Escape` close.
  - **User Management Tab:** Verified search (`p20` -> `2`), role filter (`Analyst: 7`, `Viewer: 2`, `Admin: 1`), status filter (`Active Only: 10`, `Inactive Only: 0`), `Clear Directory Filters`, pagination (`Showing 1 – 10 of 10`), `User Details` modal (`role="dialog"`, `aria-modal="true"`, Tab trap, `#root` `inert`, `Escape` focus restoration, zero password hashes/tokens), `p18admin` self/last-admin disabled controls (`You` / `Last Admin`), `ConfirmDialog` role change cancel + confirm with audit reason & immediate revert on `p20viewer`, and `Deactivate` -> `Activate` toggle with session-revocation warning, KPI updates, and `ToastProvider` feedback (restoring `p20viewer` to active `viewer`).
  - **Account Recovery Tab (Post-Fix Re-Verified):** Verified `Pending Review` + `All Types` (`GET ?status_filter=PENDING`, HTTP `200`, rendered `#1 LOST_EMAIL p17_usr_1796730656891`), `All Statuses` + `All Types` (`GET /api/v1/auth/admin/recovery-requests`, HTTP `200`, rendered `#1`), `Lost Email`, `Reactivation`, `Approved`, `Rejected` filters, and `Approve` / `Reject` `ConfirmDialog` open & cancel cleanly while leaving `#1` intact as `PENDING`.
  - **Audit Logs Tab:** Verified category tabs (`All Events: 19`, `Security Events: 10`, `Account Activity: 9`), Event Type dropdown (`ADMIN_USER_ROLE_CHANGED: 5`), User/Actor dropdown (`@p20viewer (#10): 6`), Date Range (`ALL`, `24H: 6`, `7D: 19`, `Custom Date Range` inputs), search (`ADMIN_USER_DEACTIVATED: 2`), pagination (`1/2` and `2/2`), freshly recorded `ADMIN_USER_ROLE_CHANGED` / `ADMIN_USER_DEACTIVATED` / `ADMIN_USER_ACTIVATED` rows, and Event Detail modal (`role="dialog"`, `aria-modal="true"`, `Escape` close + focus return).
- **Analyst (`p20analyst`) & Viewer (`p20viewer`) RBAC Verified:**
  - Both accounts hid all `/admin` navigation links (`a[href*="/admin"]` count = `0`, account menu hidden, drawer `ADMINISTRATION` limited to `System Status` and `User Profile`).
  - Direct navigation to `http://127.0.0.1:5173/admin` redirected both `p20analyst` and `p20viewer` to `http://127.0.0.1:5173/unauthorized` (`Your Active Role: ANALYST` / `VIEWER`, `Permitted Roles: ADMIN`) with zero administrative controls exposed.
- **Responsive Viewports, Accessibility & Network Telemetry:**
  - `1440x900`: `html`/`body` width `1434.4px` (`<= 1440px`), single-row tabs, `DataTable` scroll wrapper active, modal `576x379` centered, `#root` `inert` & Escape focus return passed.
  - `1024x768`: `html`/`body` width `1018.4px` (`<= 1024px`), single-row tabs, `DataTable` scroll wrapper active, modal `576x379` centered, `#root` `inert` & Escape focus return passed.
  - `390x844`: `html`/`body` width `384.8px` (`<= 390px`), tabs wrap across 2 rows without clipping, `DataTable` horizontal scroll wrapper (`309.6px` wrapper), modal `358.4x527.5` fits viewport cleanly, `#root` `inert` & Escape focus return passed. *(Container width containment was verified via `boundingBox()` widths because `page.evaluate` is disabled in the browser sandbox.)*
  - Console errors: `0`. Failed HTTP requests (`4xx`/`5xx`): `0`.

---

## 6. Known Limitations

1. **Audit Log Buffer Scope (`limit=200`):** `authService.listAuditLogs(200)` retrieves up to the `200` most recent audit log rows permitted by the existing backend endpoint (`min(max(limit, 1), 200)`). Client-side filtering (event type, user/actor, search, 24h/7d/custom date range) operates on that loaded buffer and clearly labels the buffer size in the section subtitle.
2. **User Directory Buffer (`limit=200`):** `authService.listUsers({ limit: 200, offset: 0 })` requests up to `200` matching user records per server filter query (`search`, `role`, `status_filter`) and paginates them at `10` rows/page on the client.
3. **Persistent Recovery Request State:** During browser testing, `Approve` and `Reject` `ConfirmDialog` flows were opened and verified on `#1` and cancelled to keep the test recovery record intact (`PENDING`); actual recovery approval/rejection persistence is verified by `tests/test_recovery_phase17.py` and `tests/test_rbac_isolation_phase18.py`.
