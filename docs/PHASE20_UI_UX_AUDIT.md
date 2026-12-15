# Phase 20.1 — Frontend UI/UX & Product Experience Audit

> **Scope & Boundaries:** Read-only UI/UX audit and implementation roadmap conducted across `frontend/src/`. No backend APIs, PostgreSQL schemas, authentication/RBAC enforcement, frozen Stage 4–14 ML models, or operating thresholds were altered.

---

## 1. Existing Application Structure

- **Stack:** React `19.3.1`, TypeScript `~7.0.2`, Vite `8.3.6`, Tailwind CSS `@tailwindcss/vite` `4.3.5`, `react-router-dom` `7.18.5`, `lucide-react` `1.73.0`, `recharts` `3.10.1`, `three` + `@react-three/fiber` + `@react-three/drei`, and `axios` `1.21.1`.
- **Directory Layout (`frontend/src/`):**
  - `pages/` — 22 route views (`14` authenticated workspace/admin/guard pages + `8` public/recovery auth pages).
  - `components/` — grouped into `admin/`, `auth/`, `common/`, `explain/`, `instruments/`, `layout/`, and `network/`.
  - `context/` — `AuthContext.tsx` (session hydration, logout state), `CommandFilterContext.tsx` (global date window).
  - `services/` — `api.ts` + 10 domain API modules (`authService`, `analyticsService`, `alertService`, `datasetService`, `modelService`, `predictionService`, `predictionHistoryService`, `supervisedService`, `transactionService`, `unsupervisedService`).
  - `data/` — `historicalBenchmarks.ts`, `transactionPresets.ts`.
  - `types/` — `api.ts`, `auth.ts`.
  - `utils/` — `networkGraphBuilder.ts` (graph derivation and 3D layout).
  - Styles — `index.css` (`@theme` tokens + custom scrollbar) and orphaned `App.css` (184 lines of unused Vite template CSS).

---

## 2. All Discovered Pages & Components

### Pages (`frontend/src/pages/`)
| Category | File | Lines | Route(s) | RBAC Scope |
| :--- | :--- | :---: | :--- | :--- |
| Public Auth | `LoginPage.tsx` | 28 | `/login` | Public (`PublicRoute`) |
| Public Auth | `RegisterPage.tsx` | 14 | `/register` | Public (`PublicRoute`) |
| Public Auth | `ForgotPasswordPage.tsx` | 149 | `/forgot-password` | Public |
| Public Auth | `ResetPasswordPage.tsx` | 220 | `/reset-password` | Public |
| Public Auth | `VerifyEmailPage.tsx` | 203 | `/verify-email` | Public |
| Public Auth | `RecoverUsernamePage.tsx` | 132 | `/recover-username` | Public |
| Public Auth | `AccountRecoveryPage.tsx` | 595 | `/account-recovery` | Public |
| Core Workspace | `Dashboard.tsx` | 1,112 | `/`, `/dashboard` | All signed-in (Read-only form notice for `viewer`) |
| Core Workspace | `FraudDetection.tsx` | 682 | `/predict`, `/detect` | `admin`, `analyst` (`RoleGuard`) |
| Core Workspace | `BatchAnalysis.tsx` | 429 | `/batch` | `admin`, `analyst` (`RoleGuard`) |
| Core Workspace | `Transactions.tsx` | 366 | `/transactions` | All signed-in (owner-scoped) |
| Core Workspace | `Investigations.tsx` | 837 | `/investigations`, `/investigations/:transactionId` | All signed-in (owner-scoped) |
| Core Workspace | `Alerts.tsx` | 483 | `/alerts` | All signed-in (read-only modal for `viewer`) |
| Core Workspace | `Explainability.tsx` | 442 | `/explain`, `/explainability` | `admin`, `analyst` (`RoleGuard`) |
| Analytics & Ops | `ModelAnalytics.tsx` | 318 | `/models` | All signed-in |
| Analytics & Ops | `PaymentInstruments.tsx` | 258 | `/instruments`, `/payment-instruments` | All signed-in |
| Analytics & Ops | `SystemStatus.tsx` | 259 | `/status` | All signed-in |
| ML Studio & Labs | `DatasetManagement.tsx` | 757 | `/datasets` | `admin`, `analyst` (`RoleGuard`) |
| ML Studio & Labs | `SupervisedLab.tsx` | 1,162 | `/supervised` | `admin`, `analyst` (`RoleGuard`) |
| ML Studio & Labs | `UnsupervisedLab.tsx` | 1,106 | `/unsupervised` | `admin`, `analyst` (`RoleGuard`) |
| Account & Admin | `ProfilePage.tsx` | 22 | `/profile` | All signed-in |
| Account & Admin | `AdminDashboardPage.tsx` | 396 | `/admin`, `/admin/*` | `admin` (`RoleGuard`) |
| Security Guard | `UnauthorizedPage.tsx` | 71 | `/unauthorized` | Signed-in fallback |

### Shared & Domain Components (`frontend/src/components/`)
- **Layout:** `AppLayout.tsx` (667 lines — active shell), `Sidebar.tsx` (112 lines — **unused dead legacy file**), `TopNavbar.tsx` (99 lines — **unused dead legacy file**).
- **Common (`components/common/`):** `StatCard.tsx` (114), `Badge.tsx` (50), `EmptyState.tsx` (55), `ErrorBanner.tsx` (46), `LoadingSpinner.tsx` (32).
- **Auth (`components/auth/`):** `AuthGuard.tsx` (34), `PublicRoute.tsx` (31), `RoleGuard.tsx` (43), `AuthShell.tsx` (103), `LoginForm.tsx` (163), `RegisterForm.tsx` (269), `PasswordInput.tsx` (71), `PasswordStrengthIndicator.tsx` (71), `LogoutButton.tsx` (46), `UserProfile.tsx` (419).
- **Admin:** `UserManagementPanel.tsx` (330).
- **Explainability, Instruments & Network:** `HumanExplanationCard.tsx` (294), `PaymentCard3D.tsx` (167), `TransactionNetworkContainer.tsx` (613), `TransactionNetwork3D.tsx` (377), `TransactionNetwork2DFallback.tsx` (207).

---

## 3. Current Design Inconsistencies

1. **Orphaned Legacy Code & Starter Assets:** `App.css`, `Sidebar.tsx`, `TopNavbar.tsx`, `assets/hero.png`, `assets/react.svg`, and `assets/vite.svg` remain in `frontend/src/` completely unreferenced (`Sidebar.tsx` and `TopNavbar.tsx` still use old `slate-950`/`blue-600`/`rounded-xl` styles).
2. **Design Token Fragmentation (`index.css` vs. Inline Hexes):** `index.css` declares `@theme` CSS variables (`--color-panel`, `--color-teal`, etc.), yet components bypass them with hundreds of inline hex values (`#102438`, `#102438/90`, `#0B1B2B`) alongside off-palette Tailwind utilities (`bg-orange-500/10`, `text-orange-400`, `slate-500` in `Dashboard.tsx`, `FraudDetection.tsx`, `TransactionNetworkContainer.tsx`, and `#A78BFA` violet in `SupervisedLab.tsx`).
3. **Border Radius Drift:** Five incompatible radius tiers appear across views (`rounded-sm`: 510 occurrences, `rounded-xs`: 62, `rounded-full`: 14, `rounded-xl`: 3, `rounded-lg`: 3).
4. **Inconsistent Page Headers & Breadcrumbs:** Pages repeat custom editorial headers (`text-2xl font-bold`, varying `pb-4` vs `pb-5`, inconsistent section numbering `"Section 08"`, `"Section 09"`, `"Phase 18 RBAC"`). There are zero breadcrumbs and no dynamic `<title>` updates per route.
5. **Monolithic Page Components:** `SupervisedLab.tsx` (1,162 lines), `Dashboard.tsx` (1,112 lines), `UnsupervisedLab.tsx` (1,106 lines), `Investigations.tsx` (837 lines), `DatasetManagement.tsx` (757 lines), and `FraudDetection.tsx` (682 lines) bundle forms, tables, charts, and API orchestration inline.
6. **Duplicated Prediction Form & Result Theme Logic:** Both `Dashboard.tsx` and `FraudDetection.tsx` implement nearly identical 47-feature prediction forms, preset selectors, accordion groups, and duplicated verdict stylers (`getResultTheme` vs `getResultPalette`).
7. **Legacy Color Aliases & Mixed StatCard Props:** `StatCard.tsx` still maintains unused legacy cases (`burgundy`, `champagne`, `charcoal`, `emerald`, `rose`, `gold`) alongside both `subtitle`/`subtext` and `accent`/`accentColor`.

---

## 4. Broken or Incomplete User Experiences

1. **Misleading Global Date-Range Filter in Top Header:** `AppLayout.tsx` renders the `All History / Last 24h / Last 7 Days / Last 30 Days` selector globally on every authenticated page, even though **only `Dashboard.tsx`** reads `useCommandFilter()`. On `/transactions`, `/alerts`, `/datasets`, `/supervised`, `/unsupervised`, and `/admin`, changing this dropdown produces zero effect.
2. **Inconsistent Backend Error Extraction (`err?.message` Fallback):** `Alerts.tsx`, `Dashboard.tsx`, `FraudDetection.tsx`, `Investigations.tsx`, `ModelAnalytics.tsx`, `SystemStatus.tsx`, `Transactions.tsx`, and `Explainability.tsx` extract `err?.message` instead of `extractErrorMessage(err)` from `services/api.ts`. When FastAPI returns HTTP `400/403/422` `{ error: { message, details } }`, users see generic Axios errors (`"Request failed with status code 422"`) instead of actionable validation guidance.
3. **Partial Client-Side Search & Stale Filter Triggers (`Transactions.tsx`):** `searchTxnId` only filters the currently fetched 15-row slice rather than querying the backend, and changing `senderFilter`, `minAmount`, or `maxAmount` does not automatically refetch without manual action.
4. **Missing Confirmation Dialogs for High-Impact Security Actions:**
   - `UserProfile.tsx` (`handleRevokeAllSessions`) signs out all active sessions immediately on a single click without a confirmation modal.
   - `UserManagementPanel.tsx` (`handleToggleStatus`) immediately deactivates a user account and revokes all their sessions without a confirmation prompt.
5. **Absent Skeleton Loaders & Unified Toast Feedback:** Only `StatCard.tsx` (1 line) uses an `animate-pulse` placeholder; all tables, detail panels, and modals rely on `<LoadingSpinner />`, causing vertical layout jumps. Success states have no global toast queue and are either inline banners or omitted (`Transactions`, `FraudDetection`).
6. **Batch CSV Client-Side Cap Discrepancy (`BatchAnalysis.tsx`):** Hard-truncates client-side CSV parsing at 500 rows cleanly, whereas backend `MAX_BATCH_SIZE` supports up to 1,000 transactions; large CSVs also rely on naive `.split(',')` without quoted-field CSV parsing.

---

## 5. Proposed Design System (Premium AML Command Centre)

### Color Palette Foundation (Strict Compliance)
- **Surfaces:** Main Canvas `#071321` (`bg-canvas`), Sidebar/Topbar `#0B1B2B` (`bg-shell`), Primary Card `#102438` (`bg-surface`), Elevated / Table Header `#142B40` (`bg-surface-elevated`), Borders `#243C52` (`border-default`) & `#1B3145` (`border-subtle`).
- **Semantic Accents:** Primary Action / Genuine / Healthy `#00BFA5`, Analytical / Info `#22B8CF`, Warning / Medium `#F0A44B`, Fraud / Critical / Destructive `#EF5350`.
- **Text Hierarchy:** Primary `#EAF0F5`, Secondary `#8FA3B8`, Muted Metadata `#6C849D` (minimum `4.5:1` AA contrast check on `#102438`/`#0B1B2B`).

### Typography, Spacing & Surface Standards
- **Typography:**
  - Page Title (`H1`): `font-heading text-2xl font-bold tracking-tight text-[#EAF0F5]`
  - Section Title (`H2`): `font-heading text-base font-semibold text-[#EAF0F5]`
  - Eyebrow / Breadcrumb / Table Headers: `font-mono text-[11px] uppercase tracking-wider text-[#8FA3B8]`
  - Numeric Telemetry, TxIDs, Thresholds, Probabilities: `font-mono tabular-nums`
- **Border Radius System (2-tier discipline):**
  - `rounded-md` (`6px`) for cards, modals, buttons, inputs, and dropdowns (`rounded-sm` / `rounded-xs` consolidated cleanly — zero `rounded-xl` or pill overload except status dots/avatars).
- **Standardized Primitive Library (`components/common/`):**
  - `PageHeader` (eyebrow + dynamic breadcrumb + H1 + concise purpose subtitle + primary action slot)
  - `SectionCard` (consistent header bar, body padding `p-5`, subtle `1px solid #243C52` border)
  - `Button` (variants: `primary`, `secondary`, `ghost`, `danger`; consistent heights `h-9` / `h-8` + focus-visible ring)
  - `DataTable` + `Pagination` (shared sticky headers, sorting indicators, tabular-nums, empty/skeleton states)
  - `ConfirmDialog` & `ToastProvider` (accessible modal/notifications for destructive and mutation actions)
  - `Skeleton` (table row, chart box, and card shimmer placeholders)

---

## 6. Required Component & Page Improvements

1. **Global Shell (`AppLayout.tsx`):**
   - Scope the top header `DateRange` selector cleanly (either visibly attach it only on routes that support date filtering, or wire `CommandFilterContext` across `/transactions`, `/alerts`, and `/dashboard`).
   - Add per-route breadcrumb bar + dynamic `document.title` manager.
   - Add collapsible desktop sidebar mode (expanded `240px` / icon rail `64px`) to give dense ML Labs and 3D Network charts more horizontal canvas.
   - Remove `App.css`, `Sidebar.tsx`, `TopNavbar.tsx`, and unused Vite starter `assets/*`.
2. **Unify Shared Prediction Workspace (`components/predict/TransactionScoringWorkspace.tsx`):**
   - Extract the shared 47-feature preset + form + verdict banner logic duplicated between `Dashboard.tsx` and `FraudDetection.tsx`.
3. **Standardize Error & Feedback Handling Across Pages:**
   - Replace all 11 raw `err?.message` calls across `Alerts`, `Dashboard`, `FraudDetection`, `Investigations`, `ModelAnalytics`, `SystemStatus`, `Transactions`, and `Explainability` with `extractErrorMessage(err)` and unified retryable `ErrorBanner` + toast confirmations.
4. **Decompose Monolithic Pages (>600 lines):**
   - Split `SupervisedLab.tsx`, `UnsupervisedLab.tsx`, `DatasetManagement.tsx`, `Investigations.tsx`, and `Dashboard.tsx` into focused presentational subcomponents (config panel, dataset inspector, metrics comparison table, chart cards).
5. **Confirmations on Destructive / High-Privilege Actions:**
   - Wrap session revocation (`UserProfile.tsx`), user activation/deactivation (`UserManagementPanel.tsx`), and recovery rejections (`AdminDashboardPage.tsx`) in `<ConfirmDialog>`.

---

## 7. Accessibility & Responsive Design Findings

- **Keyboard Focus Visibility (`focus-visible`):** `0` occurrences of `focus-visible:` across `frontend/src/**/*.tsx` — custom `<button>` and `<NavLink>` controls mostly override outlines (`focus:outline-none`) without accessible focus rings (`focus-visible:ring-2 focus-visible:ring-[#00BFA5]`).
- **Modal Dialog Semantics & `Escape` Handling:** Alert triage modal (`Alerts.tsx`), transaction detail modal (`Transactions.tsx`), and anomaly inspection modal (`UnsupervisedLab.tsx`) lack `role="dialog"`, `aria-modal="true"`, `aria-labelledby`, focus trapping, and `Escape` key closing.
- **Reduced Motion Support:** `@media (prefers-reduced-motion: reduce)` is missing in `index.css`; `animate-spin`, `animate-pulse`, and 3D `PaymentCard3D` rotation (`useFrame` ignores `prefers-reduced-motion`) continue animating regardless of OS accessibility preferences.
- **Mobile & Tablet Responsiveness:**
  - Navigation jumps directly from desktop `lg` (`1024px`) fixed sidebar to mobile hamburger menu — tablet widths (`768px–1023px`) lose quick navigation unless toggled repeatedly.
  - Dense wide tables (`UserManagementPanel.tsx`, `DatasetManagement.tsx` side-by-side diff, `Transactions.tsx`) rely on `overflow-x-auto` horizontal scrolling without sticky identifier columns or mobile summary cards.
  - Small interactive pills/close buttons (`p-0.5`, `py-1`, `text-[10px]`) drop below `36px–44px` minimum touch target height on touch viewports.

---

## 8. Prioritized Implementation Roadmap (Future Phase 20.2+)

| Priority | Phase / Workstream | Scope & Target Files | Expected Impact |
| :---: | :--- | :--- | :--- |
| **P0** | **20.2: Design Tokens, Dead Code Cleanup & Primitive Library** | Clean `App.css`, `Sidebar.tsx`, `TopNavbar.tsx`, unused assets; add `prefers-reduced-motion` + focus tokens in `index.css`; normalize `Badge`, `StatCard`, `ErrorBanner`, `EmptyState`; build `Button`, `PageHeader`, `SectionCard`, `DataTable`, `Pagination`, `ConfirmDialog`, `ToastProvider`, `Skeleton`. | Eliminates styling drift, dead code, missing focus rings, and unconfirmed destructive actions. |
| **P1** | **20.3: Shell, Navigation, Global Error Extraction & Route Titles** | Upgrade `AppLayout.tsx` (collapsible sidebar, route breadcrumbs, dynamic `<title>`, scoped `dateRange` visibility); switch all 11 raw `err?.message` catch blocks to `extractErrorMessage(err)`; add `role="dialog"` + `Escape` across modals. | Clear wayfinding on every page, accurate backend errors, and full keyboard/a11y compliance. |
| **P2** | **20.4: Dashboard, Fraud Detection & Investigations Modularization** | Extract shared `TransactionScoringWorkspace` for `Dashboard.tsx` & `FraudDetection.tsx`; add skeleton loaders, proper `Transactions.tsx` server/filter sync, quoted-field CSV parser in `BatchAnalysis.tsx`, and mobile table summaries. | Cuts code duplication by ~400 lines, removes layout shift, and polishes core demo screens. |
| **P3** | **20.5: Dataset Studio, Supervised/Unsupervised Labs & Admin Polish** | Modularize `DatasetManagement.tsx`, `SupervisedLab.tsx`, `UnsupervisedLab.tsx`, `AdminDashboardPage.tsx`, and `AccountRecoveryPage.tsx` using unified `SectionCard`, `DataTable`, chart containers, and confirmation flows. | Elevates academic lab & admin views to consistent command-centre presentation quality. |

---

## 9. Risks, Compatibility Concerns & Dependencies

- **RBAC & Auth Boundary Preservation:** Refactoring `AppLayout.tsx`, `Dashboard.tsx`, `Alerts.tsx`, `UserProfile.tsx`, and `AdminDashboardPage.tsx` must preserve every existing `RoleGuard`, `isViewer` read-only state, and `manualLogout` redirect behavior verified in Phases 16–19.
- **3D WebGL Performance (`Three.js` / `R3F`):** `TransactionNetwork3D.tsx` and `PaymentCard3D.tsx` use custom canvas hooks; styling wrappers must not force unnecessary React re-renders or resize thrashing of `<Canvas>`.
- **Browser E2E Selector Stability:** Existing verification scripts match visible headings/buttons (e.g., `Score Transaction & Persist`, `User & Role Management`, `Security Audit Logs`, `Read-Only Viewer Mode`, `API Online`); copy refinements during Phase 20.2+ must keep accessible labels and clear semantics intact.
- **No Unapproved Backend Contract Changes:** Frontend search/pagination improvements (such as `Transactions.tsx`) must work strictly within existing `/api/v1/transactions` query parameters (`limit`, `offset`, `sender_id`, `receiver_id`, `transaction_status`, `min_amount`, `max_amount`) unless explicitly scoped later.
