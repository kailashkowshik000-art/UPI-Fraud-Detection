# Phase 20.2 Design System & Accessibility Foundation Report

**Platform:** UPI Fraud Detection & AML Intelligence Platform  
**Date:** December 8, 2026  
**Scope:** Reusable Frontend Design System, Semantic CSS Tokens, Shared Accessibility Foundation, Primitive Refactors, Toast Wiring, and Dead-Code Cleanup (Zero Backend / Schema / ML / Route Changes)

---

## 1. Executive Summary

Phase 20.2 establishes a cohesive, reusable AML Command Centre frontend design system and accessibility foundation across `frontend/src/index.css` and `frontend/src/components/common/`, addressing the structural and visual fragmentation documented in [`docs/PHASE20_UI_UX_AUDIT.md`](docs/PHASE20_UI_UX_AUDIT.md). All work strictly preserved backend FastAPI endpoints, PostgreSQL schemas, authentication/RBAC guards, ML models/thresholds, SHAP computation, and existing frontend routes.

Key deliverables completed and verified:
- **Semantic Design Tokens & Utility Layers (`frontend/src/index.css`):** Unified `@theme` palette (`#071321` canvas, `#0B1B2B` sidebar, `#102438` surface, `#142B40` elevated surface, `#243C52` border, `#00BFA5` teal, `#22B8CF` cyan, `#F0A44B` amber, `#EF5350` fraud/danger, `#EAF0F5` / `#8FA3B8` text), typography (`DM Sans`, `Inter`, `JetBrains Mono`), 3-tier elevation shadows, and reusable `.aml-*` component utility classes.
- **8 Reusable Design-System Modules + Barrel (`frontend/src/components/common/`):** `Button`, `PageHeader`, `SectionCard`, `DataTable`, `Pagination`, `ConfirmDialog`, `ToastProvider` (+ `useToast`), `Skeleton` suite (`Skeleton`, `SkeletonText`, `SkeletonMetricCard`, `SkeletonCard`, `SkeletonTable`, `SkeletonChart`), and `index.ts`.
- **Existing Primitive Token Alignment:** Refactored `StatCard`, `Badge` (`RiskBadge`, `AlertStatusBadge`), `EmptyState`, `ErrorBanner`, and `LoadingSpinner` to consume canonical semantic design tokens, `Button`, and `Skeleton` while maintaining 100% backward compatibility with existing props.
- **Global Accessibility Hardening:** Added global `:focus-visible` `2px solid var(--color-teal)` rings, `min-h-[34px]`+ interactive touch targets in new controls, `inert` + `aria-hidden` focus trapping and focus restoration in `ConfirmDialog`, `aria-live` status/alert regions in `ToastProvider` and `LoadingSpinner`, and global `@media (prefers-reduced-motion: reduce)` handling.
- **Toast Wiring & Dead-Asset Removal:** Mounted `ToastProvider` inside `AuthProvider` in `frontend/src/App.tsx` and safely deleted 6 verified unused legacy files (`App.css`, `Sidebar.tsx`, `TopNavbar.tsx`, `hero.png`, `react.svg`, `vite.svg`).

---

## 2. Semantic Design Tokens & Styling Foundation

All canonical tokens are declared in [`frontend/src/index.css`](frontend/src/index.css) via Tailwind CSS v4 `@theme` directives, automatically exposing semantic utility classes (`bg-surface`, `text-text-primary`, `border-border`, `text-teal`, etc.) and CSS custom properties (`var(--color-*)`), along with backward-compatible aliases (`--color-main-bg`, `--color-panel`, `--color-panel-secondary`, `--color-border-dark`, `--color-main-text`, `--color-secondary-text`):

| Token Category | CSS Custom Property | Value | Purpose |
| --- | --- | --- | --- |
| Surface | `--color-canvas` | `#071321` | Primary application background canvas |
| Surface | `--color-sidebar` | `#0B1B2B` | Navigation rail, table heads, dropdowns |
| Surface | `--color-surface` | `#102438` | Default card and panel surfaces |
| Surface | `--color-surface-elevated` | `#142B40` | Nested headers, inputs, hover surfaces, skeletons |
| Border | `--color-border` / `--color-border-subtle` | `#243C52` / `#1B3145` | Two-tier container and row dividers |
| Brand / Genuine | `--color-teal` / `--color-teal-hover` | `#00BFA5` / `#00A892` | Primary CTAs, focus rings, resolved/genuine status |
| Info / Review | `--color-cyan` | `#22B8CF` | Active review states, telemetry highlights |
| Warning | `--color-amber` | `#F0A44B` | Medium-risk / warning accents |
| Fraud / Danger | `--color-fraud` / `--color-danger` | `#EF5350` | Critical/high alerts, destructive actions |
| Text | `--color-text-primary` / `--color-text-secondary` / `--color-text-muted` | `#EAF0F5` / `#8FA3B8` / `#6C849D` | Primary copy, metadata labels, subtle captions |
| Typography | `--font-heading` / `--font-sans` / `--font-mono` | `DM Sans` / `Inter` / `JetBrains Mono` | Display headings, UI body, tabular telemetry |
| Elevation | `--shadow-panel` / `--shadow-dropdown` / `--shadow-modal` | `rgba(3, 10, 18, ...)` layers | Consistent dark surface depth |

Reusable component classes in `@layer components`:
- `.aml-panel`, `.aml-panel-elevated`, `.aml-modal-surface`, `.aml-dropdown-surface` (2-tier radius: `0.375rem` / `rounded-md` panels, `0.25rem` / `rounded-sm` controls)
- `.aml-input` (standardized `min-height: 2.375rem`, `#142B40` fill, `#243C52` border, teal focus state)
- `.aml-table-head`, `.aml-table-row`

---

## 3. Shared Component Library Inventory (`frontend/src/components/common/`)

Barrel export: [`frontend/src/components/common/index.ts`](frontend/src/components/common/index.ts)

| Component | File | Key Props & Capabilities | Accessibility Features |
| --- | --- | --- | --- |
| `Button` | [`Button.tsx`](frontend/src/components/common/Button.tsx) | `variant`: `'primary' \| 'secondary' \| 'outline' \| 'ghost' \| 'danger'`; `size`: `'sm' \| 'md' \| 'lg'` (`min-h-[34px]`/`38px`/`44px`); `loading`, `loadingText`, `leftIcon`, `rightIcon`, `fullWidth`, `forwardRef` | `type="button"` default, `aria-busy`, `disabled` guard during loading, `focus-visible` 2px teal ring |
| `PageHeader` | [`PageHeader.tsx`](frontend/src/components/common/PageHeader.tsx) | `title`, `description`, `eyebrow`, `breadcrumbs` (`BreadcrumbItem[]`), `actions` | `<header>` landmark, `<nav aria-label="Breadcrumb">`, `aria-current="page"` on final breadcrumb |
| `SectionCard` | [`SectionCard.tsx`](frontend/src/components/common/SectionCard.tsx) | `title`, `description`, `eyebrow`, `actions`, `noPadding`, `className`, `bodyClassName` | `<section>` landmark, consistent `.aml-panel` border/header chrome |
| `DataTable` | [`DataTable.tsx`](frontend/src/components/common/DataTable.tsx) | Generic `DataTable<T>`, `columns` (`align`, `headerClassName`, `cellClassName`, `render`), `keyExtractor`, `loading`, `skeletonRows`, empty state props, `onRowClick`, `caption` | `<caption className="sr-only">`, `<th scope="col">`, keyboard `Enter`/`Space` row activation (`tabIndex={0}`), horizontal overflow wrapper |
| `Pagination` | [`Pagination.tsx`](frontend/src/components/common/Pagination.tsx) | `currentPage`, `totalPages`, `totalItems`, `pageSize`, `onPageChange` | `<nav aria-label="Pagination">`, `aria-live="polite"` page indicator, `Button` controls with `Previous page`/`Next page` labels |
| `ConfirmDialog` | [`ConfirmDialog.tsx`](frontend/src/components/common/ConfirmDialog.tsx) | `open`, `title`, `description`, `confirmLabel`, `cancelLabel`, `variant`: `'danger' \| 'primary'`, `loading`, `onConfirm`, `onCancel`, optional `children` | React Portal to `document.body`, `role="dialog"`, `aria-modal="true"`, `aria-labelledby`/`aria-describedby`, `inert` + `aria-hidden="true"` on `#root`, `Tab`/`Shift+Tab` focus trap, `Escape` close, focus restoration |
| `ToastProvider` & `useToast` | [`ToastProvider.tsx`](frontend/src/components/common/ToastProvider.tsx) | `addToast`, `dismissToast`, shorthand `success`, `error`, `warning`, `info`; caps visible stack (`slice(-4)`), auto-dismiss timers | `role="alert"` (`aria-live="assertive"`) for errors; `role="status"` (`aria-live="polite"`) for non-error variants; labeled dismiss button |
| `Skeleton` Suite | [`Skeleton.tsx`](frontend/src/components/common/Skeleton.tsx) | `Skeleton`, `SkeletonText`, `SkeletonMetricCard`, `SkeletonCard`, `SkeletonTable`, `SkeletonChart` | `aria-hidden="true"` decorative placeholders preventing screen-reader noise |

---

## 4. Refactored Existing Primitives

All existing common primitives were updated in place without breaking prop signatures or existing callers:

| Primitive | File | Improvements Applied | Preserved Compatibility |
| --- | --- | --- | --- |
| `StatCard` | [`StatCard.tsx`](frontend/src/components/common/StatCard.tsx) | Converted surface to `.aml-panel rounded-md`, semantic token border accents (`border-l-fraud`, `border-l-amber`, `border-l-teal`, `border-l-border`), `tabular-nums` typography, and `Skeleton` loading bar | All legacy props (`subtitle`, `subtext`, `accentColor`, `accent`, `trend`, `trendDirection`, `large`, `loading`, icon element or component) |
| `Badge` | [`Badge.tsx`](frontend/src/components/common/Badge.tsx) | Migrated all severity/status variants to `@theme` semantic color utilities (`bg-fraud/15`, `text-amber`, `text-cyan`, `text-teal`, `text-text-secondary`, `bg-surface-elevated`) | `Badge`, `RiskBadge`, and `AlertStatusBadge` exports and variant union unchanged |
| `EmptyState` | [`EmptyState.tsx`](frontend/src/components/common/EmptyState.tsx) | Replaced bespoke `#`-hex button and border colors with `Button` (`variant="primary" size="sm"`) and semantic surface/border/text tokens | `title`, `message`, `description`, `icon`, `actionText`, `onAction` props |
| `ErrorBanner` | [`ErrorBanner.tsx`](frontend/src/components/common/ErrorBanner.tsx) | Added `role="alert"`, `aria-hidden="true"` on icons, `min-h-[34px]`/`min-w-[34px]` Retry/Dismiss touch targets, explicit `type="button"`, semantic tokens | `message`, `onDismiss`, `onRetry`, `className` props |
| `LoadingSpinner` | [`LoadingSpinner.tsx`](frontend/src/components/common/LoadingSpinner.tsx) | Added `role="status"` + `aria-live="polite"` on container, `sr-only` fallback text when `message` is omitted, semantic `border-border border-t-teal` | `message` and `size` (`sm \| md \| lg`) props |

---

## 5. Application Wiring (`ToastProvider`)

- Updated [`frontend/src/App.tsx`](frontend/src/App.tsx) to import `ToastProvider` from `./components/common/ToastProvider` and wrap `<Suspense>` and `<Routes>` directly inside `<AuthProvider>`.
- Authentication routes (`/login`, `/register`, `/forgot-password`, `/reset-password`, `/verify-email`, `/recover-username`), guarded feature routes, `RoleGuard`, and `CommandFilterProvider` remain completely unchanged.

---

## 6. Dead Code & Legacy Asset Cleanup

A full workspace string scan across `frontend/` (`Select-String` excluding `node_modules` and `dist`) confirmed zero imports, HTML links, or CSS references for the following files prior to removal:

- Deleted `frontend/src/App.css`
- Deleted `frontend/src/components/layout/Sidebar.tsx`
- Deleted `frontend/src/components/layout/TopNavbar.tsx`
- Deleted `frontend/src/assets/hero.png`
- Deleted `frontend/src/assets/react.svg`
- Deleted `frontend/src/assets/vite.svg`

---

## 7. Accessibility Foundation Summary

1. **Keyboard Focus Visibility (`frontend/src/index.css`):** Global `@layer base` `:focus-visible` rule applies `2px solid var(--color-teal)` (`#00BFA5`) with `2px` offset across `a`, `button`, `input`, `select`, `textarea`, and `[tabindex]`.
2. **Reduced Motion (`frontend/src/index.css`):** `@media (prefers-reduced-motion: reduce)` collapses animation duration (`0.01ms !important`), iteration count (`1 !important`), transition duration (`0.01ms !important`), and scroll behavior (`auto !important`) across all elements and pseudo-elements.
3. **Modal Focus Management (`ConfirmDialog.tsx`):** Traps `Tab`/`Shift+Tab` inside the modal, sets `inert` and `aria-hidden="true"` on `#root`, closes on `Escape` and backdrop click (unless `loading`), focuses Cancel first to prevent accidental destructive confirmation, and restores focus to the triggering element on close.
4. **Live Status Announcements (`ToastProvider.tsx`, `ErrorBanner.tsx`, `LoadingSpinner.tsx`, `Pagination.tsx`):** Appropriate `role="alert"` / `role="status"` / `aria-live` attributes ensure dynamic toast, error, loading, and page state changes are exposed to assistive technologies.
5. **Interactive Target Sizing (`Button.tsx`, `ErrorBanner.tsx`, `ConfirmDialog.tsx`):** Standardized minimum heights (`34px` `sm`, `38px` `md`, `44px` `lg`) on buttons and `34px x 34px` minimum bounds on error dismiss/dialog close controls.

---

## 8. Verification Results: TypeScript, Lint & Production Build

Executed in `frontend/` after all Phase 20.2 edits and deletions:

| Check | Command | Exit Code | Observed Result |
| --- | --- | --- | --- |
| TypeScript | `npx tsc -b` | `0` | Passed cleanly with zero type errors |
| Linter | `npm run lint` (`oxlint`) | `0` | `Found 44 warnings and 0 errors. Finished in 175ms on 76 files` (`ToastProvider.tsx` contains 1 `react(only-export-components)` Fast Refresh warning for exporting `useToast` alongside `ToastProvider`, matching `AuthContext.tsx` / `CommandFilterContext.tsx`; zero errors or warnings across all other files in `src/components/common/`) |
| Production Bundle | `npm run build` (`vite build`) | `0` | `✓ 3136 modules transformed`, `✓ built in 2.54s` |

---

## 9. Live Browser Verification Summary (Multi-Viewport)

Verified live against FastAPI (`127.0.0.1:8000`) and Vite (`127.0.0.1:5173`) using the browser subagent:

### Desktop (`1440x900`)
- **`/login`:** 0 console errors, 0 JS errors; dark AML palette (`#071321` canvas, `#102438` surfaces, `#00BFA5` accent, `#EAF0F5` text) and `DM Sans` / `Inter` / `JetBrains Mono` confirmed; `Tab` navigation triggered visible `:focus-visible` outlines across inputs and `Sign In`; authenticated cleanly as `p18admin`.
- **All Core Routes Verified Clean:** `/dashboard`, `/datasets`, `/predict`, `/supervised`, `/unsupervised`, `/investigations`, `/alerts`, and `/admin` each loaded with 0 console errors, 0 JS exceptions, 0 HTTP errors (`>= 400`), and `htmlWidth = 1434.4px–1440px` (zero horizontal overflow).

### Tablet (`1024x768`) & Mobile (`390x844`)
- **Tablet (`1024x768`):** `/login`, `/dashboard`, `/datasets`, `/investigations`, and `/admin` rendered with `htmlWidth = 1018.4px <= 1024` (no page overflow); `/admin` table scrolled cleanly inside its horizontal wrapper.
- **Mobile (`390x844`):** `/login` (`htmlWidth = 384.8px`), `/dashboard`, `/datasets`, `/investigations`, and `/admin` stacked cleanly with working mobile `Toggle menu` drawer navigation.

### Accessibility & Modal Findings Observed in Live Inspection
- **`prefers-reduced-motion`:** Webview `page.emulateMedia()` is unsupported in the browser sandbox; however, inspection of the bundled `<head><style>` confirmed the `@media (prefers-reduced-motion: reduce)` rule is present and active in production CSS.
- **Pre-Existing Page Findings Queued for Phase 20.3–20.5 Adoption (Not Modified in Phase 20.2 Foundation Scope):**
  1. **Mobile (`390x844`) Header User Avatar Clipping (`AppLayout`):** On authenticated mobile views, the top-right `PH` profile pill extended past `390px` (`right = 434.8px`).
  2. **Legacy Overlay Modals (`/alerts` & `/admin`):** On `/alerts`, clicking `Triage / Edit` opened the existing Incident Dossier modal which lacks `role="dialog"` / `Escape` close (closes cleanly via `Dismiss`), and `/admin` `Deactivate` currently triggers immediately without `ConfirmDialog`. Migrating existing pages and `AppLayout` to `ConfirmDialog`, `Button`, `DataTable`, and responsive header bounds is the exact purpose of Phases 20.3–20.5.

---

## 10. Current Adoption vs. Phase 20.3–20.5 Migration Plan

- **Already Active Platform-Wide:** `index.css` semantic tokens, dark scrollbar styling, global `:focus-visible` rings, `@media (prefers-reduced-motion: reduce)`, `ToastProvider` root context, and updated `StatCard`, `Badge`, `EmptyState`, `ErrorBanner`, and `LoadingSpinner` on every page using them.
- **Ready for Page-Level Adoption in Phases 20.3–20.5:**
  - Replace bespoke page headers and card shells across `/dashboard`, `/datasets`, `/predict`, `/supervised`, `/unsupervised`, `/investigations`, `/alerts`, `/admin`, and `/transactions` with `PageHeader` and `SectionCard`.
  - Standardize inline/native action buttons onto `Button`.
  - Migrate entity tables and pagination controls onto `DataTable` + `Pagination` + `SkeletonTable` / `SkeletonCard` / `SkeletonChart`.
  - Adopt `ConfirmDialog` for destructive admin actions and align custom overlays (such as `/alerts` Incident Dossier) with accessible dialog/Escape semantics, alongside tightening `AppLayout` mobile header spacing (`390px`) and sub-`900px` toolbar search width.

---

## 11. Files Created, Modified, and Removed

- **Created (10 files):**
  - `frontend/src/components/common/Button.tsx`
  - `frontend/src/components/common/PageHeader.tsx`
  - `frontend/src/components/common/SectionCard.tsx`
  - `frontend/src/components/common/Skeleton.tsx`
  - `frontend/src/components/common/Pagination.tsx`
  - `frontend/src/components/common/DataTable.tsx`
  - `frontend/src/components/common/ConfirmDialog.tsx`
  - `frontend/src/components/common/ToastProvider.tsx`
  - `frontend/src/components/common/index.ts`
  - `docs/PHASE20_2_DESIGN_SYSTEM_REPORT.md`
- **Modified (7 files):**
  - `frontend/src/index.css`
  - `frontend/src/App.tsx`
  - `frontend/src/components/common/StatCard.tsx`
  - `frontend/src/components/common/Badge.tsx`
  - `frontend/src/components/common/EmptyState.tsx`
  - `frontend/src/components/common/ErrorBanner.tsx`
  - `frontend/src/components/common/LoadingSpinner.tsx`
- **Removed (6 files):**
  - `frontend/src/App.css`
  - `frontend/src/components/layout/Sidebar.tsx`
  - `frontend/src/components/layout/TopNavbar.tsx`
  - `frontend/src/assets/hero.png`
  - `frontend/src/assets/react.svg`
  - `frontend/src/assets/vite.svg`

---

## 12. Phase 20.2 Sign-Off Status

Phase 20.2 (**Reusable Frontend Design System & Accessibility Foundation**) is **complete** and verified against TypeScript, `oxlint`, Vite production bundling, and live multi-viewport Chromium checks with zero breaking changes to backend APIs, schemas, authentication, RBAC, ML pipelines, or routes.
