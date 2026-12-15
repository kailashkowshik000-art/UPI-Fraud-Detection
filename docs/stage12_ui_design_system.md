# Stage 12: UI Design System & Component Guidelines

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. Design Philosophy

The interface follows an **Institutional Financial Intelligence** aesthetic: dark-first, information-dense, high-contrast, and focused on operational clarity for fraud analysts and academic researchers.

- **Theme:** Deep space slate background with ambient glows (`slate-950` base, `slate-900` card surfaces, `slate-800` borders).
- **Typography:** Standard clean sans-serif (`Inter`, system UI font fallback) for prose and navigation; high-legibility monospace (`JetBrains Mono`, `ui-monospace`) for transaction IDs, financial amounts, timestamps, and model probabilities.
- **Accents:** Neon cyan (`sky-500`) for primary interactive controls, emerald (`emerald-400`) for legitimate/safe indicators, amber (`amber-400`) for medium risk warnings, and rose (`rose-500`) for critical fraud alerts.

---

## 2. Color Palette Specification

| Token Role | Hex Code | Tailwind v4 Utility | Usage Context |
| :--- | :--- | :--- | :--- |
| **Canvas Background** | `#020617` | `bg-slate-950` | Full-screen app background |
| **Card Surface** | `#0f172a` | `bg-slate-900` | Stat cards, data tables, modal dialogs |
| **Surface Alt** | `#020617 / 60%` | `bg-slate-950/60` | Table headers, inset telemetry displays |
| **Borders** | `#1e293b` | `border-slate-800` | Subtle dividers and grid card boundaries |
| **Primary Accent** | `#0ea5e9` | `text-sky-400`, `bg-sky-500` | Active navigation tabs, primary action buttons |
| **Secondary Accent**| `#6366f1` | `text-indigo-400`, `bg-indigo-500` | Combined model tags, secondary highlights |
| **Safe / Genuine** | `#10b981` | `text-emerald-400`, `bg-emerald-500` | Genuine classifications, resolved alerts, trust anchors |
| **Medium Risk** | `#f59e0b` | `text-amber-400`, `bg-amber-500` | Medium risk badges, pending review alerts |
| **Critical / Fraud**| `#f43f5e` | `text-rose-400`, `bg-rose-500` | Fraud predictions, high risk escalators, open incidents |

---

## 3. Risk and Severity Badge Tokens

All status pills are encapsulated within `frontend/src/components/common/Badge.tsx` with unified uppercase typography, rounded borders, and subtle glowing backdrops:

### Risk Level Badges (`RiskBadge`)
- **`LOW`**: Emerald green styling (`bg-emerald-950/70 text-emerald-400 border-emerald-800/60`). Indicates calibrated fraud probability below $0.05$.
- **`MEDIUM`**: Amber styling (`bg-amber-950/70 text-amber-400 border-amber-800/60`). Indicates calibrated fraud probability in $[0.05, 0.20)$.
- **`HIGH`**: Orange styling (`bg-orange-950/70 text-orange-400 border-orange-800/60`). Indicates calibrated fraud probability in $[0.20, 0.50)$.
- **`CRITICAL`**: Rose red styling (`bg-rose-950/70 text-rose-400 border-rose-800/60 font-semibold`). Indicates calibrated fraud probability $\ge 0.50$.

### Alert Status Badges (`AlertStatusBadge`)
- **`OPEN`**: Rose red ring. Unhandled incident requiring urgent triage.
- **`UNDER_REVIEW`**: Amber ring. Incident currently being investigated by an analyst.
- **`RESOLVED`**: Emerald green ring. Investigation concluded, confirmed true positive.
- **`FALSE_POSITIVE`**: Slate neutral ring. Legitimate customer confirmed, cleared.

---

## 4. Reusable Primitives & Components

1. **`StatCard` (`components/common/StatCard.tsx`):**
   - Renders a key performance indicator with uppercase subheader, large bold value, customizable accent glow, trend indicators, and icon pill.
2. **`LoadingSpinner` (`components/common/LoadingSpinner.tsx`):**
   - Centered, high-contrast spinner with customizable status messages for network latency feedback.
3. **`EmptyState` (`components/common/EmptyState.tsx`):**
   - Dashed-border placeholder with contextual icons when database tables or filter searches return zero records.
4. **`ErrorBanner` (`components/common/ErrorBanner.tsx`):**
   - Dismissible, high-visibility red callout for unexpected HTTP 500 or network timeout events.
5. **`AppLayout` (`components/layout/AppLayout.tsx`):**
   - Responsive layout housing the collapsible `Sidebar`, header `TopNavbar`, dynamic view container, and permanent synthetic academic research disclaimer banner.

---

## 5. Accessibility and Responsiveness

- **WCAG 2.1 AA Compliance:** Color contrast ratios between foreground text (`slate-200`, `white`, `sky-300`) and surface backgrounds (`slate-900`, `slate-950`) exceed $4.5:1$ for body text and $3:1$ for large headings and icons.
- **Responsive Breakpoints:**
  - Mobile (`< 768px`): Sidebar toggles off-canvas with hamburger menu; data tables support horizontal scrollbars without breaking page boundaries.
  - Tablet (`768px - 1024px`): Two-column KPI stat cards, compact filter controls.
  - Desktop (`> 1024px`): Full multi-column layout, side-by-side model comparisons, and interactive Recharts visualizations.
