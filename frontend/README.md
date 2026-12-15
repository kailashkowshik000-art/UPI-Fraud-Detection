# Frontend — UPI Fraud Detection

React 19 + TypeScript + Vite frontend for the UPI Fraud Detection system. Consumes the FastAPI backend at `/api/v1`.

## Technology Stack

- React 19, ReactDOM
- TypeScript
- Vite (dev server, build)
- axios — HTTP client to the FastAPI backend
- react-router-dom — client-side routing
- recharts — charts (precision/recall/F1 vs threshold, ROC, confusion matrices, etc.)
- tailwindcss, tailwind-merge — styling
- three, @react-three/fiber, @react-three/drei — 3D visualizations
- clsx — conditional classes
- lucide-react — icons

## Dev Dependencies

- @vitejs/plugin-react, @tailwindcss/vite, autoprefixer, postcss, tailwindcss
- oxlint, typescript, vite, @types/node, @types/react, @types/react-dom

## Scripts (run from `frontend/`)

| Script | Command | Purpose |
|--------|---------|---------|
| `dev` | `vite` | Start Vite dev server |
| `build` | `tsc -b && vite build` | TypeScript check + production build |
| `preview` | `vite preview` | Preview the production build |
| `lint` | `oxlint` | Lint with Oxlint |

## Backend API Base URL

Configured via `VITE_API_BASE_URL`:

- `frontend/.env` (local development, not committed): `VITE_API_BASE_URL=/api/v1` — same-origin Vite proxy to the FastAPI backend.
- `frontend/.env.example` (committed template): `VITE_API_BASE_URL=http://localhost:8000/api/v1` — backend running separately on port 8000.

Copy `.env.example` to `.env` and adjust if your backend runs on a different host/port.

## Getting Started

```powershell
cd frontend
npm install
npm run dev
```

Then open the Vite dev server URL (default `http://localhost:5173`). Ensure the FastAPI backend is running (`python -m src.backend.main` from the repository root) so API calls to `/api/v1` succeed.

```powershell
npm run build
npm run preview
npm run lint
```

## Notes

- This frontend is part of an academic research prototype. It does not connect to real banking infrastructure.
- Do not commit `.env`; only `.env.example` is tracked.
