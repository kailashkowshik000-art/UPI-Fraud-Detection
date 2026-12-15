# Stage 12: Frontend Setup & Operations Guide

## Project
**Fraud Detection in UPI Transactions Using Machine Learning**

---

## 1. Prerequisites

Before running the frontend, ensure the following software dependencies are installed and available:

- **Node.js:** v18.0.0 or higher (Tested on `v24.18.0`)
- **npm:** v9.0.0 or higher (Tested on `11.16.0`)
- **Python:** 3.10 to 3.14 (with FastAPI backend dependencies)
- **PostgreSQL:** 14 to 18 (Local database `upi_fraud_detection` running on port 5432)

---

## 2. Environment Configuration

The frontend relies on Vite environment variables. 

Navigate to the `frontend/` directory and verify that `.env` is properly configured:

```bash
# In frontend/.env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

If setting up on a new environment, copy `.env.example`:
```bash
cd frontend
cp .env.example .env
```

---

## 3. Dependency Installation

Install all required NPM packages:

```bash
cd frontend
npm install
```

### Installed Dependencies:
- **`react` & `react-dom` (v19):** Modern component runtime
- **`react-router-dom` (v7):** Client-side SPA navigation
- **`axios` (v1.8):** HTTP client with interceptors
- **`lucide-react`:** Icon library
- **`recharts` (v2.15):** High-performance SVG charting
- **`tailwindcss` (v4) & `@tailwindcss/vite`:** Styling framework
- **`clsx` & `tailwind-merge`:** Conditional class utilities

---

## 4. Development Server Execution

To run the interactive development server with Hot Module Replacement (HMR):

```bash
cd frontend
npm run dev
```

The frontend will start at:
```
  VITE v8.3.8  ready in 180 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
```

Open your browser to `http://localhost:5173`.

---

## 5. Production Build & Static Serving

To build the optimized static production bundle:

```bash
cd frontend
npm run build
```

This executes TypeScript compilation (`tsc -b`) followed by Vite production bundling. The generated assets will be written to `frontend/dist/`.

To preview the production bundle locally:

```bash
npm run preview
```

---

## 6. End-to-End System Startup Sequence

For a complete local demonstration of the UPI Fraud Detection intelligence suite:

### Step 1: Start PostgreSQL Service
Ensure PostgreSQL is active on `localhost:5432` with database `upi_fraud_detection`.

### Step 2: Start the FastAPI Backend
From the project root:
```bash
python -m uvicorn src.backend.main:app --host 0.0.0.0 --port 8000 --reload
```
Verify backend health at: `http://localhost:8000/api/v1/health`.

### Step 3: Start the React Frontend
In a separate terminal:
```bash
cd frontend
npm run dev
```
Navigate to `http://localhost:5173` to explore the complete intelligence dashboard.
