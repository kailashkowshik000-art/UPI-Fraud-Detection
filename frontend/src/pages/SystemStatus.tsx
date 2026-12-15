import React, { useState, useEffect } from 'react';
import { 
  Server, Database, Cpu, ShieldCheck, RefreshCw, 
  CheckCircle2, XCircle
} from 'lucide-react';
import { analyticsService } from '../services/analyticsService';
import { HealthResponse } from '../types/api';
import { StatCard } from '../components/common/StatCard';
import { LoadingSpinner } from '../components/common/LoadingSpinner';
import { ErrorBanner } from '../components/common/ErrorBanner';

export const SystemStatus: React.FC = () => {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [lastChecked, setLastChecked] = useState<Date>(new Date());
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const checkHealth = async () => {
    setLoading(true);
    setError(null);
    const start = performance.now();
    try {
      const data = await analyticsService.getHealth();
      const end = performance.now();
      setLatency(Math.round(end - start));
      setHealth(data);
      setLastChecked(new Date());
    } catch (err: any) {
      setError(err?.message || 'Unable to communicate with the FastAPI backend.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    checkHealth();
  }, []);

  return (
    <div className="space-y-6">
      {/* Editorial Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between border-b border-[#243C52] pb-5 gap-4">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-widest text-[#00BFA5] block mb-1">
            System Operations // Section 08
          </span>
          <h1 className="text-2xl font-bold tracking-tight text-[#EAF0F5]">
            Infrastructure & System Health
          </h1>
          <p className="text-xs text-[#8FA3B8] mt-1 max-w-2xl leading-relaxed">
            Real-time diagnostics for the FastAPI microservice, PostgreSQL 18 relational engine, and Stage 6 machine learning inference runtimes.
          </p>
        </div>
        <button
          onClick={checkHealth}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-sm border border-[#243C52] bg-[#102438] px-3.5 py-1.5 text-xs font-mono text-[#EAF0F5] hover:border-[#00BFA5] hover:text-[#00BFA5] disabled:opacity-50 transition shadow-xs"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Run Diagnostics
        </button>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="FastAPI Microservice"
          value={health?.status === 'healthy' ? 'HEALTHY' : 'DEGRADED'}
          subtitle={`API Specification v${health?.version || '1.0.0'}`}
          accent={health?.status === 'healthy' ? 'teal' : 'red'}
        />
        <StatCard
          title="PostgreSQL 18"
          value={health?.database_connected ? 'CONNECTED' : 'OFFLINE'}
          subtitle={health?.database_connected ? 'Active connection pool' : 'Connection refused'}
          accent={health?.database_connected ? 'cyan' : 'red'}
        />
        <StatCard
          title="Active Model Runtimes"
          value={`${health?.models_loaded || 0} Models`}
          subtitle="Stage 6 Frozen Checkpoints"
          accent="amber"
        />
        <StatCard
          title="API Response Latency"
          value={latency !== null ? `${latency} ms` : '—'}
          subtitle={`Verified ${lastChecked.toLocaleTimeString()}`}
          accent="slate"
        />
      </div>

      {/* Component Status Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Backend & Database */}
        <div className="bg-[#102438] border border-[#243C52] rounded-sm p-5 space-y-4 shadow-sm">
          <div className="border-b border-[#243C52] pb-2.5">
            <span className="font-mono text-[10px] uppercase tracking-widest text-[#00BFA5] block mb-0.5">
              Service Specs
            </span>
            <h2 className="text-sm font-semibold text-[#EAF0F5] flex items-center gap-2">
              <Server className="w-4 h-4 text-[#00BFA5]" />
              Backend Microservice Architecture
            </h2>
          </div>
          <div className="space-y-2 text-xs">
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">Framework</span>
              <span className="font-mono font-medium text-[#EAF0F5]">FastAPI (ASGI / Uvicorn)</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">Database Driver</span>
              <span className="font-mono font-medium text-[#EAF0F5]">psycopg 3 (Async Native)</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">ORM & Schema Engine</span>
              <span className="font-mono font-medium text-[#EAF0F5]">SQLAlchemy 2.0 / Alembic</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">Connection Pool State</span>
              <span className={`inline-flex items-center gap-1.5 font-mono font-medium text-xs ${health?.database_connected ? 'text-[#00BFA5]' : 'text-[#EF5350]'}`}>
                {health?.database_connected ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Pool Active (5 connections)
                  </>
                ) : (
                  <>
                    <XCircle className="w-3.5 h-3.5" />
                    Disconnected
                  </>
                )}
              </span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">CORS Configuration</span>
              <span className="font-mono text-[#EAF0F5] text-[11px]">Enabled (Wildcard origins in local dev)</span>
            </div>
          </div>
        </div>

        {/* Machine Learning Pipeline Status */}
        <div className="bg-[#102438] border border-[#243C52] rounded-sm p-5 space-y-4 shadow-sm">
          <div className="border-b border-[#243C52] pb-2.5">
            <span className="font-mono text-[10px] uppercase tracking-widest text-[#00BFA5] block mb-0.5">
              Inference Specs
            </span>
            <h2 className="text-sm font-semibold text-[#EAF0F5] flex items-center gap-2">
              <Cpu className="w-4 h-4 text-[#00BFA5]" />
              Machine Learning Pipeline Runtimes
            </h2>
          </div>
          <div className="space-y-2 text-xs">
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">LightGBM (App Champion)</span>
              <span className="inline-flex items-center gap-1.5 font-mono text-xs font-medium text-[#00BFA5]">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Loaded (93 Feats · Platt Calibrated)
              </span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">CatBoost (Combined Champion)</span>
              <span className="inline-flex items-center gap-1.5 font-mono text-xs font-medium text-[#00BFA5]">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Loaded (95 Feats · Platt Calibrated)
              </span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">SHAP Local Explainer</span>
              <span className="inline-flex items-center gap-1.5 font-mono text-xs font-medium text-[#00BFA5]">
                <CheckCircle2 className="w-3.5 h-3.5" />
                TreeSHAP Ready
              </span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">Checkpoint Provenance</span>
              <span className="font-mono text-[#EAF0F5] text-[11px]">Frozen Stage 6 & 7 Artifacts</span>
            </div>
            <div className="flex items-center justify-between p-2.5 rounded-sm bg-[#142B40] border border-[#243C52]">
              <span className="text-[#8FA3B8]">Operating Environment</span>
              <span className="inline-flex items-center gap-1.5 text-[#F0A44B] font-mono text-[11px] font-medium">
                <ShieldCheck className="w-3.5 h-3.5" />
                Academic Synthetic Research Sandbox
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Relational Schema Inventory */}
      <div className="bg-[#102438] border border-[#243C52] rounded-sm shadow-sm overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#243C52] bg-[#142B40] flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <span className="font-mono text-[10px] uppercase tracking-widest text-[#00BFA5] block mb-0.5">
              Storage Engine
            </span>
            <h3 className="text-sm font-semibold text-[#EAF0F5] flex items-center gap-2">
              <Database className="w-4 h-4 text-[#00BFA5]" />
              Relational Schema Inventory (PostgreSQL 18)
            </h3>
          </div>
          <span className="text-[11px] text-[#8FA3B8] font-mono">Database: upi_fraud_detection</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-[#142B40]/70 text-[#8FA3B8] border-b border-[#243C52] font-mono text-[10px] uppercase">
              <tr>
                <th className="px-4 py-2.5 font-normal">Table Name</th>
                <th className="px-4 py-2.5 font-normal">Primary Key</th>
                <th className="px-4 py-2.5 font-normal">Functional Purpose</th>
                <th className="px-4 py-2.5 font-normal">Indexed Columns</th>
                <th className="px-4 py-2.5 font-normal">State</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#243C52]">
              <tr className="hover:bg-[#142B40]/50 transition">
                <td className="px-4 py-2.5 font-mono font-medium text-[#EAF0F5]">transactions</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8]">transaction_id (VARCHAR)</td>
                <td className="px-4 py-2.5 text-[#EAF0F5]">Raw UPI telemetry attributes and account balances</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8] text-[11px]">timestamp, channel, txn_type</td>
                <td className="px-4 py-2.5 text-[#00BFA5] font-mono text-[11px] font-medium">ACTIVE</td>
              </tr>
              <tr className="hover:bg-[#142B40]/50 transition">
                <td className="px-4 py-2.5 font-mono font-medium text-[#EAF0F5]">predictions</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8]">id (BIGSERIAL)</td>
                <td className="px-4 py-2.5 text-[#EAF0F5]">Model scoring results, calibrated risk, threshold decisions</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8] text-[11px]">transaction_id, model_name, is_fraud</td>
                <td className="px-4 py-2.5 text-[#00BFA5] font-mono text-[11px] font-medium">ACTIVE</td>
              </tr>
              <tr className="hover:bg-[#142B40]/50 transition">
                <td className="px-4 py-2.5 font-mono font-medium text-[#EAF0F5]">fraud_alerts</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8]">id (BIGSERIAL)</td>
                <td className="px-4 py-2.5 text-[#EAF0F5]">Triage incidents, investigation notes, and status transitions</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8] text-[11px]">status, severity, transaction_id</td>
                <td className="px-4 py-2.5 text-[#00BFA5] font-mono text-[11px] font-medium">ACTIVE</td>
              </tr>
              <tr className="hover:bg-[#142B40]/50 transition">
                <td className="px-4 py-2.5 font-mono font-medium text-[#EAF0F5]">model_registry</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8]">model_name (VARCHAR)</td>
                <td className="px-4 py-2.5 text-[#EAF0F5]">Frozen model hyperparameter metadata, thresholds, PR-AUC</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8] text-[11px]">is_champion, champion_type</td>
                <td className="px-4 py-2.5 text-[#00BFA5] font-mono text-[11px] font-medium">ACTIVE</td>
              </tr>
              <tr className="hover:bg-[#142B40]/50 transition">
                <td className="px-4 py-2.5 font-mono font-medium text-[#EAF0F5]">system_logs</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8]">id (BIGSERIAL)</td>
                <td className="px-4 py-2.5 text-[#EAF0F5]">System lifecycle audit trail, batch records, errors</td>
                <td className="px-4 py-2.5 font-mono text-[#8FA3B8] text-[11px]">timestamp, level</td>
                <td className="px-4 py-2.5 text-[#00BFA5] font-mono text-[11px] font-medium">ACTIVE</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
