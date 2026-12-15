import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  BookOpen,
  Crosshair,
  ExternalLink,
  FileSearch,
  Network,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  Upload,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { analyticsService } from '../services/analyticsService';
import { alertService } from '../services/alertService';
import { extractErrorMessage } from '../services/api';
import { predictionHistoryService } from '../services/predictionHistoryService';
import { transactionService } from '../services/transactionService';
import { useAuth } from '../context/AuthContext';
import { useCommandFilter } from '../context/CommandFilterContext';
import { STAGE8_DATASET_META, STAGE8_EVALUATION_METRICS } from '../data/historicalBenchmarks';
import type {
  AlertResponseItem,
  AnalyticsSummaryResponse,
  ExplanationResponse,
  PredictionResponseItem,
  TransactionPayload,
  TransactionResponseItem,
} from '../types/api';
import { AlertStatusBadge, Badge, RiskBadge } from '../components/common/Badge';
import { Button } from '../components/common/Button';
import { DataTable, type DataTableColumn } from '../components/common/DataTable';
import { EmptyState } from '../components/common/EmptyState';
import { ErrorBanner } from '../components/common/ErrorBanner';
import { PageHeader } from '../components/common/PageHeader';
import { SectionCard } from '../components/common/SectionCard';
import { SkeletonChart, SkeletonMetricCard } from '../components/common/Skeleton';
import { StatCard } from '../components/common/StatCard';
import { useToast } from '../components/common/ToastProvider';
import { TransactionNetworkPanel } from '../components/network/TransactionNetworkPanel';
import {
  TransactionScoringWorkspace,
  type ScoringModelId,
} from '../components/predict/TransactionScoringWorkspace';

interface JoinedActivityRow {
  id: number;
  transaction_id: string;
  transaction_timestamp: string;
  transaction_amount: number;
  sender_display: string;
  receiver_display: string;
  prediction: PredictionResponseItem | null;
  alert: AlertResponseItem | null;
}

export const Dashboard: React.FC = () => {
  const navigate = useNavigate();
  const location = useLocation();
  const toast = useToast();
  const { dateRange, getDateBounds } = useCommandFilter();
  const { user } = useAuth();
  const isViewer = (user?.role || 'analyst').toLowerCase() === 'viewer';

  const [summary, setSummary] = useState<AnalyticsSummaryResponse | null>(null);
  const [transactions, setTransactions] = useState<TransactionResponseItem[]>([]);
  const [predictions, setPredictions] = useState<PredictionResponseItem[]>([]);
  const [alerts, setAlerts] = useState<AlertResponseItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [hasLoadedOnce, setHasLoadedOnce] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [lastRefreshed, setLastRefreshed] = useState<Date | null>(null);
  const [activityScope, setActivityScope] = useState<'suspicious' | 'all'>('suspicious');

  const [explanationResult, setExplanationResult] = useState<ExplanationResponse | null>(null);
  const [activeScoredModel, setActiveScoredModel] =
    useState<ScoringModelId>('optimized_lightgbm_app');
  const [activeScoredPayload, setActiveScoredPayload] =
    useState<TransactionPayload | null>(null);

  const loadDashboardData = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const { startDateIso, endDateIso } = getDateBounds();
      const [sumRes, txnsRes, predsRes, alertsRes] = await Promise.all([
        analyticsService.getAnalyticsSummary(),
        transactionService.listTransactions({ limit: 100 }),
        predictionHistoryService.listRecentPredictionsPaged(500, {
          start_date: startDateIso,
          end_date: endDateIso,
        }),
        alertService.listAlerts({ limit: 25 }),
      ]);
      setSummary(sumRes);
      setTransactions(txnsRes.transactions);
      setPredictions(predsRes.predictions);
      setAlerts(alertsRes.alerts);
      setLastRefreshed(new Date());
      setHasLoadedOnce(true);
    } catch (err: unknown) {
      setError(extractErrorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [dateRange]);

  useEffect(() => {
    loadDashboardData();
  }, [loadDashboardData]);

  useEffect(() => {
    if (location.hash === '#transaction-network') {
      const target = document.getElementById('transaction-network');
      if (target) {
        const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
        target.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
      }
    }
  }, [location.hash]);

  const scrollToNetwork = () => {
    const target = document.getElementById('transaction-network');
    if (target) {
      const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      target.scrollIntoView({ behavior: reduced ? 'auto' : 'smooth', block: 'start' });
    }
  };

  const predByTxn = useMemo(() => {
    const map = new Map<string, PredictionResponseItem>();
    predictions.forEach((p) => {
      if (!map.has(p.transaction_id)) map.set(p.transaction_id, p);
    });
    return map;
  }, [predictions]);

  const alertByTxn = useMemo(() => {
    const map = new Map<string, AlertResponseItem>();
    alerts.forEach((a) => {
      if (!map.has(a.transaction_id)) map.set(a.transaction_id, a);
    });
    return map;
  }, [alerts]);

  const visibleTransactions = useMemo(() => {
    const { startDateIso } = getDateBounds();
    if (!startDateIso) return transactions;
    const cutoff = new Date(startDateIso).getTime();
    return transactions.filter((t) => new Date(t.transaction_timestamp).getTime() >= cutoff);
  }, [transactions, dateRange]);

  // Activity over time grouped chronologically from PostgreSQL transactions + predictions
  const activityOverTimeData = useMemo(() => {
    const useHourly = dateRange === '24H';
    const buckets = new Map<
      string,
      {
        label: string;
        sortKey: number;
        totalVolume: number;
        genuineCount: number;
        fraudCount: number;
        unscoredCount: number;
        fraudRatePct: number;
      }
    >();

    visibleTransactions.forEach((t) => {
      const dt = new Date(t.transaction_timestamp);
      const bucketDate = useHourly
        ? new Date(dt.getFullYear(), dt.getMonth(), dt.getDate(), dt.getHours())
        : new Date(dt.getFullYear(), dt.getMonth(), dt.getDate());
      const key = bucketDate.toISOString();
      const label = useHourly
        ? bucketDate.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        : bucketDate.toLocaleDateString([], { month: 'short', day: 'numeric' });

      const entry = buckets.get(key) || {
        label,
        sortKey: bucketDate.getTime(),
        totalVolume: 0,
        genuineCount: 0,
        fraudCount: 0,
        unscoredCount: 0,
        fraudRatePct: 0,
      };

      const pred = predByTxn.get(t.transaction_id);
      entry.totalVolume += 1;
      if (!pred) {
        entry.unscoredCount += 1;
      } else if (pred.predicted_class === 1) {
        entry.fraudCount += 1;
      } else {
        entry.genuineCount += 1;
      }
      const scored = entry.genuineCount + entry.fraudCount;
      entry.fraudRatePct = scored > 0 ? Number(((entry.fraudCount / scored) * 100).toFixed(1)) : 0;
      buckets.set(key, entry);
    });

    return Array.from(buckets.values()).sort((a, b) => a.sortKey - b.sortKey);
  }, [visibleTransactions, predByTxn, dateRange]);

  // Risk severity distribution strictly from PostgreSQL predictions
  const riskDistributionData = useMemo(() => {
    const counts: Record<string, number> = { LOW: 0, MEDIUM: 0, HIGH: 0, CRITICAL: 0 };
    predictions.forEach((p) => {
      const k = p.risk_level in counts ? p.risk_level : 'LOW';
      counts[k] += 1;
    });
    return [
      { name: 'LOW', count: counts.LOW, fill: '#00BFA5' },
      { name: 'MEDIUM', count: counts.MEDIUM, fill: '#F0A44B' },
      { name: 'HIGH', count: counts.HIGH, fill: '#FF8583' },
      { name: 'CRITICAL', count: counts.CRITICAL, fill: '#EF5350' },
    ];
  }, [predictions]);

  // Fraud vs Genuine breakdown across UPI channels
  const channelSplitData = useMemo(() => {
    const map = new Map<
      string,
      { channel: string; genuine: number; fraud: number; total: number }
    >();
    visibleTransactions.forEach((t) => {
      const ch = t.transaction_channel || 'UNSPECIFIED';
      const entry = map.get(ch) || { channel: ch, genuine: 0, fraud: 0, total: 0 };
      const pred = predByTxn.get(t.transaction_id);
      entry.total += 1;
      if (pred?.predicted_class === 1) {
        entry.fraud += 1;
      } else if (pred) {
        entry.genuine += 1;
      }
      map.set(ch, entry);
    });
    return Array.from(map.values()).sort((a, b) => b.total - a.total);
  }, [visibleTransactions, predByTxn]);

  // SHAP margin chart from live scored transaction
  const shapChartData = useMemo(() => {
    if (!explanationResult) return [];
    return [
      ...explanationResult.top_positive_risk_contributors.map((f) => ({
        feature:
          f.feature_name.length > 22 ? `${f.feature_name.slice(0, 20)}…` : f.feature_name,
        shap: f.shap_attribution,
        value: f.feature_value,
        type: 'Increases Fraud Risk (+φ)',
        color: '#EF5350',
      })),
      ...explanationResult.top_negative_risk_contributors.map((f) => ({
        feature:
          f.feature_name.length > 22 ? `${f.feature_name.slice(0, 20)}…` : f.feature_name,
        shap: f.shap_attribution,
        value: f.feature_value,
        type: 'Trust Anchor (-φ)',
        color: '#00BFA5',
      })),
    ].sort((a, b) => b.shap - a.shap);
  }, [explanationResult]);

  // Joined Recent Suspicious & All Activity Rows
  const recentActivityRows = useMemo<JoinedActivityRow[]>(() => {
    const joined: JoinedActivityRow[] = visibleTransactions.map((tx) => ({
      id: tx.id,
      transaction_id: tx.transaction_id,
      transaction_timestamp: tx.transaction_timestamp,
      transaction_amount: tx.transaction_amount,
      sender_display: tx.sender_id || tx.sender_bank || '—',
      receiver_display: tx.receiver_id || tx.receiver_bank || '—',
      prediction: predByTxn.get(tx.transaction_id) || null,
      alert: alertByTxn.get(tx.transaction_id) || null,
    }));

    if (activityScope === 'suspicious') {
      const suspiciousOnly = joined.filter(
        (r) =>
          r.alert !== null ||
          r.prediction?.predicted_class === 1 ||
          r.prediction?.risk_level === 'CRITICAL' ||
          r.prediction?.risk_level === 'HIGH' ||
          r.prediction?.risk_level === 'MEDIUM'
      );
      return suspiciousOnly.slice(0, 10);
    }

    return joined.slice(0, 10);
  }, [visibleTransactions, predByTxn, alertByTxn, activityScope]);

  const activityColumns: DataTableColumn<JoinedActivityRow>[] = [
    {
      key: 'transaction_id',
      header: 'Transaction ID',
      render: (row) => (
        <div>
          <span className="font-mono font-semibold text-text-primary text-[11px] block">
            {row.transaction_id}
          </span>
          <span className="font-mono text-[10px] text-text-secondary">
            {row.sender_display} → {row.receiver_display}
          </span>
        </div>
      ),
    },
    {
      key: 'amount',
      header: 'Amount',
      align: 'right',
      render: (row) => (
        <span className="font-mono font-semibold text-text-primary tabular-nums whitespace-nowrap">
          ₹{row.transaction_amount.toLocaleString(undefined, { minimumFractionDigits: 2 })}
        </span>
      ),
    },
    {
      key: 'risk_level',
      header: 'Risk Level',
      render: (row) =>
        row.prediction ? (
          <RiskBadge level={row.prediction.risk_level} />
        ) : (
          <Badge variant="default" label="UNSCORED" />
        ),
    },
    {
      key: 'prediction',
      header: 'Prediction',
      render: (row) =>
        row.prediction ? (
          <div className="space-y-0.5">
            <Badge
              variant={row.prediction.predicted_class === 1 ? 'FRAUD' : 'GENUINE'}
              label={row.prediction.predicted_class === 1 ? 'FRAUD' : 'GENUINE'}
            />
            <span className="block font-mono text-[10px] text-text-secondary tabular-nums">
              {(row.prediction.calibrated_probability * 100).toFixed(2)}%
            </span>
          </div>
        ) : (
          <span className="font-mono text-[10px] text-text-muted">—</span>
        ),
    },
    {
      key: 'timestamp',
      header: 'Timestamp',
      render: (row) => (
        <span className="font-mono text-[11px] text-text-secondary whitespace-nowrap">
          {new Date(row.transaction_timestamp).toLocaleString()}
        </span>
      ),
    },
    {
      key: 'investigation_status',
      header: 'Investigation Status',
      render: (row) =>
        row.alert ? (
          <AlertStatusBadge status={row.alert.alert_status} />
        ) : (
          <span className="font-mono text-[10px] text-text-muted">No Escalation</span>
        ),
    },
    {
      key: 'actions',
      header: 'Case',
      align: 'right',
      render: (row) => (
        <Button
          size="sm"
          variant="outline"
          rightIcon={<ExternalLink className="w-3 h-3" aria-hidden="true" />}
          onClick={(e) => {
            e.stopPropagation();
            navigate(`/investigations/${encodeURIComponent(row.transaction_id)}`);
          }}
        >
          Investigate
        </Button>
      ),
    },
  ];

  const lgbStage8 = STAGE8_EVALUATION_METRICS.find(
    (m) => m.model_id === 'optimized_lightgbm_app'
  )!;
  const catStage8 = STAGE8_EVALUATION_METRICS.find(
    (m) => m.model_id === 'optimized_catboost_combined'
  )!;
  const lgbRecallPct = (lgbStage8.tp / (lgbStage8.tp + lgbStage8.fn)) * 100;
  const catRecallPct = (catStage8.tp / (catStage8.tp + catStage8.fn)) * 100;

  return (
    <div className="space-y-6">
      {/* Page Header */}
      <PageHeader
        eyebrow="Financial Crime Command Centre // Overview"
        title="UPI Fraud Intelligence & 3D Network Surveillance"
        description="Live PostgreSQL-backed monitoring across evaluated UPI transactions, calibrated fraud alerts, 3D entity topology, and TreeSHAP explainability."
        actions={
          <div className="flex flex-wrap items-center gap-2.5">
            {lastRefreshed && (
              <span className="text-[11px] font-mono text-text-secondary">
                Sync: {lastRefreshed.toLocaleTimeString()}
                {dateRange !== 'ALL' ? ` · Window: ${dateRange}` : ''}
              </span>
            )}
            <Button
              variant="secondary"
              size="sm"
              loading={loading}
              onClick={async () => {
                await loadDashboardData();
                toast.info('Dashboard telemetry synchronized with PostgreSQL.');
              }}
              leftIcon={<RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />}
            >
              Refresh Telemetry
            </Button>
          </div>
        }
      />

      {error && (
        <ErrorBanner
          message={error}
          onRetry={loadDashboardData}
          onDismiss={() => setError(null)}
        />
      )}

      {/* 2. KPI Section (Strictly from /analytics/summary) */}
      {loading && !summary ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3.5">
          {Array.from({ length: 6 }).map((_, idx) => (
            <SkeletonMetricCard key={idx} />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-3.5">
          <StatCard
            title="Total Transactions"
            value={summary ? summary.total_transactions_analyzed.toLocaleString() : '—'}
            subtitle={
              summary
                ? `${summary.total_predictions.toLocaleString()} ML evaluations`
                : 'PostgreSQL count'
            }
            accent="teal"
            loading={loading && !hasLoadedOnce}
          />
          <StatCard
            title="Genuine Transactions"
            value={summary ? summary.predicted_genuine_count.toLocaleString() : '—'}
            subtitle="Scored below threshold t*"
            accent="teal"
            loading={loading && !hasLoadedOnce}
          />
          <StatCard
            title="Fraudulent Transactions"
            value={summary ? summary.predicted_fraud_count.toLocaleString() : '—'}
            subtitle="Flagged at or above t*"
            accent="red"
            loading={loading && !hasLoadedOnce}
          />
          <StatCard
            title="Fraud Rate"
            value={summary ? `${summary.fraud_prediction_percentage.toFixed(2)}%` : '—'}
            subtitle="Share predicted fraudulent"
            accent="cyan"
            loading={loading && !hasLoadedOnce}
          />
          <StatCard
            title="High-Risk Transactions"
            value={summary ? summary.high_risk_transactions.toLocaleString() : '—'}
            subtitle="HIGH + CRITICAL severity"
            accent="amber"
            loading={loading && !hasLoadedOnce}
          />
          <StatCard
            title="Open Fraud Alerts"
            value={summary ? summary.open_alerts.toLocaleString() : '—'}
            subtitle={summary ? `${summary.resolved_alerts} resolved / cleared` : 'Triage queue'}
            accent="red"
            loading={loading && !hasLoadedOnce}
          />
        </div>
      )}

      {/* 3. Quick Actions Strip */}
      <div
        className="aml-panel px-4 py-3 flex flex-wrap items-center justify-between gap-3"
        aria-label="Quick command actions"
      >
        <span className="font-mono text-[10px] uppercase tracking-widest text-text-secondary">
          Quick Actions
        </span>
        <div className="flex flex-wrap items-center gap-2">
          {!isViewer && (
            <Button
              variant="primary"
              size="sm"
              leftIcon={<Crosshair className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={() => navigate('/predict')}
            >
              Run Fraud Detection
            </Button>
          )}
          {!isViewer && (
            <Button
              variant="secondary"
              size="sm"
              leftIcon={<Upload className="w-3.5 h-3.5" aria-hidden="true" />}
              onClick={() => navigate('/datasets')}
            >
              Upload Dataset
            </Button>
          )}
          <Button
            variant="outline"
            size="sm"
            leftIcon={<FileSearch className="w-3.5 h-3.5" aria-hidden="true" />}
            onClick={() => navigate('/investigations')}
          >
            Open Investigations
          </Button>
          <Button
            variant="outline"
            size="sm"
            leftIcon={<AlertTriangle className="w-3.5 h-3.5 text-fraud" aria-hidden="true" />}
            onClick={() => navigate('/alerts')}
          >
            View Fraud Alerts
          </Button>
          <Button
            variant="ghost"
            size="sm"
            leftIcon={<Network className="w-3.5 h-3.5 text-cyan" aria-hidden="true" />}
            onClick={scrollToNetwork}
          >
            Explore 3D Network
          </Button>
        </div>
      </div>

      {/* 4. Prominent Interactive 3D UPI Transaction Network (Restored Directly Below KPIs & Quick Actions) */}
      <TransactionNetworkPanel
        id="transaction-network"
        transactions={visibleTransactions}
        predictions={predictions}
        loading={loading && !hasLoadedOnce}
        error={error && transactions.length === 0 ? error : null}
        onRetry={loadDashboardData}
        heightClass="h-[420px] sm:h-[540px] lg:h-[580px]"
        showFullViewAction
      />

      {/* 5 & 6. Transaction Activity Visualizations */}
      {loading && !hasLoadedOnce && transactions.length === 0 ? (
        <div className="space-y-5">
          <SkeletonChart />
          <SkeletonChart />
        </div>
      ) : (
        <div className="space-y-5">
          {/* 5. Transaction Volume & Fraud Trend Over Time */}
          <SectionCard
            eyebrow="Live PostgreSQL Time Series"
            title="Transaction Volume & Fraud Trend"
            description="Chronological breakdown of persisted genuine vs. fraudulent transactions and period fraud rate (%) within the active Dashboard window."
            actions={
              <span className="font-mono text-[10px] text-text-secondary">
                {visibleTransactions.length} transactions shown
              </span>
            }
          >
            {activityOverTimeData.length === 0 ? (
              <EmptyState
                title="No Activity in Selected Window"
                message="Try switching the Dashboard date filter to All History or evaluate a transaction below."
              />
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-text-secondary block mb-2">
                    Genuine vs. Fraudulent Volume
                  </span>
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={activityOverTimeData}
                        margin={{ top: 8, right: 8, left: -16, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" vertical={false} />
                        <XAxis
                          dataKey="label"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                        />
                        <YAxis
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                          allowDecimals={false}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px', fontFamily: 'JetBrains Mono' }} />
                        <Bar
                          dataKey="genuineCount"
                          name="Genuine"
                          stackId="vol"
                          fill="#00BFA5"
                          radius={[0, 0, 0, 0]}
                        />
                        <Bar
                          dataKey="fraudCount"
                          name="Fraudulent"
                          stackId="vol"
                          fill="#EF5350"
                          radius={[2, 2, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <span className="font-mono text-[10px] uppercase tracking-wider text-text-secondary block mb-2">
                    Fraud Rate Trend (%)
                  </span>
                  <div className="h-56 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={activityOverTimeData}
                        margin={{ top: 8, right: 12, left: -12, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#243C52" />
                        <XAxis
                          dataKey="label"
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                        />
                        <YAxis
                          stroke="#8FA3B8"
                          fontSize={10}
                          fontFamily="JetBrains Mono, monospace"
                          unit="%"
                          domain={[0, 100]}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#0B1B2B',
                            borderColor: '#243C52',
                            fontSize: '11px',
                            color: '#EAF0F5',
                          }}
                          formatter={(val: unknown) => [`${Number(val).toFixed(1)}%`, 'Fraud Rate']}
                        />
                        <Legend wrapperStyle={{ fontSize: '10px', fontFamily: 'JetBrains Mono' }} />
                        <Line
                          type="monotone"
                          dataKey="fraudRatePct"
                          name="Fraud Rate (%)"
                          stroke="#F0A44B"
                          strokeWidth={2}
                          dot={{ r: 3, fill: '#F0A44B' }}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </SectionCard>

          {/* 6. Risk Severity Distribution + Channel Split */}
          <SectionCard
            eyebrow="Risk & Rail Distribution"
            title="Severity Breakdown & UPI Channels"
            description="Predicted severity distribution across PostgreSQL records and channel exposure."
            actions={
              <span className="font-mono text-[10px] text-text-secondary">
                {predictions.length} predictions
              </span>
            }
          >
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="p-3 rounded-sm bg-sidebar border border-border">
                <span className="font-mono text-[10px] uppercase text-text-secondary block mb-1">
                  Risk Severity Tiers
                </span>
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={riskDistributionData}
                        dataKey="count"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={34}
                        outerRadius={56}
                        paddingAngle={2}
                      >
                        {riskDistributionData.map((d) => (
                          <Cell key={d.name} fill={d.fill} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1B2B',
                          borderColor: '#243C52',
                          fontSize: '11px',
                          color: '#EAF0F5',
                        }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="grid grid-cols-2 gap-1 text-[10px] font-mono mt-1">
                  {riskDistributionData.map((r) => (
                    <div key={r.name} className="flex items-center justify-between px-1">
                      <span className="flex items-center gap-1 text-text-secondary">
                        <span
                          className="w-2 h-2 rounded-full shrink-0"
                          style={{ backgroundColor: r.fill }}
                        />
                        {r.name}
                      </span>
                      <span className="text-text-primary font-semibold tabular-nums">
                        {r.count}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div className="p-3 rounded-sm bg-sidebar border border-border">
                <span className="font-mono text-[10px] uppercase text-text-secondary block mb-1">
                  UPI Channels (Genuine vs Fraud)
                </span>
                <div className="h-44">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={channelSplitData}
                      margin={{ top: 8, right: 6, left: -18, bottom: 4 }}
                    >
                      <CartesianGrid strokeDasharray="2 2" stroke="#243C52" vertical={false} />
                      <XAxis
                        dataKey="channel"
                        stroke="#8FA3B8"
                        fontSize={9}
                        fontFamily="JetBrains Mono, monospace"
                      />
                      <YAxis
                        stroke="#8FA3B8"
                        fontSize={9}
                        fontFamily="JetBrains Mono, monospace"
                        allowDecimals={false}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1B2B',
                          borderColor: '#243C52',
                          fontSize: '11px',
                          color: '#EAF0F5',
                        }}
                      />
                      <Bar dataKey="genuine" name="Genuine" stackId="ch" fill="#00BFA5" />
                      <Bar
                        dataKey="fraud"
                        name="Fraud"
                        stackId="ch"
                        fill="#EF5350"
                        radius={[2, 2, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <p className="text-[10px] font-mono text-text-muted mt-1">
                  Grouped directly from persisted transaction channel logs.
                </p>
              </div>
            </div>
          </SectionCard>
        </div>
      )}

      {/* 7. Recent Transactions + Fraud Alert Queue */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <SectionCard
          className="xl:col-span-8"
          noPadding
          eyebrow="PostgreSQL Audit Trail"
          title="Recent Suspicious Activity & Evaluations"
          description="Monitor suspicious, high-risk, and alerted transactions with direct links to case investigation dossiers."
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-sm border border-border bg-sidebar p-0.5 font-mono text-[11px]">
                <button
                  type="button"
                  onClick={() => setActivityScope('suspicious')}
                  className={`px-2.5 py-1 rounded-sm transition-colors ${
                    activityScope === 'suspicious'
                      ? 'bg-teal text-canvas font-semibold'
                      : 'text-text-secondary hover:text-text-primary'
                  }`}
                >
                  Suspicious &amp; Flagged
                </button>
                <button
                  type="button"
                  onClick={() => setActivityScope('all')}
                  className={`px-2.5 py-1 rounded-sm transition-colors ${
                    activityScope === 'all'
                      ? 'bg-teal text-canvas font-semibold'
                      : 'text-text-secondary hover:text-text-primary'
                  }`}
                >
                  All Recent
                </button>
              </div>
              <Button
                size="sm"
                variant="outline"
                onClick={() => navigate('/transactions')}
              >
                Full Ledger →
              </Button>
            </div>
          }
        >
          <DataTable
            columns={activityColumns}
            data={recentActivityRows}
            keyExtractor={(row) => row.id}
            loading={loading && !hasLoadedOnce}
            skeletonRows={5}
            caption="Recent suspicious UPI transactions"
            emptyTitle={
              activityScope === 'suspicious'
                ? 'No Suspicious Activity in Current Window'
                : 'No Transactions Found'
            }
            emptyMessage={
              activityScope === 'suspicious'
                ? 'No medium, high, or critical alerts appear in this view. Switch to All Recent or adjust the Dashboard window.'
                : 'Score a transaction or upload a batch CSV to populate the transaction ledger.'
            }
            emptyActionText={activityScope === 'suspicious' ? 'Show All Recent' : undefined}
            onEmptyAction={
              activityScope === 'suspicious' ? () => setActivityScope('all') : undefined
            }
            onRowClick={(row) =>
              navigate(`/investigations/${encodeURIComponent(row.transaction_id)}`)
            }
            className="border-0 shadow-none rounded-none"
          />
        </SectionCard>

        <SectionCard
          className="xl:col-span-4"
          noPadding
          eyebrow="Incident Queue"
          title="Fraud Alert Queue"
          actions={
            <Button size="sm" variant="outline" onClick={() => navigate('/alerts')}>
              Triage All →
            </Button>
          }
        >
          <div className="divide-y divide-border-subtle">
            {alerts.slice(0, 5).map((a) => (
              <button
                key={a.id}
                type="button"
                onClick={() => navigate(`/investigations/${encodeURIComponent(a.transaction_id)}`)}
                className="w-full text-left p-3.5 hover:bg-surface-elevated/70 transition-colors space-y-1 block"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[11px]">
                  <span className="text-text-primary font-semibold truncate">
                    #{a.id} · {a.transaction_id}
                  </span>
                  <AlertStatusBadge status={a.alert_status} />
                </div>
                <p className="text-[11px] text-text-secondary line-clamp-2">
                  {a.alert_description}
                </p>
              </button>
            ))}
            {alerts.length === 0 && (
              <div className="p-6 text-center text-xs text-text-secondary font-mono">
                <ShieldCheck className="w-6 h-6 text-teal mx-auto mb-1" aria-hidden="true" />
                Zero alerts in queue.
              </div>
            )}
          </div>
          <div className="p-3 bg-sidebar border-t border-border text-[10px] font-mono text-text-secondary flex items-center gap-1.5">
            <Activity className="w-3.5 h-3.5 text-teal shrink-0" aria-hidden="true" />
            <span>Select any alert to launch its full investigation case.</span>
          </div>
        </SectionCard>
      </div>

      {/* 8. Interactive Prediction Workspace (Role-gated cleanly for Viewer accounts) */}
      {isViewer ? (
        <SectionCard
          eyebrow="Role-Based Access Control // Read-Only Viewer Mode"
          title="Interactive Fraud Scoring Disabled for Viewer Accounts"
          actions={
            <Badge variant="MEDIUM" label="ROLE: VIEWER" />
          }
        >
          <p className="text-xs text-text-secondary leading-relaxed">
            You have read-only access to authorized monitoring telemetry, analytics charts, and offline benchmark comparisons. Live transaction scoring, dataset uploads, and model training require Analyst or Administrator privileges.
          </p>
        </SectionCard>
      ) : (
        <div className="space-y-5">
          <TransactionScoringWorkspace
            mode="embedded"
            defaultPresetKey="nocturnal_ato"
            onScored={async (_pred, exp, payload, usedModel) => {
              setExplanationResult(exp);
              setActiveScoredPayload(payload);
              setActiveScoredModel(usedModel);
              await loadDashboardData();
            }}
          />

          {explanationResult && (
            <SectionCard
              eyebrow="TreeSHAP Margin Attribution"
              title="Local Explainability Decomposition (Raw Log-Odds)"
              description="Additive TreeSHAP attributions in raw tree margin space (f(x) = φ₀ + ∑φⱼ), displayed separately from calibrated fraud probabilities."
              actions={
                <Button
                  size="sm"
                  variant="ghost"
                  rightIcon={<ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />}
                  onClick={() =>
                    navigate('/explain', {
                      state: { transaction: activeScoredPayload, model: activeScoredModel },
                    })
                  }
                >
                  Full SHAP View
                </Button>
              }
            >
              <div className="space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
                  <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                    <span className="text-[10px] text-text-secondary uppercase block">
                      Base Value (φ₀)
                    </span>
                    <span className="font-bold text-cyan text-sm tabular-nums">
                      {explanationResult.base_value.toFixed(4)} log-odds
                    </span>
                  </div>
                  <div className="p-3 rounded-sm bg-surface-elevated border border-border">
                    <span className="text-[10px] text-text-secondary uppercase block">
                      Raw Model Margin f(x)
                    </span>
                    <span className="font-bold text-text-primary text-sm tabular-nums">
                      {explanationResult.raw_margin_score.toFixed(4)} log-odds
                    </span>
                  </div>
                </div>

                <div className="h-56 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={shapChartData}
                      layout="vertical"
                      margin={{ top: 5, right: 20, left: 120, bottom: 5 }}
                    >
                      <CartesianGrid strokeDasharray="2 2" stroke="#243C52" horizontal={false} />
                      <XAxis
                        type="number"
                        stroke="#8FA3B8"
                        fontSize={10}
                        fontFamily="JetBrains Mono, monospace"
                      />
                      <YAxis
                        type="category"
                        dataKey="feature"
                        stroke="#8FA3B8"
                        fontSize={10}
                        fontFamily="JetBrains Mono, monospace"
                        tick={{ fill: '#EAF0F5' }}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1B2B',
                          borderColor: '#243C52',
                          fontSize: '11px',
                          color: '#EAF0F5',
                        }}
                        formatter={(val: unknown, _n: unknown, item: { payload?: { value?: unknown; type?: string } }) => [
                          `SHAP φ: ${Number(val).toFixed(4)} (val: ${item?.payload?.value ?? '—'})`,
                          item?.payload?.type || 'Contribution',
                        ]}
                      />
                      <ReferenceLine x={0} stroke="#8FA3B8" />
                      <Bar dataKey="shap" radius={[0, 2, 2, 0]}>
                        {shapChartData.map((entry, idx) => (
                          <Cell key={idx} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </SectionCard>
          )}
        </div>
      )}

      {/* Reviewer Metric Glossary & Frozen Offline Benchmarks */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <SectionCard
          className="lg:col-span-7"
          eyebrow="Academic Metric Guide"
          title="Understanding Platform & Evaluation Metrics"
          description="Plain-English definitions of core monitoring metrics and frozen Stage 8 offline benchmarks."
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
              <span className="font-mono text-[10px] font-semibold uppercase text-teal flex items-center gap-1.5">
                <TrendingUp className="w-3.5 h-3.5" aria-hidden="true" />
                PR-AUC (Precision-Recall AUC)
              </span>
              <p className="text-[11px] text-text-secondary leading-relaxed">
                Measures how accurately a model ranks true frauds ahead of legitimate transfers. Far stricter and more informative than standard accuracy or ROC-AUC on rare-fraud datasets.
              </p>
            </div>
            <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
              <span className="font-mono text-[10px] font-semibold uppercase text-cyan flex items-center gap-1.5">
                <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                Fraud Rate &amp; Operating Threshold (t*)
              </span>
              <p className="text-[11px] text-text-secondary leading-relaxed">
                Fraud Rate is the share of scored transactions reaching or exceeding <code className="text-text-primary">t*</code> (<code className="text-text-primary">0.1600</code> App-Only, <code className="text-text-primary">0.9500</code> Combined).
              </p>
            </div>
            <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
              <span className="font-mono text-[10px] font-semibold uppercase text-amber flex items-center gap-1.5">
                <BarChart3 className="w-3.5 h-3.5" aria-hidden="true" />
                Recall (Fraud Detection Rate)
              </span>
              <p className="text-[11px] text-text-secondary leading-relaxed">
                Percentage of actual fraudulent transactions caught (<code className="text-text-primary">TP / (TP + FN)</code>). Higher recall minimizes missed financial attacks.
              </p>
            </div>
            <div className="p-3 rounded-sm bg-surface-elevated border border-border space-y-1">
              <span className="font-mono text-[10px] font-semibold uppercase text-text-primary flex items-center gap-1.5">
                <BookOpen className="w-3.5 h-3.5 text-teal" aria-hidden="true" />
                Platt Scaling vs. SHAP (Log-Odds)
              </span>
              <p className="text-[11px] text-text-secondary leading-relaxed">
                Platt calibration converts tree margins into probability <code className="text-text-primary">p_cal</code>, while SHAP explains individual drivers in additive log-odds (<code className="text-text-primary">φ</code>).
              </p>
            </div>
          </div>
        </SectionCard>

        <SectionCard
          className="lg:col-span-5"
          eyebrow={`Frozen Holdout Benchmarks · N=${STAGE8_DATASET_META.totalSamples.toLocaleString()}`}
          title="Stage 8 Production Model Performance"
          description="Static holdout benchmark results (strictly separated from live PostgreSQL counters)."
          actions={
            <Button size="sm" variant="ghost" onClick={() => navigate('/models')}>
              Full PR/ROC →
            </Button>
          }
        >
          <div className="space-y-3 font-mono text-xs">
            <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-teal font-semibold">LightGBM App-Only (t*=0.16)</span>
                <span className="text-text-primary font-bold">
                  PR-AUC {lgbStage8.pr_auc.toFixed(4)}
                </span>
              </div>
              <p className="text-[11px] text-text-secondary">
                ROC-AUC {lgbStage8.roc_auc.toFixed(4)} · Recall {lgbRecallPct.toFixed(1)}% · TP{' '}
                {lgbStage8.tp} / FN {lgbStage8.fn}
              </p>
            </div>

            <div className="p-3.5 rounded-sm bg-surface-elevated border border-border space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-cyan font-semibold">CatBoost Combined (t*=0.95)</span>
                <span className="text-text-primary font-bold">
                  PR-AUC {catStage8.pr_auc.toFixed(4)}
                </span>
              </div>
              <p className="text-[11px] text-text-secondary">
                ROC-AUC {catStage8.roc_auc.toFixed(4)} · Recall {catRecallPct.toFixed(1)}% · TP{' '}
                {catStage8.tp} / FN {catStage8.fn}
              </p>
            </div>
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
